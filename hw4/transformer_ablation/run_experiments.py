"""Compare attention heads and positional encoding in the convolutional VQ-VAE."""

import argparse
import ast
import csv
import hashlib
import json
import os
from pathlib import Path
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision import datasets
from PIL import Image, ImageDraw


ROOT = Path(__file__).resolve().parent
NOTEBOOK = ROOT.parent / "Myhw4_conv.ipynb"
CONFIGS = {
    "heads4_position": dict(nhead=4, use_position=True),
    "head1_position": dict(nhead=1, use_position=True),
    "heads4_no_position": dict(nhead=4, use_position=False),
}
LABELS = {
    "heads4_position": "4 heads + position",
    "head1_position": "1 head + position",
    "heads4_no_position": "4 heads, no position",
}


def notebook_components():
    notebook = json.loads(NOTEBOOK.read_text())
    reference = ast.parse((ROOT / "reference_models.py").read_text())
    model_definitions = {node.name: node for node in reference.body if isinstance(node, ast.ClassDef)}
    definitions = []
    names = {"MyConvVQVAE", "MyConvTFVQVAE", "show_comparison",
             "analyze_codebook", "plot_codebooks"}
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            tree = ast.parse("".join(cell["source"]))
            definitions.extend(model_definitions.get(node.name, node) for node in tree.body
                               if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names)
    assert {node.name for node in definitions} == names
    module = ast.Module(body=definitions, type_ignores=[])
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    import numpy as np

    namespace = dict(torch=torch, nn=nn, F=F, Image=Image, ImageDraw=ImageDraw,
                     json=json, np=np, plt=plt, LinearSegmentedColormap=LinearSegmentedColormap,
                     Line2D=Line2D, Patch=Patch, display=lambda *args: None)
    exec(compile(module, str(NOTEBOOK), "exec"), namespace)
    return namespace, hashlib.sha256(ast.dump(module).encode()).hexdigest()


def make_model(model_class, config, seed, device):
    torch.manual_seed(seed)
    return model_class(**config).to(device)


def check_models(model_class, seed, device):
    models = [make_model(model_class, config, seed, device) for config in CONFIGS.values()]
    for model in models[1:]:
        for key, value in models[0].state_dict().items():
            assert torch.equal(value, model.state_dict()[key]), key
    images = torch.rand(2, 1, 28, 28, device=device)
    for model in models:
        model.train()
        output, _, reconstruction, codebook, commitment, codes = model(images)
        assert output.shape == images.shape and codes.shape == (2, 7, 7)
        reconstruction.backward()
        for parameter in (model.encoder[0].weight, model.code_head.weight,
                          model.selector.layers[0].self_attn.in_proj_weight):
            assert parameter.grad is not None and torch.isfinite(parameter.grad).all()
            assert parameter.grad.abs().sum() > 0
        assert model.codebook.weight.grad is None
        if model.use_position:
            assert model.position.grad is not None and model.position.grad.abs().sum() > 0
        else:
            assert model.position.grad is None and not model.position.requires_grad
        model.eval()
        with torch.no_grad():
            a, b = model(images), model(images)
            assert torch.equal(a[-1], b[-1])
            torch.testing.assert_close(a[0], b[0])
            quantized, chosen = model.quantize(model.encode(images))
            assert torch.equal(chosen, a[-1])
            torch.testing.assert_close(a[0], model.decode(quantized), atol=2e-5, rtol=1e-4)
        model.zero_grad(set_to_none=True)
        _, _, _, codebook, commitment, _ = model(images)
        codebook.backward(retain_graph=True)
        assert model.codebook.weight.grad.abs().sum() > 0
        assert model.encoder[0].weight.grad is None
        model.zero_grad(set_to_none=True)
        commitment.backward()
        assert model.encoder[0].weight.grad.abs().sum() > 0
        assert model.codebook.weight.grad is None
    print("PASS: identical initialization, shapes, gradient paths and deterministic evaluation", flush=True)


@torch.no_grad()
def evaluate(model, images, batch_size):
    model.eval()
    totals = torch.zeros(3, device=images.device, dtype=torch.float64)
    counts = torch.zeros(model.num_codes, device=images.device, dtype=torch.long)
    for batch in images.split(batch_size):
        encoded = model.encode(batch)
        quantized, codes = model.quantize(encoded)
        reconstructed = model.decode(quantized)
        terms = torch.stack((F.l1_loss(reconstructed, batch), F.mse_loss(reconstructed, batch),
                             F.mse_loss(quantized, encoded)))
        totals += terms.double() * len(batch)
        counts += torch.bincount(codes.flatten(), minlength=model.num_codes)
    probabilities = counts.double() / counts.sum()
    active = probabilities > 0
    l1, mse, quantization_mse = (totals / len(images)).tolist()
    return dict(test_l1=l1, test_mse=mse, quantization_mse=quantization_mse,
                used_codes=active.sum().item(),
                perplexity=(-(probabilities[active] * probabilities[active].log()).sum()).exp().item(),
                largest_code_share=probabilities.max().item(), counts=counts.cpu().tolist())


def train(model, images, args, directory):
    loader = DataLoader(range(len(images)), batch_size=args.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed))
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    torch.manual_seed(args.sampling_seed)
    history, start = [], time.perf_counter()
    for epoch in range(args.epochs):
        model.train()
        model.temperature = max(0.5, 1.0 - 0.5 * epoch / max(args.epochs - 1, 1))
        totals = torch.zeros(4, device=images.device, dtype=torch.float64)
        counts = torch.zeros(model.num_codes, device=images.device, dtype=torch.long)
        for indices in loader:
            batch = images[indices.to(images.device)]
            _, loss, l1, codebook, commitment, codes = model(batch)
            assert torch.isfinite(loss), "Non-finite training loss"
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            totals += torch.stack((loss, l1, codebook, commitment)).detach().double() * len(batch)
            counts += torch.bincount(codes.flatten(), minlength=model.num_codes)
        loss, l1, codebook, commitment = (totals / len(images)).tolist()
        history.append(dict(epoch=epoch + 1, loss=loss, l1=l1, codebook=codebook,
                            commitment=commitment, sampled_used_codes=(counts > 0).sum().item(),
                            temperature=model.temperature, elapsed_seconds=time.perf_counter() - start))
        (directory / "history.json").write_text(json.dumps(history, indent=2) + "\n")
        if epoch == 0 or (epoch + 1) % 5 == 0 or epoch + 1 == args.epochs:
            print(f"{directory.name} {epoch + 1:03d}/{args.epochs}: L1={l1:.6f}, "
                  f"sampled codes={history[-1]['sampled_used_codes']}/64, "
                  f"elapsed={history[-1]['elapsed_seconds']:.1f}s", flush=True)
    return history


def plot_comparison(results, output):
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10}):
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
        colors = ["#2b6f9c", "#b34c53", "#36856b"]
        for (name, result), color in zip(results.items(), colors):
            history = result["history"]
            axes[0].plot([row["epoch"] for row in history], [row["l1"] for row in history],
                         label=LABELS[name], color=color)
        axes[0].set(xlabel="Epoch", ylabel="Training L1 per pixel", title="Training reconstruction loss")
        axes[0].legend(frameon=False)
        names = list(results)
        values = [results[name]["metrics"]["test_l1"] for name in names]
        axes[1].bar(range(len(names)), values, color=colors[:len(names)], width=0.6)
        axes[1].set(xticks=range(len(names)), xticklabels=[LABELS[name] for name in names],
                    ylabel="Test L1 per pixel", title="Deterministic reconstruction on all test images")
        axes[1].tick_params(axis="x", labelsize=8)
        for index, value in enumerate(values):
            axes[1].annotate(f"{value:.5f}", (index, value), xytext=(0, 5),
                             textcoords="offset points", ha="center")
        axes[1].set_ylim(0, max(values) * 1.2)
        for ax in axes:
            ax.spines[["top", "right"]].set_visible(False)
        for extension in ("png", "pdf"):
            fig.savefig(output / f"training_and_test.{extension}", dpi=180, facecolor="white")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=4e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sampling-seed", type=int, default=142)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--limit-train", type=int, help="Small-sample smoke run only")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or (args.limit_train is not None and args.limit_train < 32):
        parser.error("epochs and batch-size must be positive; limit-train must be at least 32")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    device = torch.device(args.device)
    components, source_hash = notebook_components()
    model_class = components["MyConvTFVQVAE"]
    check_models(model_class, args.seed, device)
    if args.self_check:
        return
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    train_set = datasets.MNIST(ROOT.parent / "data", train=True, download=False)
    test_set = datasets.MNIST(ROOT.parent / "data", train=False, download=False)
    train_images = train_set.data[:args.limit_train].unsqueeze(1).float().div_(255).to(device)
    test_images = test_set.data.unsqueeze(1).float().div_(255).to(device)
    first_indices = [(train_set.targets == digit).nonzero()[0].item() for digit in range(10)]
    first_images = train_set.data[first_indices].unsqueeze(1).float().div_(255).to(device)
    diagnostic_ids = torch.randperm(len(test_images), generator=torch.Generator().manual_seed(2026))[:256]
    diagnostic_images = test_images[diagnostic_ids.to(device)]
    settings = dict(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, seed=args.seed,
                    sampling_seed=args.sampling_seed, train_images=len(train_images),
                    test_images=len(test_images), diagnostic_test_indices=diagnostic_ids.tolist(),
                    notebook_source_sha256=source_hash, device=str(device), torch_version=str(torch.__version__),
                    deterministic_algorithms=True, configs=CONFIGS,
                    evaluation="deterministic top-score codes; no Gumbel noise",
                    initialization="identical state tensors; inactive positional weights retained and frozen")
    results, analyses, reconstructions, noisy_reconstructions = {}, [], [first_images], []
    noise = torch.randn(first_images[5:6].shape, generator=torch.Generator().manual_seed(42)).to(device) * (5 / 255)
    noisy_five = first_images[5:6] + noise
    for name, config in CONFIGS.items():
        directory = output / name
        directory.mkdir(exist_ok=True)
        model = make_model(model_class, config, args.seed, device)
        history = train(model, train_images, args, directory)
        metrics = evaluate(model, test_images, args.batch_size)
        metrics.update(parameters=sum(p.numel() for p in model.parameters()),
                       trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                       training_seconds=history[-1]["elapsed_seconds"])
        analysis = components["analyze_codebook"](model, diagnostic_images, LABELS[name], directory)
        analyses.append(analysis)
        with torch.no_grad():
            model.eval()
            reconstruction = model(first_images)[0]
            noisy_reconstruction = model(noisy_five)[0]
        reconstructions.append(reconstruction.cpu())
        noisy_reconstructions.append(noisy_reconstruction.cpu())
        components["show_comparison"]([first_images, reconstruction], ["Original", "Reconstruction"],
                                       "digits_0_to_9.png", range(10), directory)
        torch.save(dict(model_state_dict=model.state_dict(), config=config, settings=settings,
                        temperature=model.temperature, history=history), directory / "weights.pt")
        results[name] = dict(config=config, metrics=metrics, history=history)
        (output / "summary.json").write_text(json.dumps(dict(settings=settings, results=results), indent=2) + "\n")
        print(f"RESULT {name}: test L1={metrics['test_l1']:.6f}, "
              f"codes={metrics['used_codes']}/64, perplexity={metrics['perplexity']:.2f}", flush=True)
        del model
    components["show_comparison"](reconstructions, ["Original", "4 heads + pos", "1 head + pos", "4 heads, no pos"],
                                   "digits_comparison.png", range(10), output)
    components["show_comparison"]([torch.cat([first_images[5:6].cpu(), noisy_five.cpu()] + noisy_reconstructions)],
                                   ["Digit 5"], "noisy_five_comparison.png",
                                   ["Clean", "Noisy", "4 heads + pos", "1 head + pos", "4 heads, no pos"], output)
    vmax = max(100 * max(a["metrics"]["counts"]) / a["metrics"]["n_vectors"] for a in analyses)
    for analysis in analyses:
        components["plot_codebooks"]([analysis], analysis["destination"], vmax=vmax)
    components["plot_codebooks"](analyses, output, "codebook_comparison", vmax=vmax)
    plot_comparison(results, output)
    fields = ["model", "test_l1", "test_mse", "quantization_mse", "used_codes", "perplexity",
              "largest_code_share", "parameters", "trainable_parameters", "training_seconds"]
    with (output / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for name, result in results.items():
            writer.writerow(dict(model=name, **{key: result["metrics"][key] for key in fields[1:]}))
    print(f"Finished. Results: {output}", flush=True)


if __name__ == "__main__":
    main()
