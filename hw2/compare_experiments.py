"""Run the report comparisons: conda run -n MathModel python hw2/compare_experiments.py."""

import argparse
import ast
import csv
import hashlib
import json
import os
from pathlib import Path
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from torch import nn
from torchvision import datasets
from torch.utils.data import DataLoader
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
from compare_vae_losses import MyVAE as FullyConnectedVAE, latent_grid, loss_terms

CONFIGS = [
    ("fc_l1_4e4", "fc", 0.0004, "l1", 1.0),
    ("conv_l1_3e4", "conv", 0.0003, "l1", 1.0),
    ("conv_l1_4e4", "conv", 0.0004, "l1", 1.0),
    ("conv_l1_7e4", "conv", 0.0007, "l1", 1.0),
    ("conv_mse_4e4", "conv", 0.0004, "mse", 1.0),
    ("conv_l1_only_4e4", "conv", 0.0004, "l1", 0.0),
]


def load_model(path):
    source = path.read_text()
    tree = ast.parse(source)
    # Extract the submitted class without executing dataset loading or training.
    definitions = [node for node in tree.body
                   if isinstance(node, ast.ClassDef) and node.name == "MyVAE"]
    assert len(definitions) == 1
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    loader = next(node for node in calls if isinstance(node.func, ast.Name)
                  and node.func.id == "DataLoader")
    adam = next(node for node in calls if isinstance(node.func, ast.Attribute)
                and node.func.attr == "Adam")
    loader_settings = {kw.arg: ast.literal_eval(kw.value) for kw in loader.keywords}
    assert loader_settings == {"batch_size": 256, "shuffle": True}
    assert ast.literal_eval(next(kw.value for kw in adam.keywords if kw.arg == "lr")) == 0.0004
    namespace = {"torch": torch, "nn": nn}
    exec(compile(ast.Module(body=definitions, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["MyVAE"], hashlib.sha256(source.encode()).hexdigest()


@torch.inference_mode()
def evaluate(model, data, kind, device):
    model.eval()
    generator = torch.Generator(device=device).manual_seed(1042)
    totals = torch.zeros(3, dtype=torch.float64, device=device)
    for x in data.split(256):
        mu, log_var = model.encode(x.flatten(1) if kind == "fc" else x)
        kl = -0.5 * (1 + log_var - mu.square() - log_var.exp()).sum(1).mean()
        for _ in range(5):
            noise = torch.randn(mu.shape, generator=generator, device=device)
            recon = model.decode(mu + noise * (0.5 * log_var).exp())
            terms = loss_terms(recon.flatten(1), x.flatten(1), mu, log_var)
            totals += torch.stack([terms["l1"], terms["mse"], kl]).double() * len(x) / 5
    l1, mse, kl = (totals / len(data)).tolist()
    assert all(torch.isfinite(torch.tensor([l1, mse, kl])))
    return dict(test_l1=l1, test_mse=mse, test_kl=kl,
                test_mae_per_pixel=l1 / 784, test_mse_per_pixel=mse / 784)


def comparison_figures(output):
    from compare_vae_architectures import plot_results

    results = json.loads((output / "summary.json").read_text())["results"]
    groups = [
        ("architecture_grids.png", [("fc_l1_4e4", "FC / L1 + KL / lr=0.0004"),
                                     ("conv_l1_4e4", "Submitted Conv / L1 + KL / lr=0.0004")]),
        ("learning_rate_grids.png", [("conv_l1_3e4", "Conv / lr=0.0003"),
                                      ("conv_l1_4e4", "Conv / lr=0.0004"),
                                      ("conv_l1_7e4", "Conv / lr=0.0007")]),
        ("loss_grids.png", [("conv_l1_4e4", "L1 + KL / lr=0.0004"),
                             ("conv_mse_4e4", "MSE + KL / lr=0.0004"),
                             ("conv_l1_only_4e4", "L1 only / lr=0.0004")]),
    ]
    font = ImageFont.load_default(size=22)
    for filename, panels in groups:
        image = Image.new("RGB", (620 * len(panels), 680), "white")
        draw = ImageDraw.Draw(image)
        for index, (name, label) in enumerate(panels):
            left = index * 620 + 16
            draw.text((left, 12), label, fill="black", font=font)
            draw.text((left, 42), f"Test MAE/pixel: {results[name]['test_mae_per_pixel']:.6f}",
                      fill="black", font=font)
            with Image.open(output / f"{name}_grid.png") as grid:
                assert grid.size == (588, 588)
                image.paste(grid.convert("RGB"), (left, 78))
        image.save(output / filename)
    rate_configs = [("conv_l1_3e4", "lr=0.0003"), ("conv_l1_4e4", "lr=0.0004"),
                    ("conv_l1_7e4", "lr=0.0007")]
    histories = {name: [] for name, _ in rate_configs}
    with (output / "history.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["config"] in histories:
                histories[row["config"]].append(dict(epoch=int(row["epoch"]), loss=float(row["loss"])))
    grids = {name: Image.open(output / f"{name}_grid.png").copy() for name, _ in rate_configs}
    plot_results(histories, results, grids, output, configs=rate_configs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--figures-only", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("epochs must be positive")
    output = ROOT / "report" / "experiment_comparison_current"
    if args.figures_only:
        comparison_figures(output)
        return
    torch.set_num_threads(2)
    # Strict deterministic bilinear backward is disproportionately slow on CUDA.
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.benchmark = False
    submitted_model, source_hash = load_model(ROOT / "Myhw2_conv.py")
    classes = {"fc": FullyConnectedVAE, "conv": submitted_model}
    torch.manual_seed(42)
    model = submitted_model()
    shuffle_rng_state = torch.get_rng_state()
    for kind, cls in classes.items():
        model = cls()
        x = torch.rand(2, 1, 28, 28)
        recon, mu, log_var = model(x)
        assert recon.flatten(1).shape == (2, 784) and mu.shape == log_var.shape == (2, 2)
        terms = loss_terms(recon.flatten(1), x.flatten(1), mu, log_var)
        (terms["l1"] + terms["kl"]).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
        metrics = evaluate(model, torch.full((3, 1, 28, 28), 0.5), kind, torch.device("cpu"))
        torch.testing.assert_close(
            torch.tensor([metrics["test_mae_per_pixel"], metrics["test_mse_per_pixel"], metrics["test_kl"]]),
            torch.tensor([0.5, 0.25, 0.0]),
        )
        print(f"PASS: {kind} shapes, finite gradients, and evaluation normalization", flush=True)
    sample_orders = []
    for kind, cls in classes.items():
        torch.manual_seed(42)
        cls()
        torch.set_rng_state(shuffle_rng_state)
        sample_orders.append(torch.cat(list(DataLoader(range(17), batch_size=4, shuffle=True))))
    assert torch.equal(*sample_orders) and sample_orders[0].unique().numel() == 17
    print("PASS: submitted model source and paired shuffled sample order", flush=True)
    if args.self_check:
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_set = datasets.MNIST(ROOT / "data", train=True, download=False)
    test_set = datasets.MNIST(ROOT / "data", train=False, download=False)
    train = train_set.data.unsqueeze(1).float().div_(255).to(device)
    test = test_set.data.unsqueeze(1).float().div_(255).to(device)
    output.mkdir(exist_ok=True)
    print(f"Device: {device}; train: {len(train)}; test: {len(test)}; epochs: {args.epochs}", flush=True)
    results = {}
    columns = ["config", "epoch", "loss", "l1", "mse", "kl"]
    with (output / "history.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for name, kind, lr, reconstruction, kl_weight in CONFIGS:
            torch.manual_seed(42)
            model = classes[kind]().to(device)
            # Match the submission's post-initialization RNG state for all shuffles.
            torch.set_rng_state(shuffle_rng_state)
            train_loader = DataLoader(range(len(train)), batch_size=256, shuffle=True)
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)
            start = time.perf_counter()
            for epoch in range(1, args.epochs + 1):
                model.train()
                totals = torch.zeros(4, dtype=torch.float64, device=device)
                for indices in train_loader:
                    x = train[indices.to(device)]
                    recon, mu, log_var = model(x)
                    terms = loss_terms(recon.flatten(1), x.flatten(1), mu, log_var)
                    terms["kl"] = 0.5 * (log_var.exp() + mu.square() - 1 - log_var).sum(1).mean()
                    loss = terms[reconstruction] + kl_weight * terms["kl"]
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                    totals += torch.stack([loss, terms["l1"], terms["mse"], terms["kl"]]).detach().double() * len(x)
                values = (totals / len(train)).tolist()
                assert torch.isfinite(torch.tensor(values)).all(), (name, epoch, values)
                row = dict(zip(columns, [name, epoch, *values]))
                writer.writerow(row)
                handle.flush()
                if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
                    print(f"{name} epoch {epoch}: loss={row['loss']:.4f} L1={row['l1']:.4f} "
                          f"MSE={row['mse']:.4f} KL={row['kl']:.4f}", flush=True)
            metrics = evaluate(model, test, kind, device)
            latent_grid(model, device).save(output / f"{name}_grid.png")
            torch.save(model.state_dict(), output / f"{name}_weights.pt")
            results[name] = dict(row, **metrics, model=kind, lr=lr,
                                 reconstruction=reconstruction, kl_weight=kl_weight,
                                 parameters=sum(p.numel() for p in model.parameters()),
                                 seconds=time.perf_counter() - start)
            summary = dict(settings=dict(epochs=args.epochs, batch_size=256, seed=42,
                                         shuffle=True, optimizer="Adam", device=str(device),
                                         train_images=len(train), test_images=len(test),
                                         latent_range=[-3, 3], grid_points_per_axis=21,
                                         eval_samples=5, eval_seed=1042,
                                         deterministic_algorithms=False,
                                         cudnn_deterministic=torch.backends.cudnn.deterministic,
                                         conv_model_source="hw2/Myhw2_conv.py",
                                         conv_model_source_sha256=source_hash,
                                         fc_model_source="hw2/compare_vae_losses.py",
                                         baseline="conv_l1_4e4",
                                         paired_shuffle=True,
                                         torch_version=torch.__version__), results=results)
            (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            print(f"{name} TEST: MAE={metrics['test_mae_per_pixel']:.6f} "
                  f"MSE={metrics['test_mse_per_pixel']:.6f} KL={metrics['test_kl']:.4f}", flush=True)
    comparison_figures(output)


if __name__ == "__main__":
    main()
