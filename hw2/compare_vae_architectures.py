"""Compare VAE architectures with fixed L1 + KL.

Run: conda run -n MathModel python hw2/compare_vae_architectures.py
Results go to hw2/architecture_comparison/. Hidden activations are changed;
decoder output and the mu/log-variance heads remain linear in all variants.
"""

import argparse
import csv
import json
import math
from pathlib import Path
import time

from compare_vae_losses import MyVAE, latent_grid, loss_terms
from conv_vae import ConvVAE, ProjectedConvVAE, PooledConvVAE, self_check as check_conv
from PIL import Image, ImageDraw, ImageFont
import torch
from torch import nn
from torchvision import datasets


ROOT = Path(__file__).resolve().parent
CONFIGS = [
    ("baseline_relu", "Baseline / ReLU"),
    ("deeper_relu", "Deeper / ReLU"),
    ("baseline_sigmoid", "Baseline / Sigmoid"),
]
CONV_MODELS = {
    "conv_relu": ConvVAE,
    "conv_hidden_relu": ProjectedConvVAE,
    "conv_pool_hidden_relu": PooledConvVAE,
}
AVAILABLE_MODELS = dict(CONFIGS + [
    ("conv_relu", "Conv2d / ReLU"),
    ("conv_hidden_relu", "Conv2d + 64D"),
    ("conv_pool_hidden_relu", "Conv2d + MaxPool + 64D"),
])


class VariantVAE(MyVAE):
    def __init__(self, variant):
        super().__init__()
        if variant == "deeper_relu":
            self.encoder.append(nn.Linear(64, 64))
            self.encoder.append(nn.ReLU())
            self.decoder.insert(2, nn.Linear(64, 64))
            self.decoder.insert(3, nn.ReLU())
        elif variant == "baseline_sigmoid":
            for stack in (self.encoder, self.decoder):
                for index, layer in enumerate(stack):
                    if isinstance(layer, nn.ReLU):
                        stack[index] = nn.Sigmoid()
        elif variant != "baseline_relu":
            raise ValueError(f"Unknown variant: {variant}")


def make_model(name):
    return CONV_MODELS[name]() if name in CONV_MODELS else VariantVAE(name)


@torch.inference_mode()
def evaluate(model, data, batch_size, samples, seed):
    model.eval()
    generator = torch.Generator(device=data.device).manual_seed(seed)
    totals = torch.zeros(samples + 2, device=data.device, dtype=torch.float64)
    for x in data.split(batch_size):
        mu, log_var = model.encode(x)
        totals[samples] += -0.5 * (1 + log_var - mu.square() - log_var.exp()).sum()
        totals[samples + 1] += (model.decode(mu) - x).abs().sum()
        for draw in range(samples):
            noise = torch.randn(mu.shape, generator=generator, device=data.device)
            recon = model.decode(mu + noise * (0.5 * log_var).exp())
            totals[draw] += (recon - x).abs().sum()
    values = (totals / len(data)).tolist()
    assert all(math.isfinite(value) for value in values)
    l1 = sum(values[:samples]) / samples
    return dict(test_l1=l1, test_kl=values[samples], test_loss=l1 + values[samples],
                test_mae_per_pixel=l1 / 784,
                test_decode_mu_mae_per_pixel=values[samples + 1] / 784,
                test_l1_by_draw=values[:samples])


def self_check():
    torch.manual_seed(42)
    baseline = VariantVAE("baseline_relu")
    torch.manual_seed(42)
    sigmoid = VariantVAE("baseline_sigmoid")
    assert all(torch.equal(value, sigmoid.state_dict()[key])
               for key, value in baseline.state_dict().items())
    counts = []
    for name, _ in CONFIGS:
        model = VariantVAE(name)
        x = torch.rand(3, 784)
        recon, mu, log_var = model(x)
        assert recon.shape == x.shape and mu.shape == log_var.shape == (3, 2)
        terms = loss_terms(recon, x, mu, log_var)
        (terms["l1"] + terms["kl"]).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        counts.append(sum(p.numel() for p in model.parameters()))
        if name == "baseline_sigmoid":
            assert sum(isinstance(m, nn.Sigmoid) for m in model.modules()) == 4
            assert not any(isinstance(m, nn.ReLU) for m in model.modules())
        assert isinstance(model.decoder[-1], nn.Linear)
    assert counts[0] == counts[2] and counts[1] == counts[0] + 2 * (64 * 64 + 64)
    test_data = torch.rand(7, 784)
    first = evaluate(baseline, test_data, 3, 2, 123)
    assert first == evaluate(baseline, test_data, 3, 2, 123)
    print("PASS: activation-only weights match, extra layer counts, gradients, and L1 + KL evaluation", flush=True)
    check_conv()


def plot_results(histories, summaries, grids, output, configs=CONFIGS):
    font = ImageFont.load_default(size=18)
    colors = ["#176b8a", "#bd4141", "#29804a", "#8c51a8", "#bd7c23", "#4c6b60"]
    curve = Image.new("RGB", (1100, 650), "white")
    draw = ImageDraw.Draw(curve)
    left, top, right, bottom = 85, max(140, 62 + len(configs) * 25), 1060, 550
    xmax = max(2, len(next(iter(histories.values()))))
    ymax = max(row["loss"] for rows in histories.values() for row in rows) * 1.05
    draw.text((left, 18), "Fixed L1 + KL: training loss / image", fill="black", font=font)
    for index, (name, label) in enumerate(configs):
        y = 52 + index * 25
        draw.line((left, y + 8, left + 30, y + 8), fill=colors[index], width=3)
        draw.text((left + 42, y), f"{label} | final: {summaries[name]['loss']:.4f}", fill="black", font=font)
        points = [(left + (right - left) * (row["epoch"] - 1) / (xmax - 1),
                   bottom - (bottom - top) * row["loss"] / ymax) for row in histories[name]]
        if len(points) > 1:
            draw.line(points, fill=colors[index], width=3)
        else:
            x, y = points[0]
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=colors[index])
    for tick in range(5):
        y = bottom - (bottom - top) * tick / 4
        draw.line((left - 5, y, left, y), fill="black")
        draw.text((left - 12, y), f"{ymax * tick / 4:.1f}", fill="black", font=font, anchor="rm")
    for epoch in sorted({round(1 + (xmax - 1) * tick / 4) for tick in range(5)}):
        x = left + (right - left) * (epoch - 1) / (xmax - 1)
        draw.text((x, bottom + 12), str(epoch), fill="black", font=font, anchor="mt")
    draw.line((left, top, left, bottom, right, bottom), fill="black", width=2)
    draw.text(((left + right) / 2, 600), "Epoch", fill="black", font=font, anchor="mm")
    curve.save(output / "loss_curves.png")

    comparison = Image.new("RGB", (720 * len(configs), 770), "white")
    draw = ImageDraw.Draw(comparison)
    for index, (name, label) in enumerate(configs):
        ox, left, top = index * 720, index * 720 + 82, 105
        row = summaries[name]
        draw.text((left, 15), label, fill="black", font=font)
        draw.text((left, 43), f"Train L1 + KL: {row['loss']:.4f}", fill="#555555", font=font)
        draw.text((left, 71), f"Test MAE / pixel (sampled z): {row['test_mae_per_pixel']:.5f}", fill="#555555", font=font)
        comparison.paste(grids[name].convert("RGB"), (left, top))
        draw.rectangle((left - 1, top - 1, left + 588, top + 588), outline="#777777")
        for value in (-3, 0, 3):
            draw.text((left + 14 + (value + 3) / 6 * 560, top + 598), str(value),
                      fill="black", font=font, anchor="mt")
            draw.text((left - 12, top + 14 + (3 - value) / 6 * 560), str(value),
                      fill="black", font=font, anchor="rm")
        draw.text((left + 294, top + 630), "z1", fill="black", font=font, anchor="mt")
        draw.text((ox + 20, top + 294), "z2", fill="black", font=font, anchor="mm")
    comparison.save(output / "latent_comparison.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-samples", type=int, default=5)
    parser.add_argument("--models", nargs="+", choices=list(AVAILABLE_MODELS),
                        default=[name for name, _ in CONFIGS])
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", type=Path, default=ROOT / "architecture_comparison")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.eval_samples) < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("epochs, batch-size, eval-samples, and lr must be positive")
    if len(set(args.models)) != len(args.models):
        parser.error("models must not contain duplicates")
    configs = [(name, AVAILABLE_MODELS[name]) for name in args.models]
    torch.set_num_threads(2)
    self_check()
    if args.self_check:
        return
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    torch.use_deterministic_algorithms(True)
    train_set = datasets.MNIST(ROOT / "data", train=True, download=False)
    test_set = datasets.MNIST(ROOT / "data", train=False, download=False)
    train = train_set.data.flatten(1).to(device=device, dtype=torch.float32).div_(255)
    test = test_set.data.flatten(1).to(device=device, dtype=torch.float32).div_(255)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    print(f"Fixed L1 + KL; device={device}; epochs={args.epochs}; batch={args.batch_size}; lr={args.lr}", flush=True)
    print("Sequential training data; same seed and paired test sampling noise for all variants.", flush=True)
    histories, summaries, grids = {}, {}, {}
    columns = ["variant", "epoch", "loss", "l1", "kl", "mae_per_pixel", "seconds"]
    with (output / "history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for name, label in configs:
            torch.manual_seed(args.seed)
            model = make_model(name).to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
            folder = output / name
            folder.mkdir(exist_ok=True)
            rows = []
            run_start = time.perf_counter()
            for epoch in range(1, args.epochs + 1):
                model.train()
                start = time.perf_counter()
                totals = torch.zeros(3, device=device, dtype=torch.float64)
                for x in train.split(args.batch_size):
                    optimizer.zero_grad(set_to_none=True)
                    recon, mu, log_var = model(x)
                    terms = loss_terms(recon, x, mu, log_var)
                    loss = terms["l1"] + terms["kl"]
                    loss.backward()
                    optimizer.step()
                    totals += torch.stack([loss, terms["l1"], terms["kl"]]).detach().double() * len(x)
                values = (totals / len(train)).tolist()
                assert all(math.isfinite(value) for value in values), (name, epoch, values)
                row = dict(zip(columns[:5], [name, epoch, *values]))
                row.update(mae_per_pixel=row["l1"] / 784, seconds=time.perf_counter() - start)
                rows.append(row)
                writer.writerow(row)
                handle.flush()
                if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
                    print(f"{label:20s} epoch {epoch:3d}/{args.epochs}: loss={row['loss']:.4f} "
                          f"L1={row['l1']:.4f} KL={row['kl']:.4f} ({row['seconds']:.2f}s)", flush=True)
            metrics = evaluate(model, test, args.batch_size, args.eval_samples, args.seed + 1000)
            print(f"{label:20s} TEST: sampled MAE={metrics['test_mae_per_pixel']:.5f}; "
                  f"decode(mu) MAE={metrics['test_decode_mu_mae_per_pixel']:.5f}; KL={metrics['test_kl']:.4f}", flush=True)
            grid = latent_grid(model, device)
            grid.save(folder / "latent_grid.png")
            torch.save(dict(model_state_dict=model.state_dict(), variant=name, seed=args.seed,
                            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr), folder / "weights.pt")
            summaries[name] = dict(rows[-1], **metrics, label=label,
                                   parameters=sum(p.numel() for p in model.parameters()),
                                   hidden_sizes=([64] if name in ("conv_hidden_relu", "conv_pool_hidden_relu") else
                                                 None if name == "conv_relu" else
                                                 [256, 64, 64] if name == "deeper_relu" else [256, 64]),
                                   conv_channels=[32, 64] if name in CONV_MODELS else None,
                                   pooling="MaxPool2d(2, ceil_mode=True)" if name == "conv_pool_hidden_relu" else None,
                                   activation="sigmoid" if name == "baseline_sigmoid" else "relu",
                                   total_seconds=time.perf_counter() - run_start)
            histories[name], grids[name] = rows, grid
    plot_results(histories, summaries, grids, output, configs)
    summary = dict(
        settings=dict(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, seed=args.seed,
                      shuffle=False, objective="L1 + KL", recon_weight=1, kl_weight=1,
                      device=str(device), torch=torch.__version__, train_images=len(train), test_images=len(test),
                      latent_dim=2, latent_range=[-3, 3], grid_points_per_axis=21,
                      eval_samples=args.eval_samples, eval_seed=args.seed + 1000,
                      models=args.models, deterministic_algorithms=True),
        metric_definition="Pixel sum then sample mean. Train metrics are pre-update epoch averages; test metrics use final weights.",
        evaluation="Test L1 averages repeated posterior samples using paired noise. decode(mu) MAE is reported separately. No output clipping in metrics.",
        architecture_note="ConvVAE uses stride-2 convolution. ProjectedConvVAE adds a 3136-to-64 encoder projection. PooledConvVAE changes downsampling to stride-1 convolution + MaxPool2d with ceil_mode, preserving the same 7x7 final spatial size, 64D projection, decoder, parameters, and initialization as ProjectedConvVAE. Projection increases capacity relative to the direct 2D heads.",
        results=summaries,
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Results saved to {output}", flush=True)


if __name__ == "__main__":
    main()
