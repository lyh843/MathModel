"""Compare four VAE objectives using the architecture and settings in hw2.ipynb.

Run: conda run -n MathModel python hw2/compare_vae_losses.py
Outputs: history.csv, summary.json, loss_curves.png, latent_comparison.png,
and each model's weights and 21x21 latent grid in hw2/loss_comparison/.
"""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from PIL import Image, ImageDraw, ImageFont
import torch
from torch import nn
from torchvision import datasets


ROOT = Path(__file__).resolve().parent
# Directory name, label, reconstruction metric, reconstruction weight, KL weight.
CONFIGS = [
    ("mse_kl", "MSE + KL", "mse", 1.0, 1.0),
    ("l1_kl", "L1 + KL", "l1", 1.0, 1.0),
    ("l1_half_kl", "L1 + 0.5 KL", "l1", 1.0, 0.5),
    ("half_l1_kl", "0.5 L1 + KL", "l1", 0.5, 1.0),
]


class MyVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 64), nn.ReLU()
        )
        self.fc_mu = nn.Linear(64, 2)
        self.fc_var = nn.Linear(64, 2)
        self.decoder = nn.Sequential(
            nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 256), nn.ReLU(),
            nn.Linear(256, 784),
        )

    def encode(self, x):
        hidden = self.encoder(x.flatten(1))
        return self.fc_mu(hidden), self.fc_var(hidden)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        mu, log_var = self.encode(x)
        z = mu + torch.randn_like(mu) * (0.5 * log_var).exp()
        return self.decode(z), mu, log_var


def loss_terms(recon, target, mu, log_var):
    error = recon - target
    l1 = error.abs().sum(1).mean()
    mse = error.square().sum(1).mean()
    kl = -0.5 * (1 + log_var - mu.square() - log_var.exp()).sum(1).mean()
    return {"l1": l1, "mse": mse, "kl": kl}


def objective(terms, config):
    return config[3] * terms[config[2]] + config[4] * terms["kl"]


def self_check():
    terms = loss_terms(
        torch.tensor([[1.0, -2.0]]), torch.zeros(1, 2),
        torch.tensor([[1.0, 0.0]]), torch.zeros(1, 2),
    )
    for config, expected in zip(CONFIGS, [5.5, 3.5, 3.25, 2.0]):
        torch.testing.assert_close(objective(terms, config), torch.tensor(expected))
        model = MyVAE()
        x = torch.rand(2, 784)
        recon, mu, log_var = model(x)
        assert recon.shape == (2, 784) and mu.shape == log_var.shape == (2, 2)
        objective(loss_terms(recon, x, mu, log_var), config).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    print("PASS: four loss formulas, model shapes, and finite gradients", flush=True)


@torch.inference_mode()
def latent_grid(model, device):
    model.eval()
    axis = torch.linspace(-3, 3, 21, device=device)
    y, x = torch.meshgrid(axis.flip(0), axis, indexing="ij")
    z = torch.stack((x, y), dim=-1).reshape(-1, 2)
    decoded = model.decode(z)
    assert torch.isfinite(decoded).all()
    canvas = decoded.reshape(21, 21, 28, 28).permute(0, 2, 1, 3).reshape(588, 588)
    # Match the notebook: clipping is for visualization, never for training loss.
    image = Image.fromarray(canvas.clamp(0, 1).mul(255).byte().cpu().numpy())
    assert image.size == (588, 588) and image.getextrema()[0] < image.getextrema()[1]
    return image


def plot_losses(histories, output):
    image = Image.new("RGB", (1440, 940), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=18)
    colors = ["#176b8a", "#bd4141", "#29804a", "#8c51a8"]
    for index, config in enumerate(CONFIGS):
        ox, oy = (index % 2) * 720, (index // 2) * 440
        left, top, right, bottom = ox + 82, oy + 70, ox + 680, oy + 360
        rows = histories[config[0]]
        xmax = max(2, len(rows))
        ymax = max(row["loss"] for row in rows) * 1.05
        draw.text((ox + 82, oy + 20), config[1], fill="black", font=font)
        for tick in range(5):
            y = bottom - (bottom - top) * tick / 4
            draw.line((left, y, right, y), fill="#e2e2e2")
            draw.text((left - 12, y), f"{ymax * tick / 4:.1f}", fill="black", font=font, anchor="rm")
            epoch = 1 + (xmax - 1) * tick / 4
            x = left + (right - left) * tick / 4
            draw.text((x, bottom + 10), f"{epoch:.0f}", fill="black", font=font, anchor="mt")
        draw.line((left, top, left, bottom, right, bottom), fill="black", width=2)
        points = [
            (left + (right - left) * (row["epoch"] - 1) / (xmax - 1),
             bottom - (bottom - top) * row["loss"] / ymax)
            for row in rows
        ]
        if len(points) > 1:
            draw.line(points, fill=colors[index], width=3)
        else:
            x, y = points[0]
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=colors[index])
        draw.text((ox + 382, bottom + 40), "Epoch", fill="black", font=font, anchor="mt")
        draw.text((left, top - 24), "Loss / image", fill="#555555", font=font)
        draw.text((right, top - 24), f"Final: {rows[-1]['loss']:.4f}", fill=colors[index], font=font, anchor="rt")
    draw.text((720, 910), "Different weighted objectives: total loss values are not directly comparable.",
              fill="#555555", font=font, anchor="mm")
    image.save(output / "loss_curves.png")


def plot_latents(grids, summaries, output):
    image = Image.new("RGB", (1440, 1500), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=18)
    for index, config in enumerate(CONFIGS):
        ox, oy = (index % 2) * 720, (index // 2) * 750
        left, top = ox + 82, oy + 85
        draw.text((ox + 82, oy + 15), config[1], fill="black", font=font)
        row = summaries[config[0]]
        draw.text((ox + 82, oy + 43),
                  f"Train loss: {row['loss']:.4f} | KL: {row['kl']:.4f}", fill="#555555", font=font)
        image.paste(grids[config[0]].convert("RGB"), (left, top))
        draw.rectangle((left - 1, top - 1, left + 588, top + 588), outline="#777777")
        for value in (-3, 0, 3):
            x = left + 14 + (value + 3) / 6 * 560
            y = top + 14 + (3 - value) / 6 * 560
            draw.text((x, top + 597), str(value), fill="black", font=font, anchor="mt")
            draw.text((left - 12, y), str(value), fill="black", font=font, anchor="rm")
        draw.text((left + 294, top + 625), "z1", fill="black", font=font, anchor="mt")
        draw.text((ox + 20, top + 294), "z2", fill="black", font=font, anchor="mm")
    image.save(output / "latent_comparison.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", type=Path, default=ROOT / "loss_comparison")
    parser.add_argument("--self-check", action="store_true", help="Check formulas and gradients without training")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("epochs, batch-size, and lr must be positive")
    torch.set_num_threads(2)
    self_check()
    if args.self_check:
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    torch.use_deterministic_algorithms(True)
    dataset = datasets.MNIST(ROOT / "data", train=True, download=False)
    # MNIST fits in memory; normalize once to avoid repeated PIL conversions/transfers.
    data = dataset.data.flatten(1).to(device=device, dtype=torch.float32).div_(255)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device}; images: {len(data)}; epochs: {args.epochs}; batch: {args.batch_size}; lr: {args.lr}", flush=True)
    print("Identical seed, initialization, sample order, and sampling RNG for all four runs.", flush=True)
    histories, summaries, grids = {}, {}, {}
    columns = ["config", "epoch", "loss", "l1", "mse", "kl", "mae_per_pixel", "mse_per_pixel", "seconds"]
    with (output / "history.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for config in CONFIGS:
            torch.manual_seed(args.seed)
            model = MyVAE().to(device)
            optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
            folder = output / config[0]
            folder.mkdir(exist_ok=True)
            rows = []
            run_start = time.perf_counter()
            for epoch in range(1, args.epochs + 1):
                model.train()
                epoch_start = time.perf_counter()
                totals = torch.zeros(4, device=device, dtype=torch.float64)
                for x in data.split(args.batch_size):
                    optimizer.zero_grad(set_to_none=True)
                    recon, mu, log_var = model(x)
                    terms = loss_terms(recon, x, mu, log_var)
                    loss = objective(terms, config)
                    loss.backward()
                    optimizer.step()
                    totals += torch.stack([loss, terms["l1"], terms["mse"], terms["kl"]]).detach().double() * len(x)
                values = (totals / len(data)).tolist()
                assert all(math.isfinite(value) for value in values), (config[0], epoch, values)
                row = dict(zip(columns[:6], [config[0], epoch, *values]))
                row.update(mae_per_pixel=row["l1"] / 784, mse_per_pixel=row["mse"] / 784,
                           seconds=time.perf_counter() - epoch_start)
                rows.append(row)
                writer.writerow(row)
                handle.flush()
                if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
                    print(f"{config[1]:15s} epoch {epoch:3d}/{args.epochs}: loss={row['loss']:.4f} "
                          f"L1={row['l1']:.4f} MSE={row['mse']:.4f} KL={row['kl']:.4f} "
                          f"({row['seconds']:.2f}s)", flush=True)
            grid = latent_grid(model, device)
            grid.save(folder / "latent_grid.png")
            with Image.open(folder / "latent_grid.png") as saved:
                assert saved.size == (588, 588) and saved.tobytes() == grid.tobytes()
            torch.save(dict(model_state_dict=model.state_dict(), config=config, seed=args.seed,
                            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                            architecture=[784, 256, 64, 2, 64, 256, 784]), folder / "weights.pt")
            histories[config[0]] = rows
            summaries[config[0]] = dict(rows[-1], label=config[1], recon_weight=config[3],
                                      kl_weight=config[4], total_seconds=time.perf_counter() - run_start)
            grids[config[0]] = grid

    plot_losses(histories, output)
    plot_latents(grids, summaries, output)
    summary = dict(
        settings=dict(epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, seed=args.seed,
                      shuffle=False, device=str(device), torch=torch.__version__,
                      architecture=[784, 256, 64, 2, 64, 256, 784], training_images=len(data),
                      latent_range=[-3, 3], grid_points_per_axis=21, deterministic_algorithms=True),
        metric_definition="Pixel sum then sample mean; training averages measured before each optimizer step with sampled z.",
        comparison_note="Weighted total losses have different scales; compare unweighted L1/MSE and latent images separately.",
        results=summaries,
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Results saved to {output}", flush=True)


if __name__ == "__main__":
    main()
