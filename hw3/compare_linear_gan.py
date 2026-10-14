"""Run paired experiments: conda run -n MathModel python hw3/compare_linear_gan.py."""

import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path
import time

import torch
from torch import nn
from torch.nn.utils import spectral_norm
from torch.utils.data import DataLoader
from torchvision import datasets
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "linear_gan_experiments"
CONFIGS = {
    "vae": (0.0, 0.0, False),
    "gan_current": (0.0001, 10.0, True),
    "gan_fixed10": (0.0001, 10.0, False),
    "gan_slow_d": (0.00002, 10.0, False),
    "gan_slow_d_w30": (0.00002, 30.0, False),
}


def notebook_models():
    notebook = json.loads((ROOT / "Myhw3_linear.ipynb").read_text())
    classes = []
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            source = cell["source"]
            tree = ast.parse("".join(source) if isinstance(source, list) else source)
            classes.extend(node for node in tree.body if isinstance(node, ast.ClassDef))
    module = ast.Module(body=classes, type_ignores=[])
    namespace = dict(torch=torch, nn=nn, spectral_norm=spectral_norm)
    exec(compile(module, "notebook-models", "exec"), namespace)
    source_hash = hashlib.sha256(ast.dump(module).encode()).hexdigest()
    return namespace["MyVAE"], namespace["Discriminator"], source_hash


class DigitClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(64 * 7 * 7, 128), nn.ReLU(), nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.net(x)


def model_for(vae_class, variant, device):
    torch.manual_seed(42)
    model = vae_class()
    if variant == "sigmoid":
        model.decoder.append(nn.Sigmoid())
    elif variant == "wide":
        model.decoder = nn.Sequential(
            nn.Linear(2, 128), nn.ReLU(), nn.Linear(128, 512), nn.ReLU(), nn.Linear(512, 784),
        )
    return model.to(device)


def batches(length, seed):
    return DataLoader(range(length), batch_size=256, shuffle=True,
                      generator=torch.Generator().manual_seed(seed))


def vae_losses(reconstructed, x, mu, log_var):
    l1 = (reconstructed - x).abs().flatten(1).sum(1).mean()
    kl = 0.5 * (log_var.exp() + mu.square() - 1 - log_var).sum(1).mean()
    return l1, kl


def pretrain(model, train, variant, epochs, source_hash):
    path = OUT / f"pretrain_{variant}.pt"
    if path.exists():
        saved = torch.load(path, map_location=train.device, weights_only=True)
        assert saved["source_hash"] == source_hash and saved["epochs"] == epochs
        model.load_state_dict(saved["vae"])
        print(f"Loaded {variant} VAE pretraining ({epochs} epochs)", flush=True)
        return
    torch.manual_seed(42)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0004)
    loader = batches(len(train), 42)
    for epoch in range(epochs):
        model.train()
        total = torch.zeros(2, device=train.device)
        for indices in loader:
            x = train[indices.to(train.device)]
            reconstructed, mu, log_var = model(x)
            l1, kl = vae_losses(reconstructed, x, mu, log_var)
            optimizer.zero_grad()
            (l1 + kl).backward()
            optimizer.step()
            total += torch.stack((l1, kl)).detach() * len(x)
        if epoch == 0 or (epoch + 1) % 20 == 0:
            values = (total / len(train)).tolist()
            print(f"{variant} pretrain {epoch + 1}: L1={values[0]:.4f}, KL={values[1]:.4f}", flush=True)
    torch.save(dict(vae=model.state_dict(), source_hash=source_hash, epochs=epochs), path)


def train_classifier(train, labels, test, test_labels):
    torch.manual_seed(1042)
    classifier = DigitClassifier().to(train.device)
    path = OUT / "digit_classifier.pt"
    if path.exists():
        classifier.load_state_dict(torch.load(path, map_location=train.device, weights_only=True))
    else:
        optimizer = torch.optim.Adam(classifier.parameters(), lr=0.001)
        loader = batches(len(train), 1042)
        for epoch in range(4):
            classifier.train()
            for indices in loader:
                indices = indices.to(train.device)
                loss = nn.functional.cross_entropy(classifier(train[indices]), labels[indices])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            print(f"Classifier epoch {epoch + 1}/4 complete", flush=True)
        torch.save(classifier.state_dict(), path)
    classifier.eval().requires_grad_(False)
    with torch.inference_mode():
        predicted = torch.cat([classifier(x).argmax(1) for x in test.split(256)])
    accuracy = (predicted == test_labels).float().mean().item()
    print(f"Independent classifier test accuracy: {accuracy:.4%}", flush=True)
    return classifier, accuracy


def finetune(model, discriminator, train, config, epochs, seed):
    lr_d, adv_weight, ramp = CONFIGS[config]
    torch.manual_seed(seed)
    optimizer_g = torch.optim.Adam(model.parameters(), lr=0.0001, betas=(0.5, 0.999))
    optimizer_d = torch.optim.Adam(discriminator.parameters(), lr=lr_d, betas=(0.5, 0.999))
    loader = batches(len(train), seed)
    history = []
    for epoch in range(epochs):
        model.train()
        totals = torch.zeros(5, device=train.device)
        weight = adv_weight * min(epoch / 5, 1.0) if ramp else adv_weight
        for indices in loader:
            x = train[indices.to(train.device)]
            reconstructed, mu, log_var = model(x)
            # All groups consume the same posterior and prior random draws.
            prior = model.decode(torch.randn(len(x), 2, device=train.device))
            l1, kl = vae_losses(reconstructed, x, mu, log_var)
            adv = d_loss = x.new_zeros(())
            if adv_weight:
                fake_q, fake_p = reconstructed.clamp(0, 1), prior.clamp(0, 1)
                discriminator.requires_grad_(True).train()
                optimizer_d.zero_grad()
                d_loss = (0.5 * (discriminator(x) - 1).square().mean()
                          + 0.25 * discriminator(fake_q.detach()).square().mean()
                          + 0.25 * discriminator(fake_p.detach()).square().mean())
                d_loss.backward()
                optimizer_d.step()
                discriminator.requires_grad_(False).eval()
                adv = (0.25 * (discriminator(fake_q) - 1).square().mean()
                       + 0.25 * (discriminator(fake_p) - 1).square().mean())
            optimizer_g.zero_grad()
            g_loss = l1 + kl + weight * adv
            g_loss.backward()
            optimizer_g.step()
            totals += torch.stack((g_loss, l1, kl, adv, d_loss)).detach() * len(x)
        values = (totals / len(train)).tolist()
        assert torch.isfinite(torch.tensor(values)).all(), (config, epoch, values)
        row = dict(zip(["g_total", "l1", "kl", "adv", "d_loss"], values))
        row.update(epoch=epoch + 1, weight=weight)
        history.append(row)
        print(f"{config} {epoch + 1:02d}/{epochs}: L1={row['l1']:.4f}, "
              f"adv={row['adv']:.4f}, D={row['d_loss']:.4f}", flush=True)
    model.eval()
    discriminator.eval()
    return history


def image_grid(images, rows, columns, scale=1):
    pixels = images.clamp(0, 1).reshape(rows, columns, 28, 28)
    canvas = pixels.permute(0, 2, 1, 3).reshape(rows * 28, columns * 28)
    image = Image.fromarray(canvas.mul(255).byte().cpu().numpy())
    return image.resize((image.width * scale, image.height * scale), Image.Resampling.NEAREST)


@torch.inference_mode()
def evaluate(model, classifier, test, test_labels, first_five, directory):
    directory.mkdir(exist_ok=True)
    model.eval()
    device = test.device
    noise = torch.randn(len(test), 2, generator=torch.Generator().manual_seed(2042)).to(device)
    reconstructed, kls = [], []
    for i, x in enumerate(test.split(256)):
        mu, log_var = model.encode(x)
        z = mu + (0.5 * log_var).exp() * noise[i * 256:i * 256 + len(x)]
        reconstructed.append(model.decode(z))
        kls.append(0.5 * (log_var.exp() + mu.square() - 1 - log_var).sum(1))
    reconstructed = torch.cat(reconstructed)
    recon_pred = torch.cat([classifier(x.clamp(0, 1)).argmax(1) for x in reconstructed.split(256)])
    prior_z = torch.randn(5000, 2, generator=torch.Generator().manual_seed(3042)).to(device)
    prior_raw = torch.cat([model.decode(z) for z in prior_z.split(256)])
    probabilities = torch.cat([classifier(x.clamp(0, 1)).softmax(1) for x in prior_raw.split(256)])
    confidence, predicted = probabilities.max(1)
    counts = torch.bincount(predicted, minlength=10).float()
    frequencies = counts / counts.sum()
    entropy = -(frequencies * frequencies.clamp_min(1e-8).log()).sum().item()
    mu, log_var = model.encode(first_five)
    epsilon = torch.randn(10, 2, generator=torch.Generator().manual_seed(42)).to(device)
    five = model.decode(mu + (0.5 * log_var).exp() * epsilon)
    five_labels = classifier(five.clamp(0, 1)).argmax(1)
    axis = torch.linspace(-3, 3, 21, device=device)
    y, x = torch.meshgrid(axis.flip(0), axis, indexing="ij")
    grid_z = torch.stack((x, y), -1).reshape(-1, 2)
    grid = torch.cat([model.decode(z) for z in grid_z.split(256)])
    image_grid(grid, 21, 21).save(directory / "grid.png")
    image_grid(five, 2, 5, 4).save(directory / "five.png")
    image_grid(prior_raw[:100], 10, 10, 2).save(directory / "prior_100.png")
    image_grid(reconstructed[:100], 10, 10, 2).save(directory / "recon_100.png")
    clipped = prior_raw.clamp(0, 1)
    pair_distance = (clipped[:2500] - clipped[2500:]).abs().mean().item()
    metrics = dict(
        test_mae=(reconstructed - test).abs().mean().item(),
        test_kl=torch.cat(kls).mean().item(),
        test_recon_accuracy=(recon_pred == test_labels).float().mean().item(),
        prior_confidence=confidence.mean().item(),
        prior_high_confidence=(confidence >= 0.9).float().mean().item(),
        prior_class_entropy=entropy,
        prior_class_counts=counts.int().cpu().tolist(),
        prior_pair_mae=pair_distance,
        prior_clipped_fraction=((prior_raw < 0) | (prior_raw > 1)).float().mean().item(),
        five_labels=five_labels.cpu().tolist(),
        five_correct=(five_labels == 5).float().mean().item(),
        five_posterior_std=(0.5 * log_var).exp().cpu().tolist()[0],
    )
    assert grid.shape == (441, 1, 28, 28) and five.shape == (10, 1, 28, 28)
    assert torch.isfinite(prior_raw).all() and pair_distance > 0
    return metrics


def discriminator_diagnostics(model, discriminator, x, config):
    weight = CONFIGS[config][1]
    if not weight:
        return {}
    with torch.random.fork_rng(devices=[x.device.index or 0] if x.is_cuda else []):
        torch.manual_seed(4042)
        model.eval()
        discriminator.eval().requires_grad_(False)
        reconstructed, mu, log_var = model(x)
        prior = model.decode(torch.randn(len(x), 2, device=x.device))
        d_real = discriminator(x)
        d_q, d_p = discriminator(reconstructed.clamp(0, 1)), discriminator(prior.clamp(0, 1))
        l1, _ = vae_losses(reconstructed, x, mu, log_var)
        adv = 0.25 * ((d_q - 1).square().mean() + (d_p - 1).square().mean())
        parameters = tuple(model.decoder.parameters())
        l1_grad = torch.autograd.grad(l1, parameters, retain_graph=True)
        adv_grad = torch.autograd.grad(weight * adv, parameters)
        norm = lambda gradients: torch.cat([g.flatten() for g in gradients]).norm().item()
        return dict(d_real_mean=d_real.mean().item(), d_recon_mean=d_q.mean().item(),
                    d_prior_mean=d_p.mean().item(), decoder_l1_gradient_norm=norm(l1_grad),
                    decoder_weighted_adv_gradient_norm=norm(adv_grad))


def comparison_images(results, names, filename):
    font = ImageFont.load_default(size=16)
    sheet = Image.new("RGB", (1240, 660 * ((len(names) + 1) // 2)), "white")
    five_sheet = Image.new("RGB", (832, 248 * len(names)), "white")
    for i, name in enumerate(names):
        left, top = (i % 2) * 620, (i // 2) * 660
        draw = ImageDraw.Draw(sheet)
        draw.text((left + 16, top + 8), name, fill="black", font=font)
        metrics = results[name]
        draw.text((left + 16, top + 32),
                  f"MAE={metrics['test_mae']:.4f}; prior confidence={metrics['prior_confidence']:.3f}",
                  fill="black", font=font)
        with Image.open(OUT / name / "grid.png") as image:
            sheet.paste(image.convert("RGB"), (left + 16, top + 60))
        ImageDraw.Draw(five_sheet).text((8, i * 248 + 100), name, fill="black", font=font)
        with Image.open(OUT / name / "five.png") as image:
            five_sheet.paste(image.convert("RGB"), (256, i * 248 + 8))
    sheet.save(OUT / f"grids_{filename}.png")
    five_sheet.save(OUT / f"fives_{filename}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["initial", "structure"], default="initial")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--pretrain-epochs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=142, help="Paired fine-tuning seed; pretraining remains fixed.")
    parser.add_argument("--configs", nargs="+", choices=list(CONFIGS), help="Subset of initial comparisons.")
    parser.add_argument("--gan-config", choices=[k for k in CONFIGS if k != "vae"], default="gan_slow_d")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vae_class, d_class, source_hash = notebook_models()
    data = ROOT / "data" if (ROOT / "data" / "MNIST").exists() else ROOT.parent / "hw2" / "data"
    train_data = datasets.MNIST(data, train=True, download=False)
    test_data = datasets.MNIST(data, train=False, download=False)
    train = train_data.data.unsqueeze(1).float().div_(255).to(device)
    test = test_data.data.unsqueeze(1).float().div_(255).to(device)
    labels, test_labels = train_data.targets.to(device), test_data.targets.to(device)
    first_five_index = (train_data.targets == 5).nonzero()[0].item()
    first_five = train[first_five_index:first_five_index + 1]
    image_grid(first_five, 1, 1, 4).save(OUT / "first_five_input.png")
    image_grid(test[:100], 10, 10, 2).save(OUT / "test_inputs_100.png")
    classifier, accuracy = train_classifier(train, labels, test, test_labels)
    torch.manual_seed(1042)
    initial_d = d_class().state_dict()
    summary_path = OUT / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else dict(results={}, settings={})
    summary["settings"].pop("finetune_seed", None)
    for metrics in summary["results"].values():
        if "config" in metrics:
            metrics.setdefault("finetune_seed", 142)
    summary["settings"].update(
        device=str(device), torch_version=torch.__version__, batch_size=256,
        pretrain_epochs=args.pretrain_epochs, finetune_epochs=args.epochs, lr_g=0.0001,
        init_seed=42, classifier_test_accuracy=accuracy,
        finetune_seeds=sorted(set(summary["settings"].get("finetune_seeds", [142])) | {args.seed}),
        notebook_models_sha256=source_hash, first_five_index=first_five_index,
        configs={name: dict(lr_d=v[0], adv_weight=v[1], ramp=v[2]) for name, v in CONFIGS.items()},
    )
    variants = ["linear"] if args.stage == "initial" else ["sigmoid", "wide"]
    names = []
    for variant in variants:
        baseline = model_for(vae_class, variant, device)
        pretrain(baseline, train, variant, args.pretrain_epochs, source_hash)
        baseline_name = f"pretrained_{variant}"
        summary["results"][baseline_name] = evaluate(baseline, classifier, test, test_labels,
                                                      first_five, OUT / baseline_name)
        names.append(baseline_name)
        configs = (args.configs or list(CONFIGS)) if args.stage == "initial" else ["vae", args.gan_config]
        for config in configs:
            name = config if variant == "linear" else f"{variant}_{config}"
            if args.seed != 142:
                name += f"_seed{args.seed}"
            model = model_for(vae_class, variant, device)
            model.load_state_dict(baseline.state_dict())
            discriminator = d_class().to(device)
            discriminator.load_state_dict(initial_d)
            start = time.perf_counter()
            history = finetune(model, discriminator, train, config, args.epochs, args.seed)
            directory = OUT / name
            metrics = evaluate(model, classifier, test, test_labels, first_five, directory)
            metrics.update(discriminator_diagnostics(model, discriminator, train[:256], config))
            metrics.update(seconds=time.perf_counter() - start, variant=variant, config=config,
                           finetune_seed=args.seed)
            summary["results"][name] = metrics
            (directory / "history.json").write_text(json.dumps(history, indent=2) + "\n")
            torch.save(dict(vae=model.state_dict(), discriminator=discriminator.state_dict()), directory / "weights.pt")
            summary_path.write_text(json.dumps(summary, indent=2) + "\n")
            print(f"RESULT {name}: MAE={metrics['test_mae']:.5f}, "
                  f"recon accuracy={metrics['test_recon_accuracy']:.3%}, "
                  f"prior confidence={metrics['prior_confidence']:.4f}, "
                  f"five={metrics['five_labels']}", flush=True)
            names.append(name)
    filename = args.stage if args.seed == 142 else f"{args.stage}_seed{args.seed}"
    comparison_images(summary["results"], names, filename)
    columns = ["name", "test_mae", "test_recon_accuracy", "prior_confidence", "prior_high_confidence",
               "prior_class_entropy", "prior_pair_mae", "prior_clipped_fraction", "five_correct"]
    with (OUT / "metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for name, metrics in summary["results"].items():
            writer.writerow(dict(name=name, **{key: metrics[key] for key in columns[1:]}))
    print(f"PASS: completed {args.stage} comparisons; results in {OUT}", flush=True)


if __name__ == "__main__":
    main()
