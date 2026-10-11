"""Convolutional MNIST VAE with a two-dimensional latent space.

Train with:
conda run -n MathModel python hw2/compare_vae_architectures.py \
    --models baseline_relu conv_relu --output hw2/convolution_comparison

Pooling comparison:
conda run -n MathModel python hw2/compare_vae_architectures.py \
    --models conv_relu conv_hidden_relu conv_pool_hidden_relu \
    --output hw2/pooling_comparison
"""

import torch
from torch import nn


class ConvVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(1),
        )
        self.fc_mu = nn.Linear(64 * 7 * 7, 2)
        self.fc_var = nn.Linear(64 * 7 * 7, 2)
        self.decoder = nn.Sequential(
            nn.Linear(2, 64 * 7 * 7),
            nn.ReLU(),
            nn.Unflatten(1, (64, 7, 7)),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, kernel_size=4, stride=2, padding=1),
            nn.Flatten(1),
        )

    def encode(self, x):
        hidden = self.encoder(x.reshape(x.shape[0], 1, 28, 28))
        return self.fc_mu(hidden), self.fc_var(hidden)

    def decode(self, z):
        return self.decoder(z)

    def reparameterize(self, mu, log_var):
        return mu + torch.randn_like(mu) * (0.5 * log_var).exp()

    def forward(self, x):
        mu, log_var = self.encode(x)
        z = self.reparameterize(mu, log_var)
        return self.decode(z), mu, log_var


class ProjectedConvVAE(ConvVAE):
    def __init__(self):
        super().__init__()
        self.encoder.append(nn.Linear(64 * 7 * 7, 64))
        self.encoder.append(nn.ReLU())
        self.fc_mu = nn.Linear(64, 2)
        self.fc_var = nn.Linear(64, 2)


class PooledConvVAE(ProjectedConvVAE):
    def __init__(self):
        super().__init__()
        first, second = self.encoder[0], self.encoder[2]
        first.stride = second.stride = (1, 1)
        # ceil_mode preserves 27->14 and 13->7, matching the existing decoder.
        self.encoder = nn.Sequential(
            first, self.encoder[1], nn.MaxPool2d(2, ceil_mode=True),
            second, self.encoder[3], nn.MaxPool2d(2, ceil_mode=True),
            self.encoder[4], self.encoder[5], self.encoder[6],
        )


def self_check():
    model = ConvVAE()
    x = torch.rand(3, 1, 28, 28)
    assert model.encoder[:2](x).shape == (3, 32, 14, 14)
    assert model.encoder[:4](x).shape == (3, 64, 7, 7)
    flat_mu, flat_log_var = model.encode(x.flatten(1))
    image_mu, image_log_var = model.encode(x)
    torch.testing.assert_close(flat_mu, image_mu)
    torch.testing.assert_close(flat_log_var, image_log_var)
    recon, mu, log_var = model(x)
    assert recon.shape == (3, 784) and mu.shape == log_var.shape == (3, 2)
    samples = model.reparameterize(mu[:1].expand(10, -1), log_var[:1].expand(10, -1))
    assert samples.shape == (10, 2) and torch.isfinite(samples).all()
    l1 = (recon - x.flatten(1)).abs().sum(1).mean()
    kl = -0.5 * (1 + log_var - mu.square() - log_var.exp()).sum(1).mean()
    (l1 + kl).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert sum(p.numel() for p in model.parameters()) == 88645
    print("PASS: ConvVAE spatial sizes, flat/image inputs, L1 + KL gradients, and 88,645 parameters", flush=True)
    torch.manual_seed(42)
    projected = ProjectedConvVAE()
    torch.manual_seed(42)
    pooled = PooledConvVAE()
    assert all(torch.equal(a, b) for a, b in zip(projected.parameters(), pooled.parameters()))
    assert pooled.encoder[:1](x).shape == (3, 32, 27, 27)
    assert pooled.encoder[:3](x).shape == (3, 32, 14, 14)
    assert pooled.encoder[:4](x).shape == (3, 64, 13, 13)
    assert pooled.encoder[:6](x).shape == (3, 64, 7, 7)
    assert sum(isinstance(m, nn.MaxPool2d) for m in pooled.modules()) == 2
    for model in (projected, pooled):
        assert model.encoder(x).shape == (3, 64)
        assert sum(p.numel() for p in model.parameters()) == 277125
        recon, mu, log_var = model(x)
        assert recon.shape == (3, 784) and mu.shape == log_var.shape == (3, 2)
        l1 = (recon - x.flatten(1)).abs().sum(1).mean()
        kl = -0.5 * (1 + log_var - mu.square() - log_var.exp()).sum(1).mean()
        (l1 + kl).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    print("PASS: projection/pooling shapes, gradients, identical initial weights, and matched parameter counts", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    self_check()
