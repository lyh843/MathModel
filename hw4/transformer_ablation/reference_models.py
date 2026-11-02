"""Original configurable models used for the recorded three-way ablation."""

import torch
from torch import nn
from torch.nn import functional as F


class MyConvVQVAE(nn.Module):
    def __init__(self, num_codes=64):
        super().__init__()
        self.num_codes = num_codes
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 32, kernel_size=1),
        )
        self.codebook = nn.Embedding(num_codes, 32)
        nn.init.uniform_(self.codebook.weight, -1.0 / num_codes, 1.0 / num_codes)
        self.decoder = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Upsample(size=(14, 14), mode="bilinear", align_corners=True),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Upsample(size=(28, 28), mode="bilinear", align_corners=True),
            nn.Conv2d(32, 1, kernel_size=3, padding=1),
        )

    def encode(self, input):
        return self.encoder(input)

    def decode(self, input):
        return self.decoder(input)

    def quantize(self, input, random=False, rank=1):
        batch_size, channels, height, width = input.shape
        vectors = input.permute(0, 2, 3, 1).reshape(-1, channels)
        with torch.no_grad():
            if random:
                indices = torch.randint(self.num_codes, (vectors.shape[0],), device=input.device)
            else:
                distances = torch.cdist(vectors, self.codebook.weight, p=2)
                indices = distances.topk(k=rank, dim=1, largest=False, sorted=True).indices[:, -1]
        quantized = self.codebook(indices)
        output = (quantized.reshape(batch_size, height, width, channels).permute(0, 3, 1, 2).contiguous())
        indices = indices.reshape(batch_size, height, width)
        return output, indices

    def forward(self, input):
        z_encoder = self.encode(input)
        z_quan, indices = self.quantize(z_encoder)
        codebook_loss = F.mse_loss(z_encoder.detach(), z_quan)
        commitment_loss = F.mse_loss(z_encoder, z_quan.detach())
        z_st = z_encoder + (z_quan - z_encoder).detach()
        output = self.decode(z_st)
        reconstruction_loss = F.l1_loss(input, output)
        loss = reconstruction_loss + codebook_loss + commitment_loss
        return output, loss, reconstruction_loss, codebook_loss, commitment_loss, indices


class MyConvTFVQVAE(MyConvVQVAE):
    def __init__(self, num_codes=64, nhead=4, use_position=True):
        super().__init__(num_codes)
        self.embedding_dim = 32
        self.use_position = use_position
        self.position = nn.Parameter(torch.randn(1, 49, 32) * 0.02, requires_grad=use_position)
        layer = nn.TransformerEncoderLayer(
            d_model=32, nhead=nhead, dim_feedforward=128,
            dropout=0.0, batch_first=True, norm_first=True
        )
        self.selector = nn.TransformerEncoder(
            layer, num_layers=1, enable_nested_tensor=False
        )
        self.code_head = nn.Linear(32, num_codes)
        self.temperature = 1.0

    def code_scores(self, z_e):
        tokens = z_e.flatten(2).transpose(1, 2)
        if self.use_position:
            tokens = tokens + self.position
        return self.code_head(self.selector(tokens))

    def quantize(self, z_e, random=False, rank=1):
        batch, channels, height, width = z_e.shape
        if random:
            indices = torch.randint(self.num_codes, (batch, height * width), device=z_e.device)
        else:
            scores = self.code_scores(z_e)
            indices = scores.topk(rank, dim=-1).indices[..., -1]
        z_q = self.codebook(indices).transpose(1, 2).reshape_as(z_e)
        return z_q, indices.reshape(batch, height, width)

    def forward(self, images):
        z_e = self.encode(images)
        scores = self.code_scores(z_e)
        if self.training:
            assignments = F.gumbel_softmax(scores, tau=self.temperature, hard=True, dim=-1)
            indices = assignments.argmax(dim=-1)
        else:
            indices = scores.argmax(dim=-1)
        z_q = self.codebook(indices).transpose(1, 2).reshape_as(z_e)
        codebook_loss = F.mse_loss(z_q, z_e.detach())
        commitment_loss = F.mse_loss(z_e, z_q.detach())
        z_st = z_e + (z_q - z_e).detach()
        if self.training:
            selected = assignments @ self.codebook.weight.detach()
            selected = selected.transpose(1, 2).reshape_as(z_e)
            z_st = z_st + (selected - selected.detach())
        output = self.decode(z_st)
        recon_loss = F.l1_loss(output, images)
        loss = recon_loss + codebook_loss + commitment_loss
        return (output, loss, recon_loss, codebook_loss, commitment_loss, indices.reshape(images.shape[0], 7, 7))
