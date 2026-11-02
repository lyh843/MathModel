import torch
import torch.nn as nn
import torch.nn.functional as F 
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from pathlib import Path
from torchvision.utils import save_image
import matplotlib.pyplot as plt

torch.manual_seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
output_dir = Path('output')
output_dir.mkdir(exist_ok=True)

train_data = datasets.MNIST(root='./data', train=True, download=True, transform=transforms.ToTensor())
train_dataloader = DataLoader(train_data, batch_size=256, shuffle=True, generator=torch.Generator().manual_seed(42))

# 以卷积网路为内核的VQVAE
class MyConvVQVAE(nn.Module):
    def __init__(self, beta=1.0):
        super().__init__()
        self.beta = beta
        
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),   # [B, 1, 28, 28] --> [B, 32, 14, 14]
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),    # [B, 32, 14, 14] --> [B, 32, 14, 14]
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # [B, 32, 14, 14] --> [B, 64, 7, 7]
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),    # [B, 64, 7, 7] --> [B, 64, 7, 7]
            nn.ReLU(),
            nn.Conv2d(64, 32, kernel_size=1)    # [B, 64, 7, 7] --> [B, 32, 7, 7]
        )
        
        self.codebook = nn.Embedding(64, 32)
        nn.init.uniform_(self.codebook.weight, -1.0 / 64, 1.0 /64)
        
        self.decoder = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),    # [B, 32, 7, 7] --> [B, 64, 7, 7]
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),    # [B, 64, 7, 7] --> [B, 64, 7, 7]
            nn.ReLU(),
            nn.Upsample(size=(14, 14), mode="bilinear", align_corners=True),    # [B, 64, 7, 7] --> [B, 64, 14, 14]
            nn.Conv2d(64, 32, kernel_size=3, padding=1),    # [B, 64, 14, 14] --> [B, 32, 14, 14]
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),    # [B, 32, 14, 14] --> [B, 32, 14, 14]
            nn.ReLU(),
            nn.Upsample(size=(28, 28), mode="bilinear", align_corners=True),    # [B, 32, 14, 14] --> [B, 32, 28, 28]
            nn.Conv2d(32, 1, kernel_size=3, padding=1)      # [B, 32, 28, 28] --> [B, 1, 28, 28]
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
                indices = torch.randint(64, (vectors.shape[0],), device=input.device)
            else:
                distance = torch.cdist(vectors, self.codebook.weight, p=2)
                indices = distance.topk(k=rank, dim=1, largest=False, sorted=True).indices[:, -1]
        
        quantized = self.codebook(indices)  # [N, 32]
        output = (quantized.reshape(batch_size, height, width, channels).permute(0, 3, 1, 2).contiguous())
        indices = indices.reshape(batch_size, height, width)
        
        return output, indices

    def forward(self, input):
        z_encoder = self.encode(input)
        z_quantize, indices = self.quantize(z_encoder)
        z_st = z_encoder + (z_quantize - z_encoder).detach()
        output = self.decode(z_st)
        
        recon_loss = F.l1_loss(input, output)
        codebook_loss = F.mse_loss(z_encoder.detach(), z_quantize)
        commitment_loss = self.beta * F.mse_loss(z_encoder, z_quantize.detach())
        
        loss = recon_loss + codebook_loss + commitment_loss
        
        return output, loss, recon_loss, codebook_loss, commitment_loss, indices

# 在MyConvVQVAE的基础上，把codebook的选择改用Transformer网络来进行选择
class MyConvTFVQVAE(MyConvVQVAE):
    def __init__(self, beta=1.0):
        super().__init__(beta)
        self.embedding_dim = 32
        self.selector = nn.Sequential(
            nn.TransformerEncoderLayer(d_model=32, nhead=1, dim_feedforward=128, dropout=0, batch_first=True, norm_first=True),
            nn.Linear(32, 64))
    
    def code_scores(self, z_encoder):
        return self.selector(z_encoder.flatten(2).transpose(1, 2))
    
    def quantize(self, z_encoder, random=False, rank=1):
        batch, channels, height, width = z_encoder.shape
        scores = self.code_scores(z_encoder)
        
        if random:
            indices = torch.randint(64, (batch, height * width), device=z_encoder.device)
        else:
            indices = scores.topk(rank, dim=-1, largest=True, sorted=True).indices[:, :, -1]
        
        z_quantized = self.codebook(indices).transpose(1, 2).reshape_as(z_encoder)
        return z_quantized, indices.reshape(batch, height, width), scores
    
    def forward(self, images):
        z_encoder = self.encode(images)
        z_quantized, indices, scores = self.quantize(z_encoder)
        
        prob = scores.softmax(dim=-1)
        soft_quantized = prob @ self.codebook.weight.detach()
        soft_quantized = soft_quantized.transpose(1, 2).reshape_as(z_encoder)
        
        z_st = z_encoder + (z_quantized - z_encoder).detach()
        z_st = z_st + (soft_quantized - soft_quantized.detach())
        output = self.decode(z_st)
        
        recon_loss = F.l1_loss(output, images)
        codebook_loss = F.mse_loss(z_quantized, z_encoder.detach())
        commitment_loss = self.beta * F.mse_loss(z_quantized.detach(), z_encoder)
        loss = recon_loss + codebook_loss + commitment_loss
        return output, loss, recon_loss, codebook_loss, commitment_loss, indices

# 模型训练函数
def train_model(model, dataloader, epochs=100, lr=4e-5):
    device = next(model.parameters()).device
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for epoch in range(epochs):
        model.train()
        totals_loss = torch.zeros(4, device=device)
        codes_count = torch.zeros(64, device=device, dtype=torch.long)
        for images, _ in dataloader:
            images = images.to(device, non_blocking=True)
            output, loss, recon_loss, codebook_loss, commitment_loss, indices = model(images)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            totals_loss += torch.stack((loss, recon_loss, codebook_loss, commitment_loss)).detach() * len(images)
            codes_count += torch.bincount(indices.flatten(), minlength=64)
            
        loss, recon_loss, codebook_loss, commitment_loss = (totals_loss / len(train_data)).tolist()
        used_codes = (codes_count > 0).sum().item()
        print(f"{type(model).__name__} {epoch + 1:02d}/{epochs}: loss={loss:.4f}, recon_loss={recon_loss:.4f}, codebook_loss={codebook_loss:.4f}, commitment_loss={commitment_loss:.4f}, codes_counts={used_codes}/64")

# 结果图像存储函数
def show_comparison(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pixels = torch.cat(rows).detach().cpu().clamp(0, 1)
    save_image(pixels, path, nrow=rows[0].shape[0], padding=2)

# 任务一函数
@torch.no_grad()
def reconstruct_digits(model, images, path):
    model.eval()
    output, loss, recon_loss, codebook_loss, commitment_loss, indices = model(images)
    show_comparison([images, output], path)
    print("整体的重构损失(L1):", recon_loss.item())
    
# 任务二函数
@torch.no_grad()
def reconstruct_noisy(model, image, path):
    model.eval()
    sigmas = [5 / 255, 10 / 255, 20 / 255, 40 / 255, 80 / 255]
    noisy_images = []
    outputs = []
    
    noise = torch.randn(image.shape, generator=torch.Generator().manual_seed(42)).to(image)
    for sigma in sigmas:
        noisy = image + noise * sigma
        output = model(noisy)[0]
        noisy_images.append(noisy)
        outputs.append(output)
        
        input_l1 = F.l1_loss(noisy, image).item()
        output_l1 = F.l1_loss(output, image).item()
        
        print(f"sigma={sigma:.5}: 加噪输入与原图 L1={input_l1:.4f}, 重建与原图 L1={output_l1:.4f}")
    
    show_comparison([torch.cat(noisy_images), torch.cat(outputs)], path)

# 任务三函数
@torch.no_grad()
def compare_quantization(model, image, path):
    model.eval()
    encoded = model.encode(image)
    outputs = [image]
    losses = []
    
    for option in ({"rank": 1}, {"rank": 2}, {"random": True}):
        quantized = model.quantize(encoded, **option)[0]
        output = model.decode(quantized)
        outputs.append(output)
        losses.append(F.l1_loss(output, image).item())
    
    show_comparison([torch.cat(outputs)], path)
    print("第一近邻、第二近邻、随机量化的重构损失(L1):", [round(loss, 4) for loss in losses])

# ConvVQVAE 训练过程
conv_model = MyConvVQVAE().to(device)
train_model(conv_model, train_dataloader)
    
# TFVQVAE 训练过程
tf_model = MyConvTFVQVAE().to(device)
train_model(tf_model, train_dataloader)

# 任务一：给出数字0-9作为输入对应的重建结果
first_indices = [(train_data.targets == digit).nonzero(as_tuple=True)[0][0].item() for digit in range(10)]
first_images = torch.stack([train_data[index][0] for index in first_indices]).to(device)

reconstruct_digits(conv_model, first_images, output_dir / "conv_digits.png")
reconstruct_digits(tf_model, first_images, output_dir / "tf_digits.png")

# 任务二：给出数字5添加标准差的高斯噪声后作为输入对应的重建结果
reconstruct_noisy(conv_model, first_images[5:6], output_dir / "conv_noisy.png")
reconstruct_noisy(tf_model, first_images[5:6], output_dir / "tf_noisy.png")

# 任务三：以数字5的第一个样本为输入，分别采用第二近邻量化和随机codebook量化，展示对应重建结果
compare_quantization(conv_model, first_images[5:6], output_dir / "conv_quantization.png")
compare_quantization(tf_model, first_images[5:6], output_dir / "tf_quantization.png")

# 热力图展示，对比两个模型使用的 codebook 向量数量
@torch.no_grad()
def show_code_usage(model, dataloader, path):
    model.eval()
    counts = torch.zeros(64, device=device, dtype=torch.long)
    
    for images, _ in dataloader:
        images = images.to(device)
        encoded = model.encode(images)
        indices = model.quantize(encoded)[1]
        
        counts += torch.bincount(indices.flatten(), minlength=64)

    percentages = (100 * counts.float() / counts.sum()).cpu()
    vmax = percentages.max().item()
    
    dataset = dataloader.dataset
    images = torch.stack([dataset[i][0] for i in range(min(256, len(dataset)))])
    encoded = model.encode(images.to(device))
    features = encoded.permute(0, 2, 3, 1).reshape(-1, 32).cpu()
    codebook = model.codebook.weight.detach().cpu()
    
    points = torch.cat([features, codebook])
    points = points - points.mean(dim=0)
    _, vectors = torch.linalg.eigh(points.T @ points)
    xy = (points @ vectors[:, -2:].flip(1)).numpy()
    feature_xy, code_xy = xy[:-64], xy[-64:]
    used = (counts > 0).cpu().numpy()
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    cmap = plt.get_cmap("YlOrRd").copy()
    cmap.set_bad("#e9edf0")
    grid = percentages.reshape(8, 8).clone()
    grid[grid == 0] = float('nan')
    heatmap = ax1.imshow(grid.numpy(), cmap=cmap, vmin=0, vmax=vmax)
    
    for code in range(64):
        value = percentages[code].item()
        ax1.text(code % 8, code // 8, f"{code}\n{value:.1f}%", ha="center", va="center", fontsize=8, color="white" if value > 0.6 * vmax else "black")
    
    ax1.set_title(f"{type(model).__name__}: {used.sum()}/64 codes")
    ax1.axis("off")
    fig.colorbar(heatmap, ax=ax1, label="Usage (%)")
    
    density = ax2.hexbin(feature_xy[:, 0], feature_xy[:, 1], gridsize=45, bins="log", mincnt=1, cmap="Blues")
    ax2.scatter(code_xy[~used, 0], code_xy[~used, 1], facecolors="none", edgecolors="gray", label="Unused codes")
    ax2.scatter(code_xy[used, 0], code_xy[used, 1], color="darkorange", marker="D", label="Used codes")
    ax2.set(title="Encoder features and codebook", xlabel="PC1", ylabel="PC2")
    ax2.legend()
    fig.colorbar(density, ax=ax2, label="Vectors per hexagon (log)")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    plt.close(fig)

show_code_usage(conv_model, train_dataloader, output_dir / "conv_code_usage.png")
show_code_usage(tf_model, train_dataloader, output_dir / "tf_code_usage.png")