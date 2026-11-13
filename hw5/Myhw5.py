import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from pathlib import Path
from PIL import Image, ImageDraw

torch.manual_seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

train_data = datasets.MNIST(root='./data', train=True, download=True, transform=transforms.ToTensor())
train_dataloader = DataLoader(train_data, 256, shuffle=True, generator=torch.Generator().manual_seed(42))
output_dir = Path('output')
output_dir.mkdir(exist_ok=True)

# 一、模型架构
class SelfAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        
    def forward(self, x):
        b, n, d = x.shape
        qkv = self.qkv(x).reshape(b, n, 3, self.heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        scores = q @ k.transpose(-2, -1)
        scores = scores / (self.head_dim ** 0.5)
        weights = scores.softmax(dim=-1)
        z = weights @ v
        return self.proj(z.transpose(1, 2).reshape(b, n, d))
    
class SwiGLU(nn.Module):
    def __init__(self, dim, hidden_dim):
        super().__init__()
        hidden_dim = int(hidden_dim * 2 / 3)
        self.w12 = nn.Linear(dim, hidden_dim * 2)
        self.w3 = nn.Linear(hidden_dim, dim)
        
    def forward(self, x):
        x12 = self.w12(x)
        x1, x2 = x12.chunk(2, dim=-1)
        return self.w3(F.silu(x1) * x2)
    
class TransformerBlock(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.attention = SelfAttention(dim, heads)
        self.mlp = SwiGLU(dim, 4 * dim)
    
    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        return x + self.mlp(self.norm2(x))

class MyTransformer(nn.Module):
    def __init__(self, patch_size=4, dim=64, heads=4):
        super().__init__()
        self.patch_size = patch_size
        self.embedding = nn.Linear(patch_size ** 2, dim)
        self.block = nn.Sequential(
            TransformerBlock(dim, heads),
            TransformerBlock(dim, heads),
            TransformerBlock(dim, heads),
            TransformerBlock(dim, heads)
        )
        self.dim = dim
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, patch_size ** 2)
    
    def patchify(self, x, patch_size):
        b, _, h, w = x.shape
        output = x.reshape(b, 1, h // patch_size, patch_size, w // patch_size, patch_size)
        output = output.permute(0, 2, 4, 1, 3, 5).reshape(b, (h // patch_size) * (w // patch_size), patch_size ** 2)
        return output
    
    def unpatchify(self, tokens, h, w, patch_size):
        output = tokens.reshape(tokens.shape[0], h // patch_size, w // patch_size, 1, patch_size, patch_size)
        output = output.permute(0, 3, 1, 4, 2, 5).reshape(tokens.shape[0], 1, h, w)
        return output
    
    def position_2d(self, grid_height, grid_width, dim, device, dtype):
        rows = torch.arange(grid_height, device=device)
        cols = torch.arange(grid_width, device=device)        
        y, x = torch.meshgrid(rows, cols, indexing='ij')
        
        n_freq = dim // 4
        freq = 10000.0 ** (-torch.arange(n_freq, device=device).float() / n_freq)
        
        y_angles = y.flatten().unsqueeze(1) * freq
        x_angles = x.flatten().unsqueeze(1) * freq
        
        position = torch.cat([y_angles.sin(), y_angles.cos(), x_angles.sin(), x_angles.cos()], dim=-1)
        
        return position.to(dtype).unsqueeze(0)
    
    def forward(self, x):
        h, w = x.shape[-2:]
        tokens = self.embedding(self.patchify(x, self.patch_size))
        tokens = tokens + self.position_2d(h // self.patch_size, w // self.patch_size, self.dim, x.device, tokens.dtype)
        predicted_patches = self.head(self.norm(self.block(tokens)))
        return self.unpatchify(predicted_patches, h, w, self.patch_size)

# 二、辅助函数
def cal_psnr(pred, target):
    mse = (pred - target).square().flatten(1).mean(1)
    return -10 * torch.log10(mse)

def cal_l1(pred, target):
    l1 = (pred - target).abs().flatten(1).mean(1)
    return l1

def save_comparison(rows, labels, filename):
    tile, gap, left, top = 84, 8, 120, 28
    canvas = Image.new('RGB', (left + len(labels) * (tile + gap), top + 3 * (tile + gap)), 'white')
    draw = ImageDraw.Draw(canvas)
    for j, label in enumerate(labels):
        draw.text((left + j * (tile + gap) + tile // 2, 8), str(label), fill='black', anchor='mt')
    for i, (images, name) in enumerate(zip(rows, ['Original', 'Noisy', 'Denoised'])):
        draw.text((8, top + i * (tile + gap) + tile // 2), name, fill='black')
        pixels = images.detach().cpu().clamp(0, 1).mul(255).round().byte()
        for j in range(len(labels)):
            image = Image.fromarray(pixels[j, 0].numpy()).resize((tile, tile), Image.Resampling.NEAREST)
            canvas.paste(image, (left + j * (tile + gap), top + i * (tile + gap)))
    canvas.save(output_dir / filename)
    
@torch.no_grad()
def denoise_and_save(model, images, labels, filename):
    model.eval()
    images = images.to(device)
    noise = torch.randn(images.shape, generator=torch.Generator().manual_seed(42)).to(device)
    noisy = images + 50 / 255 * noise
    result = model(noisy)
    input_psnr = cal_psnr(noisy, images).tolist()
    output_psnr = cal_psnr(result, images).tolist()
    input_l1 = cal_l1(noisy, images).tolist()
    output_l1 = cal_l1(result, images).tolist()
    save_comparison([images, noisy, result], labels, filename)
    for label, psnr_before, psnr_after, l1_before, l1_after in zip(labels, input_psnr, output_psnr, input_l1, output_l1):
        print(f'{label}: noisy PSNR={psnr_before:.3f} dB, denoised PSNR={psnr_after:.3f} dB, noisy L1={l1_before:.3f}, denoised L1={l1_after:.3f}')
        
# 三、训练代码
model = MyTransformer().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
epochs = 20

for epoch in range(epochs):
    model.train()
    total_loss = 0.0
    for batch_index, (images, _) in enumerate(train_dataloader):
        images = images.to(device)
        noisy = images + 50 / 255 * torch.randn_like(images)
        result = model(noisy)
        
        loss = F.l1_loss(result, images)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * len(images)
        
    print(f"Epoch {epoch + 1:02d}/{epochs}: L1={total_loss / len(train_data):.5f}")

# 四、任务一：0-9高斯噪声
indices = [(train_data.targets == digit).nonzero(as_tuple=True)[0][0].item() for digit in range(10)]
first_images = torch.stack([train_data[index][0] for index in indices])
first_labels = [str(digit) for digit in range(10)]
denoise_and_save(model, first_images, first_labels, '01_training_first_10.png')

# 五、任务二：test.png去噪
with Image.open("test.png") as image:
    image = image.convert('L')
    test_image = transforms.ToTensor()(image).unsqueeze(0)
    
denoise_and_save(model, test_image, ['test.png'], '02_test_png.png')
