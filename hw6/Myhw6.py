import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from PIL import Image, ImageDraw
from pathlib import Path


# 数据集获取、超参数设置
torch.manual_seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

train_data = datasets.MNIST(root="./data", train=True, download=True, transform=transforms.ToTensor())
test_data = datasets.MNIST(root="./data", train=False, download=True, transform=transforms.ToTensor())
train_dataloader = DataLoader(train_data, batch_size=128, shuffle=True, generator=torch.Generator().manual_seed(42))
output_dir = Path("output")
output_dir.mkdir(exist_ok=True)

NULL_LABEL = 10
LABEL_DROP_PROB = 0.1
GUIDANCE_SCALE = 4.0


# 网络架构
class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        freq = torch.exp(-math.log(10000) * torch.arange(dim // 2) / (dim // 2 - 1))
        self.register_buffer('freq', freq)
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        
    def forward(self, t):
        angles = 1000 * t[:, None] * self.freq[None]
        return self.mlp(torch.cat([angles.sin(), angles.cos()], dim=1))
    
class ConditionalResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, condition_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.condition = nn.Sequential(nn.SiLU(), nn.Linear(condition_dim, 2 * out_channels))
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.skip = nn.Identity() if in_channels == out_channels else nn.Conv2d(in_channels, out_channels, 1)
        
    def forward(self, x, condition):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.condition(condition)[:, :, None, None].chunk(2, dim=1)
        h = self.norm2(h) * (1 + scale) + shift
        return self.skip(x) + self.conv2(F.silu(h))
    
class ConditionalUNet(nn.Module):
    def __init__(self, base_channels=32, condition_dim=128):
        super().__init__()
        self.time_embed = TimeEmbedding(condition_dim)
        self.label_embed = nn.Embedding(11, condition_dim)
        self.input = nn.Conv2d(1, base_channels, 3, padding=1)
        self.encoder1 = ConditionalResBlock(base_channels, base_channels, condition_dim)
        self.down_sample1 = nn.Conv2d(base_channels, 2 * base_channels, 3, stride=2, padding=1)
        self.encoder2 = ConditionalResBlock(2 * base_channels, 2 * base_channels, condition_dim)
        self.down_sample2 = nn.Conv2d(2 * base_channels, 4 * base_channels, 3, stride=2, padding=1)
        self.mid1 = ConditionalResBlock(4 * base_channels, 4 * base_channels, condition_dim)
        self.mid2 = ConditionalResBlock(4 * base_channels, 4 * base_channels, condition_dim)
        self.up_sample2 = nn.Conv2d(4 * base_channels, 2 * base_channels, 3 ,padding=1)
        self.decoder2 = ConditionalResBlock(4 * base_channels, 2 * base_channels, condition_dim)
        self.up_sample1 = nn.Conv2d(2 * base_channels, base_channels, 3, padding=1)
        self.decoder1 = ConditionalResBlock(2 * base_channels, base_channels, condition_dim)
        self.output = nn.Sequential(nn.GroupNorm(8, base_channels), nn.SiLU(), nn.Conv2d(base_channels, 1, 3, padding=1))
    
    def forward(self, x, t, labels):
        condition = self.time_embed(t) + self.label_embed(labels)
        e1 = self.encoder1(self.input(x), condition)
        e2 = self.encoder2(self.down_sample1(e1), condition)
        h = self.mid2(self.mid1(self.down_sample2(e2), condition), condition)
        h = self.up_sample2(F.interpolate(h, size=e2.shape[-2:], mode='nearest'))
        h = self.decoder2(torch.cat([h, e2], dim=1), condition)
        h = self.up_sample1(F.interpolate(h, size=e1.shape[-2:], mode='nearest'))
        h = self.decoder1(torch.cat([h, e1], dim=1), condition)
        return self.output(h)


# 模型训练
model = ConditionalUNet().to(device)
epochs = 30
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
history = []

for epoch in range(epochs):
    model.train()
    total_loss = torch.zeros((), device=device)
    for images, labels in train_dataloader:
        x1, labels = images.to(device), labels.to(device)
        x0 = torch.randn_like(x1)
        t = torch.rand(len(x1), device=device)
        weight = t.reshape(-1, 1, 1, 1)
        xt = (1 - weight) * x0 + weight * x1
        drop_label = torch.rand(len(labels), device=device) < LABEL_DROP_PROB
        conditions = labels.masked_fill(drop_label, NULL_LABEL)
        velocity = model(xt, t, conditions)
        loss = F.mse_loss(velocity, x1 - x0)
        
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total_loss += loss.detach() * len(x1)
    
    history.append(total_loss.item() / len(train_data))
    print(f'Epoch {epoch + 1:02d}/{epochs}: FM MSE={history[-1]:.5f}')
    

# 辅助函数
# 噪音生成
def fixed_noise(count, seed):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(count, 1, 28, 28, generator=generator).to(device)

# 当前时间下的速度计算
def cfg_velocity(model, x, t, labels, scale):
    if scale == 1:
        return model(x, t, labels)
    v_uncond = model(x, t, torch.full_like(labels, NULL_LABEL))
    if scale == 0:
        return v_uncond
    v_cond = model(x, t, labels)
    return v_uncond + scale * (v_cond - v_uncond)    

# 用预测速度去推进图像
@torch.no_grad()
def solve_ode(model, x, labels, steps, t_start=0.0, t_end=1.0, midpoint=False, scale=1.0):
    model.eval()
    dt = (t_end - t_start) / steps
    for i in range(steps):
        t = x.new_full((len(x), ), t_start + i * dt)
        velocity = cfg_velocity(model, x, t, labels, scale)
        if midpoint:
            x_mid = x + 0.5 * dt * velocity
            velocity = cfg_velocity(model, x_mid, t + 0.5 * dt, labels, scale)
        x = x + dt * velocity
    return x

# 图像保存
def save_grid(images, row_labels, col_labels, filename, latent_column=None):
    tile, gap, left, top = 112, 8, 90, 28
    nrows, ncols = len(row_labels), len(col_labels)
    canvas = Image.new('RGB', (left + ncols * (tile + gap), top + nrows * (tile + gap)), 'white')
    draw = ImageDraw.Draw(canvas)
    images = images.detach().cpu().reshape(nrows, ncols, 28, 28)
    if not torch.isfinite(images).all():
        raise ValueError('Non-finite values in ODE output.')
    for j, label in enumerate(col_labels):
        draw.text((left + j * (tile + gap) + tile // 2, 8), label, fill='black', anchor='mt')
    for i, row in enumerate(images):
        y = top + i * (tile + gap)
        draw.text((8, y + tile // 2), row_labels[i], fill='black', anchor='lm')
        for j, image in enumerate(row):
            if j == latent_column:
                gray = (image + 3) / 6
            else:
                gray = image
            pixels = gray.clamp(0, 1).mul(255).round().byte()
            picture = Image.fromarray(pixels.numpy()).resize((tile, tile), Image.Resampling.NEAREST)
            canvas.paste(picture, (left + j * (tile + gap), y))
    canvas.save(output_dir / filename)
    

# 任务一代码
labels = torch.arange(10, device=device).repeat_interleave(5)
noise = fixed_noise(50, 42)
samples = solve_ode(model, noise, labels, steps=50, scale=GUIDANCE_SCALE)
save_grid(samples, [f'Digit {c}' for c in range(10)],
          [f'Sample {i}' for i in range(1, 6)], '01_digits_0_to_9.png')


# 任务二代码
noise_5 = fixed_noise(1, 42)
label_5 = torch.tensor([5], device=device)
step_counts = [1, 5, 20, 50]
step_samples = torch.cat([solve_ode(model, noise_5, label_5, n, scale=GUIDANCE_SCALE) for n in step_counts])
save_grid(step_samples, ['Digit 5'], [f'{n} step' if n == 1 else f'{n} steps' for n in step_counts], '02_euler_steps_digit_5.png')


# 任务三代码
index_5 = (test_data.targets == 5).nonzero()[0, 0].item()
original_5 = test_data[index_5][0].unsqueeze(0).to(device)
latent = solve_ode(model, original_5, label_5, 100, t_start=1.0, t_end=0.0, midpoint=True, scale=GUIDANCE_SCALE)

target_labels = torch.tensor([3, 7], device=device)
transferred = solve_ode(model, latent.repeat(2, 1, 1, 1), target_labels, 100, midpoint=True, scale=GUIDANCE_SCALE)
generated_3, generated_7= transferred.split(1)
save_grid(torch.cat([original_5, latent, generated_3, generated_7]), [f'Test #{index_5}'], ['Original 5', 'Latent z', 'Class 3', 'Class 7'], '03_inversion_and_transfer.png', latent_column=1)
print(f'Latent mean: {latent.mean().item():.3f}; std: {latent.std().item():.3f}')