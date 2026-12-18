import math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from PIL import Image, ImageDraw

NULL_LABEL = 10
LABEL_DROP_PROB = 0.1
GUIDANCE_SCALE = 4.0

torch.manual_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_data = datasets.MNIST(root="./data", train=True, download=True, transform=transforms.ToTensor())
test_data = datasets.MNIST(root="./data", train=False, download=True, transform=transforms.ToTensor())
train_dataloader = DataLoader(train_data, batch_size=128, shuffle=True, generator=torch.Generator().manual_seed(42))
output_dir = Path("output")
output_dir.mkdir(exist_ok=True)

# 扩散模型架构设计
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
    
# 教师模型训练
teacher_model = ConditionalUNet().to(device)
epochs = 30
optimizer = torch.optim.AdamW(teacher_model.parameters(), lr=3e-4, weight_decay=1e-4)
history = []

for epoch in range(epochs):
    teacher_model.train()
    total_loss = torch.zeros((), device=device)
    for images, labels in train_dataloader:
        x1, labels = images.to(device), labels.to(device)
        x0 = torch.randn_like(x1)
        t = torch.rand(len(x1), device=device)
        weight = t.reshape(-1, 1, 1, 1)
        xt = (1 - weight) * x0 + weight * x1
        drop_label = torch.rand(len(labels), device=device) < LABEL_DROP_PROB
        conditions = labels.masked_fill(drop_label, NULL_LABEL)
        velocity = teacher_model(xt, t, conditions)
        loss = F.mse_loss(velocity, x1 - x0)
        
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        total_loss += loss.detach() * len(x1)
    
    history.append(total_loss.item() / len(train_data))
    print(f'Epoch {epoch + 1:02d}/{epochs}: FM MSE={history[-1]:.5f}')

# 辅助函数
def fixed_noise(count, seed):
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(count, 1, 28, 28, generator=generator).to(device)

def cfg_velocity(model, x, t, labels, scale):
    if scale == 1:
        return model(x, t, labels)
    v_uncond = model(x, t, torch.full_like(labels, NULL_LABEL))
    if scale == 0:
        return v_uncond
    v_cond = model(x, t, labels)
    return v_uncond + scale * (v_cond - v_uncond)    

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
    
# 使用教师模型生成两组蒸馏数据
n_forward = 40000
n_reverse = 40000
ode_batch = 64

z = torch.randn(n_forward, 1, 28, 28, device=device, generator=torch.Generator(device=device).manual_seed(42))
forward_labels = torch.arange(n_forward, device=device) % 10
teacher_images = torch.empty_like(z)

for lo in range(0, n_forward, ode_batch):
    s = slice(lo, lo + ode_batch)
    teacher_images[s] = solve_ode(teacher_model, z[s], forward_labels[s], steps=20, t_start=0.0, t_end=1.0, midpoint=True, scale=GUIDANCE_SCALE)

idx = torch.randperm(len(train_data), generator=torch.Generator(device="cpu").manual_seed(42))[:n_reverse]
images = train_data.data[idx].unsqueeze(1).to(device, dtype=torch.float32) / 255
reverse_labels = train_data.targets[idx].to(device)
teacher_latents = torch.empty_like(images)

for lo in range(0, len(images), ode_batch):
    s = slice(lo, lo + ode_batch)
    teacher_latents[s] = solve_ode(teacher_model, images[s], reverse_labels[s], steps=20, t_start=1.0, t_end=0.0, midpoint=True, scale=GUIDANCE_SCALE)
    
# 基于蒸馏数据的学生模型训练
student_model = ConditionalUNet(base_channels=24).to(device)
student_optimizer = torch.optim.AdamW(student_model.parameters(), lr=3e-4)
student_epochs = 40

student_model.train()
for epoch in range(student_epochs):
    total = torch.zeros(2, device=device)
    for i in torch.randperm(len(z), device=device).split(64):
        j = torch.randint(len(images), (len(i), ), device=device)
        inputs = torch.cat([z[i], images[j]])
        labels = torch.cat([forward_labels[i], reverse_labels[j]])
        times = torch.cat([inputs.new_zeros(len(i)), inputs.new_ones(len(i))])
        
        pred_image, pred_latent = student_model(inputs, times, labels).chunk(2)
        loss_f = F.mse_loss(pred_image, teacher_images[i])
        loss_r = F.mse_loss(pred_latent, teacher_latents[j])
        loss = (loss_f + loss_r) / 2
        
        student_optimizer.zero_grad()
        loss.backward()
        student_optimizer.step()
        total += torch.stack([loss_f.detach(), loss_r.detach()]) * len(i)
    
    mse_f, mse_r = (total / len(z)).tolist()
    print(f"Epoch {epoch + 1:02d}/{student_epochs}: 正向 MSE={mse_f:.5f}, 反向 MSE={mse_r:.5f}")

torch.save(student_model.state_dict(), output_dir / "myhw8_student.pt")
student_model.eval()

# 任务一
labels = torch.arange(10, device=device).repeat_interleave(5)
noise = fixed_noise(50, 42)
teacher_samples = solve_ode(teacher_model, noise, labels, steps=50, scale=GUIDANCE_SCALE)

student_model.eval()
with torch.inference_mode():
    student_samples = student_model(noise, noise.new_zeros(len(noise)), labels)

rows = [f"Digit {c}" for c in range(10)]
cols = [f"Sample {i}" for i in range(1, 6)]
save_grid(teacher_samples, rows, cols, "compare_teacher_samples.png")
save_grid(student_samples, rows, cols, "compare_student_samples.png")

# 任务二
index_5 = (test_data.targets == 5).nonzero()[0, 0].item()
original_5 = test_data[index_5][0].unsqueeze(0).to(device)
label_5 = torch.tensor([5], device=device)
target_labels = torch.tensor([3, 7], device=device)

teacher_z = solve_ode(teacher_model, original_5, label_5, 20, t_start=1.0, t_end=0.0, midpoint=True, scale=GUIDANCE_SCALE)
teacher_transfer = solve_ode(teacher_model, teacher_z.expand(2, -1, -1, -1), target_labels, steps=20, midpoint=True, scale=GUIDANCE_SCALE)

with torch.inference_mode():
    student_z = student_model(original_5, original_5.new_ones(1), label_5)
    student_transfer = student_model(student_z.expand(2, -1, -1, -1), student_z.new_zeros(2), target_labels)
    reconstructed_5 = student_model(student_z, student_z.new_zeros(1), label_5)

rows = [f"Test #{index_5}"]
cols = ["Original 5", "Latent z", "Class 3", "Class 7"]
save_grid(torch.cat([original_5, teacher_z, teacher_transfer]), rows, cols, "compare_teacher_transfer.png", latent_column=1)
save_grid(torch.cat([original_5, student_z, student_transfer]), rows, cols, "compare_student_transfer.png", latent_column=1)