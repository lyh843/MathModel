# 基于 Flow Matching 蒸馏的单步手写数字生成

**姓名**　李云浩　　 **学号**　241880324

## 一、解题思路

### 1. 题目情境与实验方案

本实验沿用作业 6 的条件 Flow Matching 模型，采用同样的方法训练教师模型。教师通过多步 ODE 求解建立噪声和图像之间的映射，后续通过对教师模型的双向采样，来获取数据训练学生模型，使它在生成和反演时各只需一次网络前向。

训练结束后，我使用学生模型完成两项实验，并用同一个教师模型作对照。

1. 从标准高斯噪声出发，对数字 0 至 9 分别一步生成 5 张随机图像。
2. 取 MNIST 测试集中的第一张数字 5，以类别 5 为条件反向一步得到潜变量。固定该潜变量，分别以类别 3 和 7 为条件正向一步生成图像。

### 2. 条件 Flow Matching 教师

记 $x_0\sim\mathcal N(0,I)$ 为初始噪声，$x_1$ 为标签为 $c$ 的真实图像。训练时对每个样本独立抽取 $t\sim U[0,1]$，构造线性插值和目标速度。

$$
x_t=(1-t)x_0+t x_1,\qquad u_t=x_1-x_0.
$$

教师预测速度 $v_\theta(x_t,t,\tilde c)$，损失为预测速度与 $u_t$ 的逐像素均方误差。训练时以 10% 的概率将类别标签替换为无条件标签 `10`，所以同一个网络可以估计有条件速度 $v_c$ 和无条件速度 $v_{\varnothing}$。生成蒸馏数据时，两个方向都用无分类器引导，引导强度 $s=4.0$。

$$
v_{\mathrm{CFG}}(x,t,c)=v_{\varnothing}(x,t)+s\bigl(v_c(x,t)-v_{\varnothing}(x,t)\bigr).
$$

`cfg_velocity` 分别计算有条件和无条件速度，再按上式组合。生成蒸馏目标时，正反向均使用 20 步显式中点法，每步先估计半步位置，再用中点速度推进整步。

$$
x_{\mathrm{mid}}=x_t+\frac{\Delta t}{2}v_{\mathrm{CFG}}(x_t,t,c),
\qquad
x_{t+\Delta t}=x_t+\Delta t\,v_{\mathrm{CFG}}\!\left(
x_{\mathrm{mid}},t+\frac{\Delta t}{2},c\right).
$$

正向由 $t=0$ 积分到 $t=1$，$\Delta t=0.05$。反向由 $t=1$ 积分到 $t=0$，$\Delta t=-0.05$。

### 3. 双向端点蒸馏

教师训练完成后固定参数，分批求解监督端点。正向采样 40,000 份高斯噪声，类别均匀分配，每类 4,000 个样本。反向从 MNIST 训练集不放回抽取 40,000 张真实图像，将像素缩放至 $[0,1]$，并使用各自的真实类别。

| 方向           | 学生输入                               | 教师提供的监督端点               |
| -------------- | -------------------------------------- | -------------------------------- |
| 正向 $0\to1$ | 高斯噪声 $z$、时间 $0$、类别 $c$ | 教师正向积分得到的图像 $x_T$   |
| 反向 $1\to0$ | 真实图像 $x$、时间 $1$、类别 $c$ | 教师反向积分得到的潜变量 $z_T$ |

训练时，每批包含 64 条正向样本和 64 条反向样本。然后分别计算两个方向的 MSE 损失，最终整合为总损失。

$$
\begin{aligned}
\mathcal L_{\mathrm{fwd}} &= \operatorname{MSE}\bigl(G_\phi(z,0,c),x_T\bigr),\\
\mathcal L_{\mathrm{rev}} &= \operatorname{MSE}\bigl(G_\phi(x,1,c),z_T\bigr),\\
\mathcal L_{\mathrm{student}} &= \tfrac12\bigl(\mathcal L_{\mathrm{fwd}}+\mathcal L_{\mathrm{rev}}\bigr).
\end{aligned}
$$

学生输出 $G_\phi(u,t,c)$ 就是从起点 $u$ 出发的预测终点。若把它写成一步 Euler 更新，令 $\Delta t=1-2t$，则端到端平均速度为 $\bar v_\phi=(G_\phi(u,t,c)-u)/\Delta t$，一步更新 $u+\Delta t\,\bar v_\phi$ 即为 $G_\phi(u,t,c)$。蒸馏时，教师每个方向使用 20 步中点法，共计算 40 次 CFG 速度。每次分别计算有条件和无条件速度，共调用教师网络 80 次。学生在每个方向调用网络一次，直接得到预测端点。

### 4. 网络架构与训练设置

教师与学生共用 `ConditionalUNet` 的结构定义。两次步长为 2 的卷积将分辨率由 $28\times28$ 降到 $14\times14$ 和 $7\times7$。解码器用最近邻插值恢复分辨率，并与同尺度的编码器特征沿通道拼接。128 维时间特征与类别嵌入相加，再由条件残差块中的线性层生成缩放量和偏移量，调节 GroupNorm 后的特征。学生将基础通道数从 32 减到 24，并以起点时间 $t=0$ 或 $t=1$ 区分两个方向。

| 设置               | 教师                       | 学生                        |
| ------------------ | -------------------------- | --------------------------- |
| 基础通道数、参数量 | 32，1,168,737              | 24，694,889                 |
| 训练轮数、批量大小 | 30，128                    | 40，128（正反向各 64）      |
| 优化器、学习率     | AdamW，$3\times10^{-4}$  | AdamW，$3\times10^{-4}$   |
| 权重衰减           | $10^{-4}$                | 默认值 |
| 监督目标           | 线性插值的速度 $x_1-x_0$ | 教师正向图像与反向潜变量    |

## 二、运行代码

```python
import math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from PIL import Image, ImageDraw
import matplotlib.pyplot as plt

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


# 条件 U-Net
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
        self.up_sample2 = nn.Conv2d(4 * base_channels, 2 * base_channels, 3, padding=1)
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


# 训练教师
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


# 固定噪声与教师 ODE 求解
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
        t = x.new_full((len(x),), t_start + i * dt)
        velocity = cfg_velocity(model, x, t, labels, scale)
        if midpoint:
            x_mid = x + 0.5 * dt * velocity
            velocity = cfg_velocity(model, x_mid, t + 0.5 * dt, labels, scale)
        x = x + dt * velocity
    return x


# 保存对照图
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


# 预计算两个方向的蒸馏数据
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


# 训练并保存单步学生
student_model = ConditionalUNet(base_channels=24).to(device)
student_optimizer = torch.optim.AdamW(student_model.parameters(), lr=3e-4)
student_epochs = 40

student_model.train()
for epoch in range(student_epochs):
    total = torch.zeros(2, device=device)
    for i in torch.randperm(len(z), device=device).split(64):
        j = torch.randint(len(images), (len(i),), device=device)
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


# 任务一：使用同一组噪声比较教师和学生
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


# 任务二：从同一张数字 5 出发比较反演和迁移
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
```

## 三、运行结果与分析

### 1. 训练结果

教师的 FM MSE 从第 1 轮的 0.16195 降至第 30 轮的 0.07805。损失在前几轮下降较快，随后在 0.08 附近缓慢降低。表中列出学生训练的部分轮次。

| 轮次 | 正向端点训练 MSE | 反向端点训练 MSE |
| ---: | ---------------: | ---------------: |
|    1 |          0.04432 |          0.19069 |
|    5 |          0.01603 |          0.06577 |
|   10 |          0.01202 |          0.05058 |
|   20 |          0.00883 |          0.04061 |
|   30 |          0.00733 |          0.03635 |
|   40 |          0.00648 |          0.03360 |

两项学生训练误差均随训练下降。

### 2. 单步生成数字 0 至 9

教师模型和学生模型共用采样出的50份标准高斯噪声和类别标签。教师采用 50 步显式 Euler 法、CFG 强度 4.0，学生从 $t=0$ 出发，通过一次批量前向生成整组样例。

![学生单步生成的数字 0 至 9，每类 5 张](/compare_student_samples.png)

图 1　学生的一步生成结果。每行对应一个数字类别，每列是同类的一次随机生成。

![教师使用同一组噪声生成的数字 0 至 9](/compare_teacher_samples.png)

图 2　教师的 50 步 Euler 生成结果。与图 1 同一位置的图像共用相同噪声和类别。

能看出来每个对应的格子学生模型的生成结果都与教师模型的生成结果轮廓大致相近，证明学生模型确实能够做到单步去生成出数字。但显然这种会导致学生模型的生成结果不如教师模型，会稍微有些不连续以及模糊虚化的现象，较为明显的是第三个数字5.

### 3. 数字 5 的单步反演与类别迁移

教师和学生都使用测试集中索引为 8 的真实数字 5。学生输入 $t=1$、$c=5$，一步得到潜变量 $\hat z$，再固定 $\hat z$，从 $t=0$ 以 $c=3$ 和 $c=7$ 批量生成两张图。

![学生的一步反演潜变量和生成的数字 3 与 7](/compare_student_transfer.png)

图 3　学生结果。从左到右为原始数字 5、一步反演潜变量、一步生成的 3 和 7。

![教师的多步反演潜变量和生成的数字 3 与 7](/compare_teacher_transfer.png)

图 4　教师对照。原图和目标类别与图 3 相同，反演和生成各用 20 步。

学生迁移出的 3 和 7 均可辨认。与教师对照相比，学生模型生成出的图像基本上大致保持了教师模型输出图像的轮廓，但会更加模糊，并且在数字3的图像中出现了似乎不该存在的笔画。

使用本次保存的学生权重，对图 3 的测试样本复算潜变量统计量和同类别重建误差。

| 单张测试图像的指标              |   数值 |
| ------------------------------- | -----: |
| 潜变量在 784 个位置上的均值     | -0.045 |
| 潜变量在 784 个位置上的标准差   |  0.647 |
| 用类别 5 一步重建原图的像素 MAE |  0.094 |

## 四、实验总结

本实验用条件 Flow Matching 教师的 20 步 ODE 解构造了正反向各 40,000 条蒸馏样本。学生训练 40 轮后，正向和反向端点 MSE 分别为 0.00648 和 0.03360。学生在每个方向只用一次网络前向，完成了数字 0 至 9 的条件生成和真实数字 5 向 3、7 的类别迁移。与相同输入下的多步教师结果相比，学生保留了主要数字形状，但会存在模糊和局部变形。
