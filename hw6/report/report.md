# 基于 Flow Matching 的手写数字生成

**姓名**　李云浩　　 **学号**　241880324

## 一、解题思路

### 1. 题目情境与实验方案

本实验使用 MNIST 训练集的 60,000 张 $28\times28$ 单通道图像训练条件生成模型。图像经 `transforms.ToTensor()` 转为 $[0,1]$ 的灰度张量。我采用条件 U-Net 学习从标准高斯噪声到真实数字图像的速度场，并在采样时采用无分类器引导（Classifier-Free Guidance，CFG）加强数字类别条件。

训练结束后，我使用同一套模型参数完成以下三项实验。

1. 对数字 0 至 9 各生成 5 张随机图像，每张图像均使用 50 步 Euler 采样。
2. 固定同一份初始高斯噪声，将类别固定为数字 5，比较 1、5、20、50 步 Euler 采样的结果。
3. 取测试集中的第一张数字 5，在类别 5 下反向积分得到潜变量。固定该潜变量，分别以数字 3 和 7 为条件正向积分，展示两种迁移结果。

### 2. Flow Matching 的训练目标

记标准高斯噪声为 $x_0\sim\mathcal N(0,I)$，类别为 $c$ 的真实图像为 $x_1$。对每张图独立抽取时间 $t\sim U[0,1]$，构造中间状态及目标速度。

$$
x_t=(1-t)x_0+t x_1,\qquad
u_t=\frac{\mathrm d x_t}{\mathrm d t}=x_1-x_0.
$$

随着 $t$ 增大，$x_t$ 从噪声端移向数据端。代码使用 `torch.rand` 为批次内每张图抽取一个时间，并将 $t$ 扩展到 $B\times1\times1\times1$，以便沿通道和空间维广播。网络预测的速度与输入图像形状相同。记实际传给网络的标签为 $\tilde c$，包含真实数字标签或无条件标签，则一个批次的损失为

$$
\mathcal L_{\mathrm{FM}}=
\frac{1}{B\cdot784}\sum_{i=1}^{B}
\left\|v_\theta(x_{t_i}^{(i)},t_i,\tilde c_i)
-\bigl(x_1^{(i)}-x_0^{(i)}\bigr)\right\|_2^2.
$$

`F.mse_loss` 对批次和全部像素取平均。
$$
v^*(x,t,\tilde c)=
\mathbb E[x_1-x_0\mid x_t=x,t,\tilde c].
$$

训练直接从随机时刻的插值构造监督。生成时，将模型学到的速度场代入常微分方程，由噪声出发逐步积分。

### 3. 网络架构的确定

采用的整体架构图像如下：

![条件U-Net架构与调制模块详解](/model.png)

#### 3.1 条件 U-Net

我用两次步长为 2 的卷积降低空间分辨率，同时增加特征通道。瓶颈层在 $7\times7$ 的特征图上整合较大范围的信息。解码器用最近邻插值恢复分辨率，再把同尺度的编码器特征沿通道拼接，使速度预测同时利用整体数字形状和局部笔画位置。各层输出形状如下，$B$ 为批量大小。

| 层 | 参数或操作 | 输出形状 |
| --- | --- | --- |
| 输入 | 插值得到的单通道状态 $x_t$ | $B\times1\times28\times28$ |
| `input → encoder1` | $3\times3$ 卷积和条件残差块，保存 $e_1$ | $B\times32\times28\times28$ |
| `down_sample1 → encoder2` | 步长 2 卷积和条件残差块，保存 $e_2$ | $B\times64\times14\times14$ |
| `down_sample2 → mid1 → mid2` | 步长 2 卷积和两个条件残差块 | $B\times128\times7\times7$ |
| `up_sample2 → decoder2` | 上采样至 $14\times14$，卷积降至 64 通道，与 $e_2$ 拼至 128 通道，再经残差块 | $B\times64\times14\times14$ |
| `up_sample1 → decoder1` | 上采样至 $28\times28$，卷积降至 32 通道，与 $e_1$ 拼至 64 通道，再经残差块 | $B\times32\times28\times28$ |
| `output` | GroupNorm、SiLU、$3\times3$ 卷积 | $B\times1\times28\times28$ |

#### 3.2 时间和类别嵌入

时间嵌入使用 64 个由高到低的频率 $\omega_k$。对每张图的时间计算正弦和余弦，再拼成 128 维向量，经两层线性层与中间的 SiLU 得到时间特征。

$$
\omega_k=10000^{-k/63},\qquad
\phi(t)=[\sin(1000t\boldsymbol\omega),\ \cos(1000t\boldsymbol\omega)],
\qquad k=0,\ldots,63.
$$

数字标签由 `Embedding(11, 128)` 映射为同维度向量。编号 0 至 9 对应数字，编号 10 表示无条件。时间特征与类别特征逐元素相加，所得条件向量传给六个条件残差块。

#### 3.3 条件残差块

每个块先对输入特征做 GroupNorm、SiLU 和卷积，再用条件向量产生各输出通道的缩放量 $a$ 和偏移量 $b$。设第一层卷积的输出为 $h$，条件调节写作

$$
h'=\operatorname{GroupNorm}(h)\odot(1+a)+b.
$$

$a$ 和 $b$ 在同一通道的所有空间位置上共享。调节后的特征再经 SiLU 和第二层卷积，与捷径分支逐元素相加。输入和输出通道数相同时，捷径直接传递输入。通道数不同时，捷径使用 $1\times1$ 卷积对齐。两个 GroupNorm 均使用 8 组，统计量在每个样本内部计算。

### 4. CFG 与 ODE 求解

#### 4.1 无分类器引导

训练时对每个样本独立地以 10% 的概率将真实标签替换为 `10`，保留原来的插值和目标速度。这样同一个网络既能估计给定数字类别的速度 $v_c$，也能用标签 `10` 估计无条件速度 $v_{\varnothing}$。推理时在同一位置和时刻计算两者，按下式组合。

$$
v_{\mathrm{CFG}}=v_{\varnothing}+s(v_c-v_{\varnothing}).
$$

$s=0$ 取无条件速度，$s=1$ 取普通条件速度，$s>1$ 放大由类别带来的速度差。本次三个任务统一使用 $s=4.0$。

#### 4.2 正向生成与反向积分

令 $\Delta t=(t_{\mathrm{end}}-t_{\mathrm{start}})/N$，其中 $N$ 为积分步数。实验一和二采用显式 Euler 更新。

$$
x_{t+\Delta t}=x_t+\Delta t\,v_{\mathrm{CFG}}(x_t,t,c).
$$

实验三采用中点法（RK2）。先估计半步状态，随后用半步处的速度推进整步。

$$
x_{\mathrm{mid}}=x_t+\frac{\Delta t}{2}v_{\mathrm{CFG}}(x_t,t,c),
\qquad
x_{t+\Delta t}=x_t+\Delta t\,v_{\mathrm{CFG}}
\left(x_{\mathrm{mid}},t+\frac{\Delta t}{2},c\right).
$$

反演时在类别 5 下设置 $t_{\mathrm{start}}=1$、$t_{\mathrm{end}}=0$，100 步对应 $\Delta t=-0.01$。反演得到的潜变量 $z$ 保持原始数值，复制两份并分别使用类别 3、7，以 $\Delta t=0.01$ 正向积分 100 步。保存结果时，普通图像按 $[0,1]$ 裁剪，潜变量图按 $[-3,3]$ 线性映射到灰度范围。积分本身使用原始张量。

### 5. 实际训练设置

| 参数或设置 | 当前脚本取值 |
| --- | --- |
| 数据 | MNIST 训练集 60,000 张图像，反演输入取自测试集 |
| 基础通道数、条件维数 | 32、128 |
| 条件残差块、模型总参数量 | 6 个、1,168,737 |
| 训练轮数、批量大小 | 30、128，保留最后不足一个批量的样本 |
| 优化器、学习率、权重衰减 | AdamW、固定 $3\times10^{-4}$、$10^{-4}$ |
| 训练目标 | 对速度目标 $x_1-x_0$ 计算像素平均 MSE |
| 标签丢弃概率、无条件标签 | 0.1、10 |
| CFG 强度、推理权重 | 4.0、最后一轮训练得到的参数 |
| 随机种子 | 全局、训练集打乱和任务一、二的噪声生成器均以 42 初始化 |
| 运行设备 | CUDA 可用时使用 CUDA，其余情况使用 CPU |

## 二、运行代码

完整实现见下方代码，共 193 行。

```python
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
```

## 三、运行结果与分析

### 1. 训练结果

每轮的 FM MSE 按各批样本数加权，再除以训练集总样本数。

| 轮次 | 训练 FM MSE | 轮次 | 训练 FM MSE | 轮次 | 训练 FM MSE |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 0.16195 | 11 | 0.08220 | 21 | 0.07956 |
| 2 | 0.09858 | 12 | 0.08159 | 22 | 0.07889 |
| 3 | 0.09189 | 13 | 0.08128 | 23 | 0.07922 |
| 4 | 0.08866 | 14 | 0.08076 | 24 | 0.07867 |
| 5 | 0.08712 | 15 | 0.08049 | 25 | 0.07845 |
| 6 | 0.08572 | 16 | 0.08008 | 26 | 0.07845 |
| 7 | 0.08429 | 17 | 0.07987 | 27 | 0.07851 |
| 8 | 0.08403 | 18 | 0.07980 | 28 | 0.07821 |
| 9 | 0.08323 | 19 | 0.07955 | 29 | 0.07821 |
| 10 | 0.08266 | 20 | 0.07941 | 30 | 0.07804 |

训练 FM MSE 从 0.16195 降至 0.07804，相对下降约 51.8%。前几轮下降较快，后期在 0.08 附近缓慢下降并有小幅波动。

### 2. 数字 0 至 9 的条件生成

基于种子 42 生成 50 份高斯噪声，将类别标签按 `0, 0, …, 9, 9` 的顺序排列，每个类别对应 5 份噪声。每个样本使用 50 步 Euler 积分和 CFG 强度 4.0。

![数字 0 至 9 各生成 5 张图像](/01_digits_0_to_9.png)

图 1　每行对应一个数字类别，每列为该类的一次随机生成。

从图 1 看，生成出来的数字都比较好辨认，具有明显特征。相同标签的不同生成图像的生成质量也存在着部分差异，以数字五为例，第四个“5”的生成效果最佳，符合平时的书写，而第二个“5”的笔画则太细了且比较歪。

### 3. 固定噪声下的 Euler 步数对比

固定类别 5、种子 42 生成的一份初始噪声和 CFG 强度 4.0，只改变积分步数。1、5、20、50 步分别对应步长 1、0.2、0.05、0.02。

![数字 5 在 1、5、20、50 步 Euler 下的生成结果](/02_euler_steps_digit_5.png)

图 2　从左到右依次为 1、5、20、50 步的结果，四列均从同一个初始状态开始积分。

一步采样只用 $t=0$ 的速度推进整个时间区间，图中出现了数字 5 的上下轮廓，但边缘明显模糊。五步采样后，背景更干净，上横与下部弯钩已可辨认。20 步和 50 步生成的笔画形状在图中很接近。对于这份固定噪声，主要的视觉改善发生在从 1 步增至 5 步时。

### 4. 数字 5 的反向 ODE 与类别迁移

测试集中第一张数字 5 的索引为 8。我用类别 5 反向积分得到 $z$，再从同一个 $z$ 出发，以类别 3 和 7 分别正向积分。正反向均采用 100 步中点法，CFG 强度为 4.0。

![原始数字 5、反演潜变量和生成的数字 3 与 7](/03_inversion_and_transfer.png)

图 3　从左到右依次为原始数字 5、反向积分得到的潜变量、条件 3 的结果和条件 7 的结果。

该潜变量在 784 个位置上的均值约为 $-0.020$，标准差约为 $0.784$。潜变量图以灰度显示，仍能看到原数字的一些粗略结构。重新给定类别之后，一个输出呈现数字 3 的上下弯曲笔画，另一个输出呈现数字 7 的顶部横画和斜画。由于两次生成共用同一个起点，这两种形状的变化体现了类别条件对速度场的作用，不同的类别条件输入，会采用不同的速度场，向不同的结果偏移。

## 四、实验总结

本实验实现了基于直线插值的条件 Flow Matching。条件 U-Net 接收当前状态、连续时间和数字标签，以目标速度 $x_1-x_0$ 做均方误差回归。训练中随机丢弃一部分标签，使同一个模型可以在推理时使用 CFG 组合有条件和无条件速度。30 轮训练后，平均 FM MSE 为 0.07804。

50 步 Euler 采样能够按类别生成数字 0 至 9，并在同一类别下产生不同写法。固定噪声的步数对照中，一步结果模糊，五步后轮廓已清楚，20 步与 50 步在视觉上接近。以真实数字 5 为起点的反演实验中，从同一个潜变量生成的 3 和 7 均可辨认，展示了利用条件速度场进行类别迁移的过程。