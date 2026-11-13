# 基于 Transformer 的手写数字去噪

**姓名：** 李云浩　　**学号：** 241880324

## 一、解题思路

### 1. 题目情境与实验方案

本实验使用 MNIST 的 60,000 张训练图像学习图像去噪。每张图像为 $28\times28$ 的单通道灰度图，经过 `transforms.ToTensor()` 后，像素取值归一化到 $[0,1]$。设干净图像为 $x$，输入图像由干净图像外加高斯噪声模型构造而成：

$$
y=x+\sigma\epsilon,\qquad
\epsilon_{ij}\overset{\mathrm{i.i.d.}}\sim\mathcal N(0,1),\qquad
\sigma=\frac{50}{255}\approx0.19608.
$$

模型接收含噪图像 $y$，以干净图像 $x$ 为监督目标，训练和评估使用相同的噪声标准差。

按照作业要求，我实现了不包含卷积层的 Transformer 去噪网络，重构损失采用 L1，并完成以下两项任务：

1. 按 MNIST 训练集原始顺序，选取数字 0 至 9 各自的第一个样本，添加规定的高斯噪声，展示原图、含噪图和去噪图，并逐张报告 PSNR 以及 L1 误差。
2. 对给定的 $32\times32$ 图像 `test.png` 添加相同标准差的高斯噪声，在保留原尺寸的情况下完成去噪，展示三种图像并报告指标。

### 2. 网络架构的确定

#### 2.1 Patch 划分与线性嵌入

我将输入图像划分为互不重叠的 $4\times4$ 图像块。每个图像块展平为 16 维向量，再通过 `Linear(16, 64)` 映射为一个 64 维 token。

记输入高、宽为 $H,W$，图像块边长为 $p=4$，则序列长度为：

$$
N= \frac{HW}{P^2}
$$

因此，$28\times28$ 输入对应 $7\times7=49$ 个 token，$32\times32$ 输入对应 $8\times8=64$ 个 token。线性嵌入作用于每个图像块的最后一个维度，不依赖 token 总数，因此两种尺寸可以共用同一套模型参数。

整体结构如下，其中 $B$ 为批量大小：

| 步骤 | 参数或操作 | $28\times28$ 输入的输出形状 | $32\times32$ 输入的输出形状 |
| --- | --- | --- | --- |
| 输入 | 含噪单通道图像 | $B\times1\times28\times28$ | $B\times1\times32\times32$ |
| Patch 划分 | $4\times4$，展平每块 | $B\times49\times16$ | $B\times64\times16$ |
| 线性嵌入 | $16\to64$ | $B\times49\times64$ | $B\times64\times64$ |
| 二维位置编码 | 与嵌入逐元素相加 | $B\times49\times64$ | $B\times64\times64$ |
| TransformerBlock | 4 层，4 个注意力头，Pre-LN | $B\times49\times64$ | $B\times64\times64$ |
| LayerNorm | 对最后一个维度归一化 | $B\times49\times64$ | $B\times64\times64$ |
| 线性输出头 | $64\to16$，直接预测每块的干净像素 | $B\times49\times16$ | $B\times64\times16$ |
| 图像块还原 | 恢复原空间排列，得到去噪图像 | $B\times1\times28\times28$ | $B\times1\times32\times32$ |

#### 2.2 多头自注意力

Self-Attention 使每个图像块可以结合整张图像的其他图像块估计其内容，而不只依赖本块的含噪像素。对于一个输入序列 $X$，先通过线性层生成 Query、Key 和 Value：

$$
[Q,K,V]=XW_{QKV}.
$$

64 维特征分成 4 个注意力头，每个头的维度为 $d_h=16$。第 $h$ 个头的输出为：
$$
A_h=\operatorname{softmax}\left(\frac{Q_hK_h^{\mathsf T}}{\sqrt{d_h}}\right),
\qquad O_h=A_hV_h.
$$

其中 softmax 沿被关注的 token 维度计算，使每个查询对应的权重之和为 1。除以 $\sqrt{d_h}=4$ 用于控制点积的数值尺度。最后拼接四个头的输出，通过 `Linear(64, 64)` 整合各头的信息。

代码中 `qkv` 的形状先从 $B\times N\times192$ 改为 $B\times N\times3\times4\times16$，再拆分得到三个 $B\times4\times N\times16$ 张量。注意力矩阵的形状为 $B\times4\times N\times N$，所以同一实现可以处理 49 或 64 个 token。

#### 2.3 二维正弦余弦位置编码

自注意力本身不直接区分图像块的行列位置，因此我为每个 token 加入二维位置编码。对于网格坐标 $(r,c)$，设置 $m=64/4=16$ 个频率：

$$
\omega_k=10000^{-k/m},\qquad k=0,\ldots,m-1,
$$

$$
P_{r,c}=
\left[
\sin(r\boldsymbol\omega),\;
\cos(r\boldsymbol\omega),\;
\sin(c\boldsymbol\omega),\;
\cos(c\boldsymbol\omega)
\right].
$$

四组向量各有 16 维，拼接后得到 64 维位置表示。代码使用 `meshgrid(..., indexing='ij')` 构造行列坐标，其展平顺序与 Patch 序列一致。

位置编码根据当前输入的网格大小即时生成，没有固定长度的可学习位置表。因此，从 $7\times7$ 网格改为 $8\times8$ 网格时不需要插值位置参数。

#### 2.4 SwiGLU 前馈网络

每个 TransformerBlock 在注意力模块之后使用 SwiGLU 引入非线性和门控。令输入特征维度为 $d=64$，我设置的基础隐藏维度为 $4d=256$，实际门控分支维度为：

$$
d_{\mathrm{ff}}=\left\lfloor\frac23\cdot256\right\rfloor=170.
$$

`w12` 将 64 维输入映射到 340 维，再均分成两个 170 维向量 $a,b$：
$$
[a,b]=ZW_{12}+b_{12},\qquad
\operatorname{SwiGLU}(Z)=
\left(\operatorname{SiLU}(a)\odot b\right)W_3+b_3,
$$

$$
\operatorname{SiLU}(a)=a\odot\operatorname{sigmoid}(a).
$$

其中 $\odot$ 表示逐元素乘法。一个分支经 SiLU 后调节另一个分支，再由 `w3` 将特征映射回 64 维。相较于隐藏维度为 $4d$ 的普通两层前馈网络，将每个分支缩为约 $8d/3$，可以在引入第三组线性映射的同时保持相近的参数规模。

#### 2.5 Pre-LN、残差连接与图像还原

每个 TransformerBlock 采用先归一化再变换的 Pre-LN 结构：

$$
Z'=Z+\operatorname{Attention}(\operatorname{LN}_1(Z)),
$$

$$
Z''=Z'+\operatorname{SwiGLU}(\operatorname{LN}_2(Z')).
$$

这里 LayerNorm 对每个 token 的特征维度归一化，残差连接则保留直接的信息和梯度传递路径。四个模块后再接一层 LayerNorm 和线性输出头。

线性输出头直接预测每个图像块的 16 个干净像素值，再通过 `unpatchify` 将这些向量还原为各个 $4\times4$ 图像块，并按原顺序拼接，得到整张去噪图像。记含噪输入为 $y$，图像块预测为 $T_\theta(y)$，整个模型为 $f_\theta$，则：

$$
\hat x=f_\theta(y)=\operatorname{unpatchify}\left(T_\theta(y)\right).
$$

### 3. 训练损失与评价指标

#### 3.1 L1 重构损失

训练直接约束去噪结果与干净原图之间的平均绝对误差：

$$
\mathcal L_{\mathrm{L1}}=
\frac{1}{BHW}\sum_{i=1}^{B}\sum_{u=1}^{H}\sum_{v=1}^{W}
\left|\hat x_{i,u,v}-x_{i,u,v}\right|.
$$

代码使用 `F.l1_loss(result, images)`，默认在全部样本和像素上求平均。评估函数 `cal_l1` 则保留批次维，为每张图片分别计算一个平均 L1。当前模型直接学习从含噪图像 $y$ 到干净图像 $x$ 的映射，训练目标为 $\|f_\theta(y)-x\|_1$ 的像素平均值。

#### 3.2 PSNR

对每张图像分别计算：

$$
\operatorname{MSE}_i=\frac1{HW}\sum_{u,v}(\hat x_{i,u,v}-x_{i,u,v})^2,
\qquad
\operatorname{PSNR}_i=10\log_{10}\frac{1^2}{\operatorname{MSE}_i}
=-10\log_{10}\operatorname{MSE}_i.
$$

这里以归一化图像的峰值 1 为参考，PSNR 单位为 dB，数值越大表示均方误差越小；平均 L1 越小表示平均绝对误差越小。训练优化的是 L1，而 PSNR 取决于 MSE，两者不必在每种输入上同时改善。

两个指标都以原始干净图像为参照，并使用未裁剪、未取整的张量计算。只有保存图片时才将像素裁剪到 $[0,1]$，转为 8 位整数并放大显示，因此图片显示和数值评价的处理过程是分开的。

### 4. 实际训练与评估设置

| 参数或设置 | 当前脚本取值 |
| --- | --- |
| 训练数据 | MNIST 训练集，60,000 张 $28\times28$ 灰度图 |
| 图像块边长、嵌入维度 | 4、64 |
| TransformerBlock 数量 | 4 |
| 注意力头数、每头维度 | 4、16 |
| SwiGLU 分支隐藏维度 | 170 |
| 模型总参数量 | 202,016 |
| 训练轮数、批量大小 | 20、256，保留最后不足一个批量的样本 |
| 优化器、学习率 | Adam，$10^{-3}$，训练中保持不变 |
| 重构损失 | 全部样本、全部像素平均的 L1 |
| 噪声模型 | 独立高斯噪声，均值 0，标准差 $50/255$ |
| 全局随机种子 | 程序开始调用 `torch.manual_seed(42)` |
| 数据打乱 | 独立 Generator，初始种子 42，`shuffle=True` |

## 二、运行代码

```python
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
```

## 三、运行结果与分析

### 1. 训练结果

模型训练 20 轮，各轮的平均 L1 如下：

| 轮次 | 训练 L1 | 轮次 | 训练 L1 |
| ---: | ---: | ---: | ---: |
| 1 | 0.07153 | 11 | 0.02457 |
| 2 | 0.03884 | 12 | 0.02352 |
| 3 | 0.03309 | 13 | 0.02321 |
| 4 | 0.02973 | 14 | 0.02341 |
| 5 | 0.02858 | 15 | 0.02269 |
| 6 | 0.02783 | 16 | 0.02249 |
| 7 | 0.02654 | 17 | 0.02222 |
| 8 | 0.02600 | 18 | 0.02180 |
| 9 | 0.02541 | 19 | 0.02078 |
| 10 | 0.02478 | 20 | 0.02026 |

训练 L1 从第 1 轮的 0.07153 降至第 20 轮的 0.02026，相对下降约 71.7%。前几轮下降较快，后期整体继续下降，第 14 轮有小幅波动，说明模型在当前训练预算下逐步学到了从含噪数字恢复干净数字的映射。

### 2. 数字 0 至 9 的首个样本去噪

依次对每个标签查找第一次出现的位置，得到训练集索引：

$$
[1,3,5,7,2,0,13,15,17,4].
$$

固定种子 42 为整个十张图片的批次生成噪声，得到以下结果：

![数字 0 至 9 的原图、含噪图与去噪结果](/digits_comparison.png)

图 1：从左到右依次为数字 0 至 9；三行从上到下分别为原图、含噪图和去噪图。

逐张计算的结果如下。L1 按脚本输出保留三位小数，PSNR 保留三位小数，增益为去噪后 PSNR 减去含噪输入 PSNR：

| 数字 | 训练集索引 | 含噪 PSNR / dB | 去噪 PSNR / dB | PSNR 增益 / dB | 含噪 L1 | 去噪 L1 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 1 | 14.149 | 25.120 | 10.971 | 0.156 | 0.021 |
| 1 | 3 | 14.219 | 29.659 | 15.440 | 0.156 | 0.012 |
| 2 | 5 | 14.418 | 24.054 | 9.636 | 0.152 | 0.023 |
| 3 | 7 | 14.092 | 24.019 | 9.927 | 0.158 | 0.024 |
| 4 | 2 | 14.125 | 25.073 | 10.948 | 0.158 | 0.020 |
| 5 | 0 | 14.167 | 23.971 | 9.804 | 0.156 | 0.022 |
| 6 | 13 | 13.620 | 24.215 | 10.595 | 0.167 | 0.024 |
| 7 | 15 | 14.309 | 26.513 | 12.204 | 0.155 | 0.018 |
| 8 | 17 | 14.085 | 23.817 | 9.732 | 0.160 | 0.024 |
| 9 | 4 | 14.258 | 26.038 | 11.780 | 0.156 | 0.019 |
| 平均 | - | 14.144 | 25.248 | 11.104 | 0.1574 | 0.0207 |

十个指定样本的 PSNR 均提高，平均增益约为 11.104 dB，平均 L1 也明显下降。数字 1 在本次评估中去噪后的 PSNR 最高，为 29.659 dB；数字 8 最低，为 23.817 dB。这些差异同时受到样本笔画和具体噪声的影响，不能由每类一张样本推断整个类别的难易程度。

从图 1 可以看到，含噪图中的背景颗粒较明显，去噪后背景更加平整，十个数字的主要笔画均可辨认。去噪后的图像感觉都与原始图像存在细微的差别，但很接近。

### 3. 给定的 test.png 去噪

使用 Pillow 读取给定图片，转换为单通道灰度图，再转为张量。图片包含连续灰度和较密集的纹理，与黑色背景、明亮笔画的 MNIST 图像不同。

![给定 test.png 的原图、含噪图与去噪结果](/test_comparison.png)

图 2：三行依次为原图、含噪图和去噪图。

对应的数值结果为：

| 图像 | 含噪 PSNR / dB | 去噪 PSNR / dB | PSNR 增益 / dB | 含噪 L1 | 去噪 L1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| test.png | 14.112 | 10.178 | -3.934 | 0.157 | 0.277 |

该图的 PSNR 下降了 3.934 dB，对应的 MSE 约变为输入 MSE 的 2.47 倍，L1 也从 0.157 增至 0.277。因此，虽然模型成功完成了 $32\times32$ 输入的前向计算，但实际上没有起到去噪效果，或者说画面虽然平滑了，但是离原图更远了。

### 4. 讨论

利用我搭建的 Transformer 网络，手写数字的去噪是比较好地完成了，肉眼和指标上有着明显的改善效果。但是同一个模型应用到一张新的蝴蝶图像上却表现一般，这样的结果在一定程度上是符合预期的。训练集只有 60,000 张手写数字的图像，由于训练数据的单一，难免会导致最终训出来的模型可能只学会了处理这种数据，而不具备泛化性。

并且结合手写数字的特点，图像中较大块都是黑色的背景，因此可能模型学到的是将大块黑色中的少量白色去除。而从测试图像中我们也能看到，模型确实会把比较乱的区域直接转换为平滑的黑色或者白色较大的纯色块。

## 四、实验总结

本实验从图像块序列出发，手动实现了多头自注意力、二维正弦余弦位置编码和 SwiGLU，并以四层 Pre-LN Transformer 直接预测干净图像的各个图像块。训练以 MNIST 干净图像为目标，使用平均 L1 损失，训练与评估均添加标准差为 $50/255$ 的高斯噪声，且不裁剪加噪输入。

20 轮训练后，最后一轮的平均训练 L1 为 0.02026。对数字 0 至 9 各自的首个训练样本，十张图像的 PSNR 均提高，逐图平均 PSNR 从 14.144 dB 升至 25.248 dB，平均增益约 11.104 dB；图像中主要数字轮廓得到保留，背景噪声明显减少。

对给定的 $32\times32$ 图像 `test.png`，模型虽然能在不缩放的情况下完成推理，但 PSNR 从 14.112 dB 降至 10.178 dB，L1 从 0.157 增至 0.277。当前结果说明模型在指定 MNIST 样本上具有较好的去噪表现，但不能直接推广为对任意灰度图像都有效；外部纹理图像的恢复仍有明显局限。
