# 基于 VQVAE 与 Transformer 码字选择的手写数字离散表示与重建

**姓名：** 李云浩　　**学号：** 241880324

## 一、解题思路

### 1. 实验方案

本作业我构建并训练两个VQVAE模型：一个是采用欧氏距离最近邻量化的 `MyConvVQVAE`，一个是采用 Transformer 学习选择码字的 `MyConvTFVQVAE`。两者均使用卷积编码器、64 个 32 维码字和上采样卷积解码器，区别主要在于码字选择及其梯度传递方式。

训练集为MNIST的 60,000 张 $28\times28$ 的单通道灰度图，经过 `transforms.ToTensor()` 后，像素取值归一化到 $[0,1]$。编码器输出为 $B\times32\times7\times7$，每张图像的 49 个空间位置分别选择一个码字，形成 $7\times7$ 的离散索引矩阵。

我分别对两个模型完成以下实验：

1. 按训练集原始顺序选取数字 0 至 9 各自的第一个样本，展示输入与重建结果。
2. 对第一个数字 5 添加标准差分别为 $5/255$、$10/255$、$20/255$、$40/255$ 和 $80/255$ 的高斯噪声，比较重建结果。
3. 对同一张干净数字 5，比较第一选择、第二选择和随机码字选择下的重建。
4. 在完整训练集上统计码字使用比例，并使用前 256 张训练图片的编码特征绘制 PCA 分布图。

### 2. 网络架构的确定

#### 2.1 两个模型共用的编码器

编码器通过两次步长为 2 的卷积完成下采样，其他卷积用于提取和整合局部笔画特征：

| 层 | 参数或操作 | 输出形状 |
| --- | --- | --- |
| 输入 | 单通道灰度图 | $B\times1\times28\times28$ |
| 卷积 1 + ReLU | $1\to32$，卷积核 3，步长 2，填充 1 | $B\times32\times14\times14$ |
| 卷积 2 + ReLU | $32\to32$，卷积核 3，步长 1，填充 1 | $B\times32\times14\times14$ |
| 卷积 3 + ReLU | $32\to64$，卷积核 3，步长 2，填充 1 | $B\times64\times7\times7$ |
| 卷积 4 + ReLU | $64\to64$，卷积核 3，步长 1，填充 1 | $B\times64\times7\times7$ |
| 输出卷积 | $64\to32$，卷积核 1 | $B\times32\times7\times7$ |

两个模型采用相同的编码器结构

#### 2.2 码本与最近邻量化

码本通过 `nn.Embedding(64, 32)` 实现，包含 64 个 32 维码字。

对编码器在位置 $(h,w)$ 输出的特征向量，普通卷积 VQ-VAE 按欧氏距离选择最近的码字：

$$
z_q(x) = e_k, \quad \text{其中}\ k=\operatorname*{arg\,min}_{j}
\|z_e(x)-e_j\|_2
$$

实现中先将特征转换为 $B\cdot49$ 个 32 维向量，使用 `torch.cdist()` 计算它们到全部码字的距离。`topk(..., largest=False)` 选择距离最小的若干项，随机量化则在每个位置独立地从 0 至 63 均匀抽取一个编号。

#### 2.3 两个模型共用的解码器

解码器将选出的码字拼成 $B\times32\times7\times7$ 的特征图，再通过普通卷积和双线性上采样恢复图像：

| 层 | 参数或操作 | 输出形状 |
| --- | --- | --- |
| 量化特征输入 | 每个位置取一个真实码字 | $B\times32\times7\times7$ |
| 卷积 1 + ReLU | $32\to64$，卷积核 3，填充 1 | $B\times64\times7\times7$ |
| 卷积 2 + ReLU | $64\to64$，卷积核 3，填充 1 | $B\times64\times7\times7$ |
| 双线性上采样 | 大小 $14\times14$ | $B\times64\times14\times14$ |
| 卷积 3 + ReLU | $64\to32$，卷积核 3，填充 1 | $B\times32\times14\times14$ |
| 卷积 4 + ReLU | $32\to32$，卷积核 3，填充 1 | $B\times32\times14\times14$ |
| 双线性上采样 | 大小 $28\times28$ | $B\times32\times28\times28$ |
| 输出卷积 | $32\to1$，卷积核 3，填充 1 | $B\times1\times28\times28$ |

两次上采样均设置 `align_corners=True`，输出端没有 Sigmoid，损失计算使用原始输出。

#### 2.4 Transformer 码字选择器

`MyConvTFVQVAE` 继承父类的编码器、码本和解码器，新增一个 `nn.Sequential`，其中依次为单层 `TransformerEncoderLayer` 和 `Linear(32, 64)`：

| 步骤 | 操作 | 输出形状 |
| --- | --- | --- |
| 特征序列化 | `flatten(2).transpose(1, 2)` | $B\times49\times32$ |
| 自注意力与前馈网络 | 单头，`d_model=32`，`dim_feedforward=128` | $B\times49\times32$ |
| 码字分类头 | `Linear(32, 64)` | $B\times49\times64$ |
| 编号选择与码本查表 | 每个位置取最高分码字 | $B\times32\times7\times7$ |

自注意力使每个位置可以参考全部 49 个位置的特征；考虑到卷积特征本身会包含邻域信息，因此没有引入位置编码，输出按照原空间顺序恢复为 $7\times7$。

### 3. 损失与梯度传递

#### 3.1 三个损失项

两个模型均返回重建图像、总损失、重构损失、码本损失、已乘权重的承诺损失及码字编号。重构使用按全部样本和像素平均的 L1：

$$
\mathcal L_{\mathrm{rec}}=
\frac{1}{B\cdot784}\sum_{i=1}^{B}\sum_{j=1}^{784}
|\hat x_{ij}-x_{ij}|.
$$

记 $\operatorname{sg}$ 为停止梯度操作，码本损失与承诺损失为：

$$
\mathcal L_{\mathrm{codebook}}
=\operatorname{MSE}(z_q,\operatorname{sg}[z_e]),
\qquad
\mathcal L_{\mathrm{commit}}
=\beta\operatorname{MSE}(z_e,\operatorname{sg}[z_q]).
$$

MSE 在 $B\times32\times7\times7$ 的全部元素上平均。总损失为：

$$
\mathcal L=\mathcal L_{\mathrm{rec}}
+\mathcal L_{\mathrm{codebook}}+\mathcal L_{\mathrm{commit}}.
$$

在本次作业中我都采用 $\beta=1.0$ 作为权重参数。

#### 3.2 普通 VQ-VAE 的直通估计

最近邻编号不可直接求导，解码器输入使用：

$$
z_{\mathrm{st}}=z_e+\operatorname{sg}[z_q-z_e].
$$

前向数值等于真实选中的码字 $z_q$；反向则将重构梯度直接传回编码器。

#### 3.3 TF 模型的确定性硬选择与软梯度路径

为了训练选择器，代码对分数计算 softmax，并用概率构造软量化特征：

$$
p_{i,k}=\operatorname{softmax}(s_i)_k,
\qquad
\widetilde z_{q,i}=\sum_{k=0}^{63}p_{i,k}\operatorname{sg}[e_k].
$$

随后将解码器输入写为：

$$
z_{\mathrm{st}}=z_e+\operatorname{sg}[z_q-z_e]
+\left(\widetilde z_q-\operatorname{sg}[\widetilde z_q]\right).
$$

括号内前向数值为零，因此解码器仍接收硬选择的真实码字。反向传播时，附加项使重构梯度经过 softmax 传回选择器，同时也可经过选择器传回编码器；原来的直通路径仍保留。软路径中的码本被 `detach()`，码本更新仍由硬码字的码本损失承担。

### 4. 训练与统计设置

| 参数或设置 | 当前脚本取值 |
| --- | --- |
| 训练图像数 | 60,000 |
| 每个模型训练轮数 | 100 |
| 批量大小 | 256，保留最后不足一个批量的样本 |
| 优化器与学习率 | Adam，$4\times10^{-5}$，保持不变 |
| 承诺损失权重 | $\beta=1.0$ |
| 码字数量、维度 | 64、32 |
| 码本初始化 | 均匀分布 $[-1/64,1/64]$ |
| TF 选择器 | 单层、单头、无位置编码，前馈维度 128 |
| 全局随机种子 | 程序开始调用一次 `torch.manual_seed(42)` |
| 数据打乱 | 一个独立 Generator，初始化种子为 42 |
| 加噪 | 独立种子 42，两个模型与各噪声强度共用相同噪声模式 |
| 码字使用率 | 训练结束后遍历整个训练集，累计 2,940,000 个量化位置 |
| PCA 分布 | 训练集前 256 张图片，共 12,544 个空间特征，另加 64 个码字 |
| 设备 | CUDA 可用时使用 CUDA，否则使用 CPU |

## 二、运行代码

```python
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
```

## 三、运行结果与对比

### 1. 训练结果

#### 1.1 普通卷积 VQ-VAE

| 轮次 | 总损失 | L1 重构损失 | 码本损失 | 承诺损失 | 使用码字数 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 0.0738 | 0.0543 | 0.0098 | 0.0098 | 55 / 64 |
| 20 | 0.0494 | 0.0439 | 0.0027 | 0.0027 | 61 / 64 |
| 30 | 0.0432 | 0.0396 | 0.0018 | 0.0018 | 62 / 64 |
| 40 | 0.0403 | 0.0375 | 0.0014 | 0.0014 | 63 / 64 |
| 45 | 0.0394 | 0.0368 | 0.0013 | 0.0013 | 64 / 64 |
| 50 | 0.0387 | 0.0362 | 0.0013 | 0.0013 | 64 / 64 |
| 60 | 0.0377 | 0.0353 | 0.0012 | 0.0012 | 64 / 64 |
| 70 | 0.0371 | 0.0346 | 0.0012 | 0.0012 | 64 / 64 |
| 80 | 0.0366 | 0.0341 | 0.0013 | 0.0013 | 64 / 64 |
| 90 | 0.0362 | 0.0336 | 0.0013 | 0.0013 | 64 / 64 |
| 100 | 0.0358 | 0.0332 | 0.0013 | 0.0013 | 64 / 64 |

训练损失整体呈下降并逐渐收敛趋势，码字使用数量逐步增加，第 45 轮首次达到 64 / 64，并保持至第 100 轮。

#### 1.2 Transformer 码字选择模型

| 轮次 | 总损失 | L1 重构损失 | 码本损失 | 承诺损失 | 使用码字数 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 0.1308 | 0.1307 | 0.0000 | 0.0000 | 15 / 64 |
| 20 | 0.1239 | 0.0690 | 0.0275 | 0.0275 | 13 / 64 |
| 30 | 0.0791 | 0.0571 | 0.0110 | 0.0110 | 7 / 64 |
| 40 | 0.0689 | 0.0521 | 0.0084 | 0.0084 | 9 / 64 |
| 50 | 0.0643 | 0.0494 | 0.0074 | 0.0074 | 9 / 64 |
| 60 | 0.0659 | 0.0480 | 0.0089 | 0.0089 | 8 / 64 |
| 70 | 0.0692 | 0.0475 | 0.0108 | 0.0108 | 8 / 64 |
| 80 | 0.0669 | 0.0462 | 0.0104 | 0.0104 | 11 / 64 |
| 90 | 0.0643 | 0.0451 | 0.0096 | 0.0096 | 17 / 64 |
| 100 | 0.0616 | 0.0440 | 0.0088 | 0.0088 | 29 / 64 |

训练损失整体呈下降并逐渐收敛趋势，但损失普遍比普通VQ-VAE偏高，且注意到使用的码字数量仅不到预设的一半。

#### 1.3 最终训练结果对比

| 第 100 轮指标 | 普通卷积 VQ-VAE | TFVQVAE |
| --- | ---: | ---: |
| 总损失 | 0.0358 | 0.0616 |
| L1 重构损失 | 0.0332 | 0.0440 |
| 码本损失 | 0.0013 | 0.0088 |
| 承诺损失 | 0.0013 | 0.0088 |
| 本轮使用码字数 | 64 / 64 | 29 / 64 |

在本次相同轮数和学习率的训练预算下，普通模型的重构损失更低，TF 模型的最终训练 L1 约高 32.5%。

### 2. 数字 0 至 9 的首个样本重建

**普通卷积 VQ-VAE：**

![普通卷积 VQ-VAE 的数字 0 至 9 输入与重建](/conv_digits.png)

图 1：上排为原图，下排为普通卷积 VQ-VAE 重建。

**Transformer 码字选择模型：**

![TFVQVAE 的数字 0 至 9 输入与重建](/tf_digits.png)

图 2：上排为同一批原图，下排为 TF 模型重建。

两个模型都保留了这十张图片的主要笔画和轮廓，视觉上仍可辨认相应数字。重建中可见笔画平滑及局部边缘、端点的变化。仔细看的话，普通 VQ-VAE 的数字 2 和 4 会更接近原图，而 TF 模型则是数字 6 表现较好；整体上来看二者效果相当。

二者在该任务下的重构损失如下：

| 模型 | 十张指定样本的平均重构 L1 |
| --- | ---: |
| 普通卷积 VQ-VAE | 0.034381 |
| TFVQVAE | 0.044422 |

TF 模型在这十张指定样本上的平均 L1 约高 29.2%。

### 3. 多种高斯噪声强度下的重建

选取训练集索引 0，即第一个数字 5，先用独立种子 42 生成一份标准正态噪声 $\epsilon$，再构造：

$$
x_\sigma=x+\sigma\epsilon,
\qquad
\sigma\in\left\{\frac5{255},\frac{10}{255},\frac{20}{255},
\frac{40}{255},\frac{80}{255}\right\}.
$$

各列使用相同的噪声模式，只改变强度；两个模型也得到相同的加噪输入。输入不裁剪，只有保存图像时裁剪显示，因此图中看不到超过 $[0,1]$ 的原始像素取值。

**普通卷积 VQ-VAE：**

![](/conv_noisy.png)

**Transformer 码字选择模型：**

![](/tf_noisy.png)

图 3、图 4：上排为加噪输入，下排为对应重建。从左到右的标准差依次为 $5/255$、$10/255$、$20/255$、$40/255$、$80/255$。

两个模型的输入扰动 L1 相同，重建 L1 都以干净原图为参照，结果如下：

| 标准差 | 归一化数值 | 加噪输入 L1 | 普通模型重建 L1 | TF 模型重建 L1 |
| --- | ---: | ---: | ---: | ---: |
| $5/255$ | 0.01961 | 0.0156 | 0.0387 | 0.0489 |
| $10/255$ | 0.03922 | 0.0313 | 0.0391 | 0.0487 |
| $20/255$ | 0.07843 | 0.0626 | 0.0380 | 0.0470 |
| $40/255$ | 0.15686 | 0.1251 | 0.0467 | 0.0511 |
| $80/255$ | 0.31373 | 0.2502 | 0.0650 | 0.0759 |

随着标准差增大，上排背景扰动逐渐明显，较高噪声下原始笔画也受到干扰。两个模型的重建背景相对平整，仍保留数字 5 的主要结构，但笔画局部形状、亮度和边缘有变化。

数据表明，在 $5/255$ 和 $10/255$ 两档弱噪声下，两个模型重建后的 L1 都高于加噪输入本身，说明背景更平滑并没有转化为像素误差改善。对 $20/255$、$40/255$、$80/255$ 三档较强噪声，两个模型的重建 L1 均低于输入 L1，在像素误差意义上获得了改善。

### 4. 第一选择、第二选择与随机量化

每个模型先对干净数字 5 编码一次，再改变码字选择方式，使用同一套已训练参数解码，不重新训练：

| 选择方式 | 普通卷积 VQ-VAE | TFVQVAE |
| --- | --- | --- |
| 第一选择 | 欧氏距离最近 | 选择器分数最高 |
| 第二选择 | 欧氏距离第二近 | 选择器分数第二高 |
| 随机选择 | 每个位置均匀抽取码字 | 每个位置均匀抽取码字 |

**普通卷积 VQ-VAE：**

![](/conv_quantization.png)

**Transformer 码字选择模型：**

![](/tf_quantization.png)

图 5、图 6：四列从左到右依次为原图、第一选择重建、第二选择重建、随机量化重建。

日志末尾两行依次对应普通模型和 TF 模型，每行三个数依次为第一选择、第二选择、随机量化的重构 L1：

| 选择方式 | 普通卷积 VQ-VAE 重构 L1 | TFVQVAE 重构 L1 |
| --- | ---: | ---: |
| 第一选择 | 0.0394 | 0.0487 |
| 第二选择 | 0.0415 | 0.0744 |
| 随机选择 | 0.2003 | 0.1385 |

本次两种模型的第二选择仍可见数字 5 的部分轮廓，但局部笔画和亮度有所改变，且重构误差均增大。普通模型由 0.0394 增至 0.0415，约增加 5.3%；TF 模型由 0.0487 增至 0.0744，约增加 52.8%，对第二选择替换更敏感。

对于随机选择的结果而言，普通VQ-VAE的随机选择看上去是随机到了部分的数字笔画，而比较有意思的是TF-VQ-VAE的码本随机选择出来碰巧是一个空白的画面。这正与TF-VQ-VAE的训练结果吻合，我将在第 5 点阐释该现象背后可能的原因。

### 5. 全训练集码字使用率与 PCA 分布

#### 5.1 统计方式

模型切换到 `eval()` 后，遍历完整训练集，对返回的 $7\times7$ 码字编号使用 `torch.bincount()` 累加。每个模型共统计：

$$
60{,}000\times7\times7=2{,}940{,}000
$$

次选择。码字 $k$ 的百分比为 $100\,n_k/\sum_j n_j$，与训练期间每轮的“曾经使用过多少种码字”统计分开。

PCA 只固定取前 256 张训练图片，得到 $256\times49=12,544$ 个 32 维特征向量，再与 64 个码字一起中心化，使用协方差散布矩阵的最大两个特征方向投影。

#### 5.2 结果图与实际标注

![](/conv_code_usage.png)

图 7：普通卷积 VQ-VAE。左侧为 64 个码字的使用比例，右侧为编码特征密度及码字的二维 PCA 投影。

![](/tf_code_usage.png)

图 8：Transformer 码字选择模型，统计与投影方法同图 7。

结合训练日志与图片标题、单元格标注，可以核对：

| 指标 | 普通卷积 VQ-VAE | TFVQVAE |
| --- | ---: | ---: |
| 日志第 100 轮训练期间使用的码字数 | 64 / 64 | 29 / 64 |
| 在完整训练集上使用的码字数 | 64 / 64 | 30 / 64 |
| 未使用的码字数 | 0 | 34 |
| 使用种类占码本的比例 | 100% | 46.875% |
| 图中最高频码字 | 编号 42 | 编号 41 |
| 最高频码字的使用比例，图中取一位小数 | 约 8.3% | 约 22.3% |

普通模型的全部码字均被使用，但比例并不均匀，其中编号 42 最突出。TF 模型选择更集中，编号 41、35、33 的图中比例分别约为 22.3%、17.1%、12.0%，三者合计约 51.4%；另有 34 个码字没有被选中。这说明本次 TF 选择器主要依赖码本的一部分，这一结果也可以解释之前许多现象。TF版本真正使用的码字较少的原因我认为是TF的选择会比最近邻要好，因此码本能学到更多的东西，导致只需要一半的码字便能较好地实现重建。也正因如此，其余码字基本上不会参与学习，这也就导致实际上TF-VQ-VAE中能用的码字其实比较少，也就导致了重建误差一直会略低于普通VQ-VAE，并且在随机码本重建的时候，更是恰巧用到了较多没参与学习的码字，从而导致几乎全黑的图像。

右图蓝色越深，表示对应六边形内的编码特征越多，色条使用对数刻度；橙色菱形表示完整训练集上用过的码字，灰色空心圆表示未使用码字。普通模型的码字在其投影中较广泛地分布，TF 模型图中也可以看到未使用码字与编码特征密集区域的位置关系。

## 四、实验总结

在本次实验中，我实现了最近邻卷积 VQ-VAE 和 Transformer 码字选择版本的 TF-VQ-VAE。两者共用相同的卷积网络结构和 $64\times32$ 码本规格，分别通过 L1、码本 MSE 和承诺 MSE 训练。

分别经过 100 轮的训练后，普通模型的最终训练重构 L1 为 0.0332，TF 模型为 0.0440；十张指定训练样本的平均重构 L1 分别约为 0.034381 和 0.044422。两个模型都能保留主要数字轮廓。

对固定数字 5 的加噪实验，两个模型在 $5/255$、$10/255$ 的弱噪声下没有降低相对干净原图的 L1，在 $20/255$、$40/255$、$80/255$ 下则均降低了输入误差；普通模型在五档噪声下的重建误差都较低。第二选择使普通模型和 TF 模型的误差分别由 0.0394、0.0487 增至 0.0415、0.0744.

全训练集固定模型统计中，普通模型使用了 64 个码字，TF 模型使用了 30 个，后者的使用也更集中。训练过程日志和热力图共同反映了当前确定性选择器在优化和码本利用上的差异。也可以通过TF-VQ-VAE使用的码字较少的角度来一定程度上解释其重构效果略劣于普通VQ-VAE的原因。
