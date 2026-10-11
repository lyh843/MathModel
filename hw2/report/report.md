# 基于VAE的手写数字生成

**姓名：** 李云浩		**学号：** 241880324

## 一、解题思路

### 1. 题目情境

MNIST 是一个手写数字图像数据集，包含 60,000 张训练图像和 10,000 张测试图像，每张图像都是大小为 $28\times 28$ 的单通道灰度图，对应数字 0 至 9。本实验使用 MNIST 的 60,000 张训练集图像进行训练，第四节的补充对比额外使用测试集评价训练后的模型。使用 `transforms.ToTensor()` 将图像转换为张量，并把像素值缩放到 $[0,1]$。

本实验使用变分自编码器学习手写数字的隐空间表示，并完成两项生成任务：一是给出隐变量 $z$ 在二维空间 $[-3, 3] \times [-3, 3]$ 范围内，以步长 $0.3$ 采样生成 $21 \times 21$ 张图像；二是给出数字 $5$ 作为输入，采样 10 组随机噪声，通过重参数化得到 10 个隐变量 $z$，生成对应的 10 个输出。

### 2. 网络架构的确定

#### 2.1 编码器

编码器由两层步长为 2 的卷积、ReLU 激活和一层全连接特征整合组成。两层卷积都使用大小为 $3\times3$ 的卷积核和大小为 1 的填充，具体结构如下：

| 层 | 参数或操作 | 输出形状 |
| --- | --- | --- |
| 输入 | 单通道灰度图 | $B\times1\times28\times28$ |
| 卷积 1 + ReLU | 通道数 $1\to32$，步长 2，填充 1 | $B\times32\times14\times14$ |
| 卷积 2 + ReLU | 通道数 $32\to64$，步长 2，填充 1 | $B\times64\times7\times7$ |
| 展平 | start_dim = 1 | $B\times3136$ |
| 全连接 + ReLU | $3136\to128$ | $B\times128$ |

卷积的局部连接和参数共享适合处理数字的笔画与边缘。空间尺寸从 $28\times28$ 逐步下降到 $7\times7$，通道数则从 1 增加到 64，使网络能够在压缩空间信息的同时学习多种局部特征。步长卷积同时完成特征提取和下采样，ReLU 则引入非线性，避免多个线性层仅形成整体的仿射映射。

#### 2.2 全连接层

编码端先将 $64\times7\times7=3136$ 个特征整合为 128 维向量，再通过两个独立的线性输出头分别预测二维均值 $\mu$ 和二维对数方差 $\ell$。两个输出头不共享最后一层参数，也不在输出端施加 ReLU，以允许均值和对数方差取正值或负值。

隐变量使用重参数化生成：

$$
\epsilon\sim\mathcal N(0,I_2),\qquad
\sigma=\exp\left(\frac{\ell}{2}\right),\qquad
z=\mu+\sigma\odot\epsilon.
$$

将随机性集中在 $\epsilon$ 中后，梯度可以通过 $\mu$ 和 $\sigma$ 传回编码器。标准差直接使用 `torch.exp(0.5 * lvar)` 计算，避免先求方差再开平方造成额外的数值范围问题。

解码端采用 $2\to128\to3136$ 的全连接映射，并将结果重排为 $64\times7\times7$ 的特征图。这一步使各个空间位置都能依赖完整的二维隐变量，形成生成图像的初始全局布局。128 维隐藏层提高了映射的表达能力，但隐变量本身仍然只有二维。

#### 2.3 解码器

解码器先将隐变量转换成低分辨率特征图，再通过两次双线性上采样和普通卷积恢复图像：

| 层 | 参数或操作 | 输出形状 |
| --- | --- | --- |
| 隐变量输入 | 二维隐变量 | $B\times2$ |
| 全连接 + ReLU | $2\to128$ | $B\times128$ |
| 全连接 + ReLU | $128\to3136$ | $B\times3136$ |
| 重排 | 转换为特征图 | $B\times64\times7\times7$ |
| 双线性上采样 | 指定大小 $14\times14$ | $B\times64\times14\times14$ |
| 卷积 + ReLU | 通道数 $64\to32$，卷积核 $3\times3$，填充 1 | $B\times32\times14\times14$ |
| 双线性上采样 | 指定大小 $28\times28$ | $B\times32\times28\times28$ |
| 卷积 + ReLU | 通道数 $32\to16$，卷积核 $3\times3$，填充 1 | $B\times16\times28\times28$ |
| 输出卷积 | 通道数 $16\to1$，卷积核 $3\times3$，填充 1 | $B\times1\times28\times28$ |

这一设计试图把增加空间尺寸与学习图像细节分开：双线性插值提供平滑的放大结果，普通卷积再融合邻域信息并修整笔画。步长为 1 的卷积具有重叠邻域，有助于减少独立生成块之间的规则纹理，双线性插值也可能使细笔画变得平滑。

该模型结构设计借鉴了 Kingma 与 Welling 的 [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114) 中的高斯后验与重参数化方法，以及 Odena 等人的 [Deconvolution and Checkerboard Artifacts](https://distill.pub/2016/deconv-checkerboard/) 中将上采样与卷积分开的思路。

### 3. 训练参数确定

实际训练配置如下：

| 参数 | 取值 |
| --- | --- |
| 训练样本数 | 60,000 |
| 批量大小 | 256 |
| 训练轮数 | 100 |
| 优化器 | Adam |
| 学习率 | $4\times10^{-4}$ |
| KL 项权重 | 1 |
| 随机种子 | 42 |
| 数据顺序 | `shuffle=True`，每轮训练重新随机排序样本 |
| 运算设备 | CUDA 可用时使用 CUDA，否则使用 CPU |

#### 3.1 训练损失

总损失由 L1 重建误差与 KL 散度组成。设一个批次中的第 $i$ 张输入图像为 $x_i$，解码输出为 $\hat{x}_i$，则：

$$
\mathcal L_{\mathrm{rec}}=
\frac{1}{B}\sum_{i=1}^{B}\sum_{j=1}^{784}
\left|\hat{x}_{ij}-x_{ij}\right|,
$$

$$
\mathcal L_{\mathrm{KL}}=
\frac{1}{2B}\sum_{i=1}^{B}\sum_{k=1}^{2}
\left(\exp(\ell_{ik})+\mu_{ik}^{2}-1-\ell_{ik}\right),
\qquad
\mathcal L=\mathcal L_{\mathrm{rec}}+\mathcal L_{\mathrm{KL}}.
$$

#### 3.2 学习率与优化器

当前提交脚本使用 Adam，初始学习率设为 $0.0004$，训练过程中保持不变。Adam 根据梯度的一阶矩和二阶矩调整各参数的更新幅度，适合本实验中的卷积和全连接参数联合优化。

## 二、运行代码

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from PIL import Image
from pathlib import Path

output_dir = Path(__file__).resolve().parent / "outputs"
output_dir.mkdir(parents=True, exist_ok=True)

# 训练数据加载
train_data = datasets.MNIST(root="./data", train=True, download=True, transform=transforms.ToTensor())
train_dataloader = DataLoader(train_data, batch_size=256, shuffle=True)

# 模型架构
class MyVAE(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),                       # [B, 32, 14, 14]
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),                       # [B, 64, 7, 7]
            nn.Flatten(start_dim=1),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
        )
        self.fc_mean = nn.Linear(128, 2)
        self.fc_lvar = nn.Linear(128, 2)

        self.decoder = nn.Sequential(
            nn.Linear(2, 128),
            nn.ReLU(),
            nn.Linear(128, 64 * 7 * 7),
            nn.ReLU(),
            nn.Unflatten(1, (64, 7, 7)),

            nn.Upsample(size=(14, 14), mode="bilinear",
                        align_corners=False),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Upsample(size=(28, 28), mode="bilinear",
                        align_corners=False),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 1, kernel_size=3, padding=1)
        )

    def encode(self, input):
        hidden = self.encoder(input)
        return self.fc_mean(hidden), self.fc_lvar(hidden)

    def reparameterize(self, mean, lvar):
        return mean + torch.exp(0.5 * lvar) * torch.randn_like(mean)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, input):
        mean, lvar = self.encode(input)
        z = self.reparameterize(mean, lvar)
        return self.decode(z), mean, lvar

# 模型训练
torch.manual_seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else "cpu")
model = MyVAE().to(device)
loss_fn = nn.L1Loss(reduction='none')
optimizer = torch.optim.Adam(model.parameters(), lr=0.0004)

for epoch in range(100):
    model.train()
    epoch_loss = 0.0
    
    for images, _ in train_dataloader:
        images = images.to(device)
        targets = images.reshape(images.size(0), -1)
        result, mu, log_var = model(images)
        
        recon_loss = loss_fn(torch.flatten(result, start_dim=1), targets).sum(dim=1).mean()
        kl_loss = 0.5 * (torch.exp(log_var) + torch.square(mu) - 1 - log_var).sum(dim=1).mean()
        loss = recon_loss + kl_loss
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        epoch_loss += loss.item() * images.size(0)
        
    if (epoch + 1) % 10 == 0.0:
        print(f"Epoch {epoch + 1}: loss = {epoch_loss / len(train_data):.4f}")
        

# 生成 [-3, 3] * [-3, 3] 隐空间范围上的图像
model.eval()
axis = torch.linspace(-3, 3, 21, device=device)
y, x = torch.meshgrid(axis.flip(0), axis, indexing='ij')
z = torch.stack((x, y), dim=-1).reshape(-1, 2)

with torch.no_grad():
    images = model.decode(z).reshape(21, 21, 28, 28)
    canvas = images.permute(0, 2, 1, 3).reshape(21 * 28, 21 * 28)
    
grid_image = Image.fromarray(canvas.clamp(0, 1).mul(255).byte().cpu().numpy())
grid_image.save(output_dir / "latent_grid.png")

# 根据第一个数字 5, 加入 10 个随机噪声，来生成图像
first_five_index = (train_data.targets == 5).nonzero(as_tuple=True)[0][0].item()
input_image, _ = train_data[first_five_index]

torch.manual_seed(42)

model.eval()
with torch.no_grad():
    mu, log_var = model.encode(input_image.unsqueeze(0).to(device))
    z_samples = model.reparameterize(mu.expand(10, -1), log_var.expand(10, -1))
    outputs = model.decode(z_samples).reshape(2, 5, 28, 28)
    canvas = outputs.permute(0, 2, 1, 3).reshape(2 * 28, 5 * 28)
    
original = Image.fromarray(input_image.squeeze(0).mul(255).byte().numpy())
generated = Image.fromarray(canvas.clamp(0, 1).mul(255).byte().cpu().numpy())
original.save(output_dir / "input_five.png")
generated.save(output_dir / "five_samples.png")
```

## 三、运行结果

### 1. 训练损失

共训练了 100 个 epoch，设置每 10 个 epoch 输出一次损失，损失结果如下：

```bash
Epoch 10: loss = 72.4127
Epoch 20: loss = 69.7411
Epoch 30: loss = 68.2715
Epoch 40: loss = 67.3629
Epoch 50: loss = 66.5994
Epoch 60: loss = 65.9886
Epoch 70: loss = 65.5038
Epoch 80: loss = 65.1402
Epoch 90: loss = 64.7637
Epoch 100: loss = 64.5209
```

可以观察出整体呈现出逐渐收敛的趋势，随着epoch增大损失下降幅度削弱。

### 2. [-3, 3] \* [-3, 3] 隐空间范围中生成的图像

在两个隐变量坐标轴上分别等距选取 21 个点，步长为 0.3，总计生成 $21\times21=441$ 张图像。每张图像为 $28\times28$ 像素，拼接后得到 $588\times588$ 的图像网格。横轴 $z_1$ 从左到右由 $-3$ 增至 3，纵轴 $z_2$ 从上到下由 3 减至 $-3$。

![二维隐空间中的手写数字生成网格](/latent_grid.png)

图 1：二维隐空间生成结果

图中相邻位置的笔画形状总体呈连续变化，其中数字 $0 \sim 9$ 都能在图像中找出明显的表示。这些变化显示隐变量能够连续影响数字的轮廓和书写形态。

当前网格中多数图像的背景较干净，没有明显的大片规则颗粒，但一些过渡位置仍存在细笔画、轮廓不完整或数字类别不明确的情况，说明二维隐变量的表达容量有限。

### 3. 给定输入数字 5，采样 10 组随机噪声后的输出

选取训练集中第一张标签为 5 的图像作为输入。大小为 $28\times28$。

![输入的手写数字 5](/input_five.png)

图 2：输入数字 5

将输入图像编码为同一组 $\mu$ 和 $\ell$，再独立生成 10 个标准正态噪声向量 $\epsilon^{(t)}$：

$$
z^{(t)}=\mu(x)+\exp\left(\frac{\ell(x)}{2}\right)\odot\epsilon^{(t)},
\qquad \epsilon^{(t)}\sim\mathcal N(0,I_2),\quad t=1,\ldots,10.
$$

10 个隐变量分别通过同一个解码器生成图像，采样前重新将随机种子设为 42，固定本次采样的随机数起点。

![数字 5 的十次后验采样结果](/five_samples.png)

图 3：10 次后验采样输出。

从图中可见，10 张输出在视觉上都保留了类似数字 5 的主要结构，整体形态接近，在顶部横画、弯曲笔画及下部端点的位置和粗细上存在细微差异。输入图像带有较明显的倾斜和不规则笔画，输出则相对平滑、规整，说明模型是通过二维隐变量保留了数字的主要形态，而不是逐像素复制原图。

## 四、实验对比

在作业完成过程中，为了找到较为好的运行结果，其实进行了诸多不同的尝试。这个板块将我尝试的一些方法作为消融实验，来和我的主方法的结果进行比对。由于实验代码较为冗杂，故不额外给出完整代码，仅展示核心部分。本次对比直接使用当前提交代码中的 `MyVAE`，以学习率 $0.0004$、L1 + KL 损失作为主方法基线，重新运行六组实验。除各组指定的变量外，均使用 60,000 张 MNIST 训练图像、二维隐变量、批量大小 256、Adam 优化器、100 轮训练及随机种子 42，设置 `shuffle=True`，每轮训练重新随机排序样本。

对比实验额外使用 10,000 张测试图像评价训练后的模型，每张测试图像从其后验分布独立采样 5 次，使用固定评价种子 1042，并在各组之间采用相同的标准正态噪声序列。定义共同评价指标为：

$$
\mathrm{MAE}=\frac{1}{5N\cdot784}
\sum_{i=1}^{N}\sum_{t=1}^{5}\sum_{j=1}^{784}
|\hat{x}_{ij}^{(t)}-x_{ij}|,
\qquad
\mathrm{MSE}=\frac{1}{5N\cdot784}
\sum_{i=1}^{N}\sum_{t=1}^{5}\sum_{j=1}^{784}
(\hat{x}_{ij}^{(t)}-x_{ij})^2.
$$

其中 $N=10,000$。两项指标均使用未截断的输出计算，数值越小表示对应的重建误差越小。测试 KL 表示每张图像的后验相对标准正态先验的平均散度，用于观察分布匹配情况，不单独作为图像质量指标。训练损失则是最后一轮中每次参数更新前的批量损失平均值，与最终权重上的测试指标含义不同。

### 1. 非卷积网络

非卷积对照采用全连接 VAE：编码端为 $784\to256\to64$，再由两个独立输出头得到二维均值与对数方差；解码端为 $2\to64\to256\to784$，隐藏层均使用 ReLU作为激活函数。

```python
class MyVAE(nn.Module):
    def __init__(self):
        super().__init__()
            
        self.encoder = nn.Sequential(
            nn.Linear(28 * 28, 256),
            nn.ReLU(),
            nn.Linear(256, 64),
            nn.ReLU()
        )
        
        self.fc_mu = nn.Linear(64, 2)
        self.fc_var = nn.Linear(64, 2)
        
        self.decoder = nn.Sequential(
            nn.Linear(2, 64),
            nn.ReLU(),
            nn.Linear(64, 256),
            nn.ReLU(),
            nn.Linear(256, 28 * 28)
        )
        
    def encode(self, input: torch.Tensor):
        result = self.encoder(input)
        mu = self.fc_mu(result)
        log_var = self.fc_var(result)
        return mu, log_var
    
    def decode(self, z: torch.Tensor):
        result = self.decoder(z)
        return result
    
    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return eps * std + mu
    
    def forward(self, input: torch.Tensor):
        input = input.view(-1, 28 * 28)
        mu, log_var = self.encode(input)
        z = self.reparameterize(mu, log_var)
        return self.decode(z), mu, log_var
```

全连接网络与提交的卷积模型均使用学习率 $0.0004$、L1 + KL 和相同的打乱顺序，结果如下：

| 模型 | 参数量 | 训练总损失 | 训练 L1 | 测试 MAE | 测试 MSE |
| --- | --- | --- | --- | --- | --- |
| 全连接 VAE | 435,988 | 68.4171 | 63.1089 | 0.082466 | 0.048228 |
| 主方法卷积 VAE | 849,029 | 64.6189 | 58.6223 | 0.077148 | 0.047582 |

![全连接与提交模型的隐空间网格对比](/experiment_comparison_current/architecture_grids.png)

图 4：左为全连接网络，右为当前提交的卷积模型，两组均使用学习率 $0.0004$。

在这组对照配置下，卷积网络的训练 L1 从全连接网络的 63.1089 降至 58.6223，测试 MAE 从 0.082466 降至 0.077148，相对降低约 6.45%，测试 MSE 也略有下降。这说明当前卷积配置在此组对照中取得较低的重建误差。但两者的参数容量、特征整合层和解码方式同时不同，因此本项比较的是完整网络配置，不能把全部改善归因于卷积本身。不同模型的隐空间坐标含义也不一定相同，不能要求同一网格坐标生成相同的数字。

### 2. 学习率变化

本项固定提交文件中的卷积模型和 L1 + KL 损失，对比学习率 $0.0003$、主方法的 $0.0004$ 和 $0.0007$。三组采用相同的网络初始化、逐轮打乱顺序和训练后验采样噪声序列，训练过程中均不使用学习率调度器，比较相同 100 轮预算内的优化进展。

学习率较小时，单步参数更新较小，可能需要更多轮次才能达到相近的训练目标；学习率较大时，优化进展可能加快，也可能引起震荡。因此判断依据应包括逐轮损失、共同重建指标和生成网格，而不能仅依据学习率大小推断训练质量。

| 学习率 | 第 10 轮损失 | 第 30 轮损失 | 第 50 轮损失 | 第 100 轮损失 | 测试 MAE | 测试 MSE |
| --- | --- | --- | --- | --- | --- | --- |
| 0.0003 | 73.3044 | 68.9344 | 67.0254 | 64.6021 | 0.077308 | 0.048328 |
| 0.0004（主方法） | 72.2433 | 68.3627 | 66.5236 | 64.6189 | 0.077148 | 0.047582 |
| 0.0007 | 69.7842 | 66.4729 | 65.3567 | 63.9687 | 0.076266 | 0.047457 |

![不同学习率下的训练损失曲线](/experiment_comparison_current/loss_curves.png)

图 5：三组 L1 + KL 训练总损失随轮次变化的曲线，每个点使用对应轮次的全部训练样本平均值。

![不同学习率下的隐空间网格](/experiment_comparison_current/learning_rate_grids.png)

图 6：从左到右为学习率 $0.0003$、$0.0004$ 和 $0.0007$，均使用当前提交模型训练 100 轮。

三组训练损失均整体下降，后期下降速度减缓。学习率 $0.0007$ 在所列的第 10、30、50 和 100 轮都取得最低的训练总损失，测试 MAE 为 0.076266，比主方法 $0.0004$ 的 0.077148 低约 1.14%，测试 MSE 也略低。因此，在本次固定预算和单个训练种子下，$0.0007$ 的数值指标优于当前提交参数。但是从隐空间生成的图像上来看，主方法的图像更为工整、数字较为整体和完整。主方法 $0.0004$ 的最终训练总损失与 $0.0003$ 接近，但测试 MAE 和测试 MSE 均略低，且图像中几乎比较难找到数字 4 和 9。因此最终还是选择 学习率 0.0004 作为该作业的主方法。

### 3. 损失函数

本项固定提交文件中的卷积模型、学习率 $0.0004$、初始化、数据打乱顺序和训练采样噪声，比较主方法 L1 + KL、MSE + KL 与 L1 only。设 $R_1$ 为每图像素绝对误差之和的批量均值，$R_2$ 为每图像素平方误差之和的批量均值，$K$ 为平均 KL 散度，则三个目标分别为：

$$
\mathcal L_{\mathrm{L1+KL}}=R_1+K,\qquad
\mathcal L_{\mathrm{MSE+KL}}=R_2+K,\qquad
\mathcal L_{\mathrm{L1\ only}}=R_1.
$$

各目标的数值尺度和组成不同，故使用相同的测试 MAE、测试 MSE，并结合隐空间网格来综合判断。

| 训练目标 | 训练总损失 | 训练 L1 | 训练平方误差和 | 测试 MAE | 测试 MSE | 测试 KL |
| --- | --- | --- | --- | --- | --- | --- |
| L1 + KL（主方法） | 64.6189 | 58.6223 | 35.5066 | 0.077148 | 0.047582 | 6.0281 |
| MSE + KL | 34.7199 | 71.7499 | 29.3169 | 0.091958 | 0.038610 | 5.3009 |
| L1 only | 56.9620 | 56.9620 | 34.4837 | 0.075422 | 0.046499 | 30.0907 |

![当前提交模型在三种损失函数下的隐空间生成网格](/experiment_comparison_current/loss_grids.png)

图 7：从左到右依次为主方法 L1 + KL、MSE + KL 和 L1 only，均使用当前提交模型、学习率 $0.0004$ 和相同的网格范围。

从隐空间生成图像中可以较为明显地对比出来不同方法的差异，MSE + KL 生成出来的图像大部分数字较为模糊，且数字 3、4、5 并不太能够直观的分辨；而 L1 only 生成出来的图像则会含有较多已经看不太出是数字的图像（右下角部分）。不过考虑到 MSE 一般是用于该任务的损失函数，因此不排除可能是0.0004学习率适用于 L1 + KL 而不适用于 MSE，从而导致的 MSE + KL 组的结果较差。

## 五、实验总结

本实验通过卷积编码器、高斯后验重参数化及上采样加卷积解码器，在二维隐空间中完成手写数字生成。当前提交版本使用学习率 $0.0004$、随机打乱的训练批次和 L1 + KL 损失，设定训练 100 轮，并将隐空间网格、输入数字 5 和 10 次后验采样结果保存为 PNG 文件。

实际输出显示，隐空间中可以生成多种可辨认的数字形态，相邻位置总体呈连续变化；给定数字 5 后，10 次采样保留了相近的主要结构，并呈现细微的笔画变化。部分过渡区域仍存在笔画不完整和形态歧义，说明二维表示与当前重建目标仍有局限。

除完成作业本身外，根据我做作业中试错的过程，还额外写了一个消融实验的对比模块，用来比对不同实验设置下对结果的影响。

