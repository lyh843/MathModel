# 基于VAEGAN的手写数字生成

**姓名：** 李云浩　　**学号：** 241880324

## 一、解题思路

### 1. 题目情境

本实验在作业 2 的变分自编码器（VAE）基础上增加判别器，引入生成对抗损失，学习 MNIST 手写数字的生成分布。MNIST 训练集包含 60,000 张图像，每张图像为 $28\times28$ 的单通道灰度图。

按照作业要求，重构项使用 L1 损失，隐变量维度固定为 2，并完成以下两项任务：

1. 在二维隐空间 $[-3,3]\times[-3,3]$ 内，以步长 $0.3$ 取样，生成 $21\times21=441$ 张图像。
2. 固定训练集中第一张标签为 5 的图像作为输入，通过 10 组随机噪声进行重参数化，生成对应的 10 张图像。

### 2. 模型选择

在作业 2 的实验中，卷积 VAE 配置的最终结果在视觉上比全连接 VAE 表现更好。本次作业初始时采用卷积VAE，在加入对抗网络后观察到差距不大，故而外引入了全连接VAE，看看较差的VAE在加入对抗网络后表现优化是否会明显一点。

在代码中每种 VAE 先预训练 100 轮并输出两项作业结果，再继续进行 40 轮对抗训练并再次输出结果。具体网络架构见第二节，训练日志和图片见第三、四节。

### 3. 训练损失与交替更新

#### 3.1 L1 重构损失与 KL 散度

设 $E$ 为编码器，$G$ 为解码器，$z_q$ 为从输入图像后验分布采样的隐变量，$\hat x_q=G(z_q)$。每个批次的重构与分布正则化目标为：

$$
\mathcal L_{\mathrm{L1}}=
\frac1B\sum_{i=1}^{B}\sum_{j=1}^{784}
|\hat x_{q,ij}-x_{ij}|,
$$

$$
\mathcal L_{\mathrm{KL}}=
\frac1{2B}\sum_{i=1}^{B}\sum_{k=1}^{2}
\left(\exp(\ell_{ik})+\mu_{ik}^2-1-\ell_{ik}\right).
$$

#### 3.2 最小二乘对抗损失

除后验重构外，还从标准正态先验采样 $z_p\sim\mathcal N(0,I_2)$，生成 $\hat x_p=G(z_p)$。这样可以同时约束给定输入时的重构效果与不依赖输入的先验生成效果。

记 $\tilde x_q=\operatorname{clip}(\hat x_q,0,1)$、$\tilde x_p=\operatorname{clip}(\hat x_p,0,1)$，下式的期望在实现中使用批量平均近似。判别器将真实图像的目标设为 1，两种生成图像的目标设为 0：

$$
\mathcal L_D=
\frac12 \mathbb E[(D(x)-1)^2]
+\frac14 \mathbb E[D(\tilde x_q)^2]
+\frac14 \mathbb E[D(\tilde x_p)^2].
$$

生成器则试图使两种生成图像均被判别为真实图像：

$$
\mathcal L_{\mathrm{adv}}=
\frac14\mathbb E[(D(\tilde x_q)-1)^2]
+\frac14\mathbb E[(D(\tilde x_p)-1)^2],
$$

$$
\mathcal L_G=
\mathcal L_{\mathrm{L1}}+\mathcal L_{\mathrm{KL}}
+\mathcal L_{\mathrm{adv}}.
$$

这里将编码器与解码器作为整体更新：后验重构的对抗梯度可以传回编码器与解码器，先验生成的对抗梯度只作用于解码器。两种假样本等权参与训练，因此标准 LSGAN 假样本项的 $1/2$ 系数被分成两个 $1/4$。

#### 3.3 交替训练流程

首先仅使用 $\mathcal L_{\mathrm{L1}}+\mathcal L_{\mathrm{KL}}$ 预训练 VAE 100 轮，使二维隐空间具有基本的重构和生成能力，然后引入判别器继续训练。

每个批次先更新一次判别器，再更新一次 VAE。更新判别器时，对生成图像执行 `detach()`，避免梯度进入 VAE；更新 VAE 时，冻结判别器参数，但保留判别器对输入的梯度。判别器此时使用 `eval()`，使谱归一化的内部状态不在生成器更新阶段继续迭代。

### 4. 实际训练参数

| 参数 | conv / linear |
| --- | --- |
| 训练图像数、批量大小 | 60,000，256 |
| 隐变量维度 | 2 |
| 全局初始随机种子 | 42 |
| VAE 预训练 | 100 轮，Adam，学习率 $4\times10^{-4}$ |
| 对抗阶段训练轮数 | 40 |
| 对抗阶段 VAE 学习率 | $10^{-4}$ |
| 判别器学习率 | $10^{-4}$ |
| 对抗阶段 Adam 的 betas | $(0.5,0.999)$ |
| KL 权重、对抗权重 | 均为 1 |
| 数据打乱 | `shuffle=True`，每个训练阶段新建 DataLoader，使用独立的种子 42 Generator |
| 设备 | CUDA |

## 二、运行代码

```python
import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from pathlib import Path
from PIL import Image
from IPython.display import display

torch.manual_seed(42)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
train_data = datasets.MNIST(root='./data', train=True, download=True, transform=transforms.ToTensor())
train_dataloader = DataLoader(train_data, batch_size=256, shuffle=True, generator=torch.Generator().manual_seed(42))
output_dir = Path('vaegen_outputs')
output_dir.mkdir(exist_ok=True)

def make_train_dataloader(seed=42):
    return DataLoader(train_data, batch_size=256, shuffle=True, generator=torch.Generator().manual_seed(seed))

# 全连接VAE
class MyLinearVAE(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.encoder = nn.Sequential(
            nn.Linear(28 * 28, 256),
            nn.ReLU(),
            nn.Linear(256, 64),
            nn.ReLU()
        )
        
        self.fc_mean = nn.Linear(64, 2)
        self.fc_lvar = nn.Linear(64, 2)
        
        self.decoder = nn.Sequential(
            nn.Linear(2, 64),
            nn.ReLU(),
            nn.Linear(64, 256),
            nn.ReLU(),
            nn.Linear(256, 28 * 28)
        )
        
    def encode(self, input):
        input = input.flatten(start_dim=1)
        x = self.encoder(input)
        mean = self.fc_mean(x)
        lvar = self.fc_lvar(x)
        return mean, lvar
    
    def reparameterize(self, mean, lvar):
        eps = torch.randn_like(mean)
        std = torch.exp(0.5 * lvar)
        return mean + std * eps
    
    def decode(self, input):
        x = self.decoder(input)
        return x.reshape(-1, 1, 28, 28)
    
    def forward(self, input):
        mean, lvar = self.encode(input)
        z = self.reparameterize(mean, lvar)
        output = self.decode(z)
        return output, mean, lvar

# 卷积VAE
class MyConvVAE(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(start_dim=1),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU()
        )
        
        self.fc_mean = nn.Linear(128, 2)
        self.fc_lvar = nn.Linear(128, 2)
        
        self.decoder = nn.Sequential(
            nn.Linear(2, 128),
            nn.ReLU(),
            nn.Linear(128, 64 * 7 * 7),
            nn.ReLU(),
            nn.Unflatten(1, (64, 7, 7)),
            nn.Upsample(size=(14, 14), mode="bilinear", align_corners=False),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Upsample(size=(28, 28), mode="bilinear", align_corners=False),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 1, kernel_size=3, padding=1)
        )
        
    def encode(self, input):
        x = self.encoder(input)
        mean = self.fc_mean(x)
        lvar = self.fc_lvar(x)
        return mean, lvar
    
    def reparameterize(self, mean, lvar):
        eps = torch.randn_like(mean)
        std = torch.exp(0.5 * lvar)
        return mean + eps * std
    
    def decode(self, input):
        return self.decoder(input)
    
    def forward(self, input):
        mean, lvar = self.encode(input)
        z = self.reparameterize(mean, lvar)
        output = self.decode(z)
        return output, mean, lvar

# 判别器
class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            spectral_norm(nn.Conv2d(1, 32, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2),
            spectral_norm(nn.Conv2d(32, 64, 4, stride=2, padding=1)),
            nn.LeakyReLU(0.2),
            nn.Flatten(),
            spectral_norm(nn.Linear(64 * 7 * 7, 1))
        )
        
    def forward(self, images):
        return self.net(images).flatten()

linearModel = MyLinearVAE().to(device)
convModel = MyConvVAE().to(device)
linearDiscriminator = Discriminator().to(device)
convDiscriminator = Discriminator().to(device)

# VAE训练函数
def train_vae(model, dataloader, device, epochs=100, lr=4e-4):
    loss_fn = nn.L1Loss(reduction='none')
    optim = torch.optim.Adam(model.parameters(), lr=lr)
    history = []

    for epoch in range(epochs):
        model.train()
        totals = torch.zeros(3, device=device)
        sample_count = 0
        
        for images, _ in dataloader:
            images = images.to(device)
            targets = images.reshape(images.size(0), -1)
            result, mu, lvar = model(images)
            
            recon_loss = loss_fn(torch.flatten(result, start_dim=1), targets).sum(dim=1).mean()
            kl_loss = 0.5 * (torch.exp(lvar) + torch.square(mu) - 1 - lvar).sum(dim=1).mean()
            loss = recon_loss + kl_loss
            
            optim.zero_grad()
            loss.backward()
            optim.step()
            
            totals += torch.stack((loss, recon_loss, kl_loss)).detach() * len(images)
            sample_count += len(images)
            
        loss, l1, kl = (totals / sample_count).tolist()
        history.append(dict(epoch=epoch + 1, loss=loss, l1=l1, kl=kl))
        if (epoch + 1) % 10 == 0 or epoch + 1 == epochs:
            print(f"Epoch {epoch + 1}: loss = {loss:.4f}")
    return history

# 对抗器训练
def train_gan(model, discriminator, dataloader, device, epochs=40, lr_g=1e-4, lr_d=1e-4):
    optim_g = torch.optim.Adam(model.parameters(), lr=lr_g, betas=(0.5, 0.999))
    optim_d = torch.optim.Adam(discriminator.parameters(), lr=lr_d, betas=(0.5, 0.999))
    history = []

    for epoch in range(epochs):
        model.train()
        totals = torch.zeros(5, device=device)
        sample_count = 0
        for images, _ in dataloader:
            images = images.to(device)
            reconstructed, mu, lvar = model(images)
            prior_images = model.decode(torch.randn(len(images), 2, device=device))
            fake_q, fake_p = reconstructed.clamp(0, 1), prior_images.clamp(0, 1)
            
            discriminator.requires_grad_(True).train()
            optim_d.zero_grad()
            d_loss = (0.5 * (discriminator(images) - 1).square().mean()
                      + 0.25 * discriminator(fake_q.detach()).square().mean()
                      + 0.25 * discriminator(fake_p.detach()).square().mean())
            d_loss.backward()
            optim_d.step()
            
            discriminator.requires_grad_(False).eval()
            optim_g.zero_grad()
            l1 = (reconstructed - images).abs().flatten(1).sum(1).mean()
            kl = 0.5 * (torch.exp(lvar) + torch.square(mu) - 1 - lvar).sum(1).mean()
            adv = (0.25 * (discriminator(fake_q) - 1).square().mean()
                   + 0.25 * (discriminator(fake_p) - 1).square().mean())
            g_loss = l1 + kl + adv
            g_loss.backward()
            optim_g.step()
            totals += torch.stack((g_loss, l1, kl, adv, d_loss)).detach() * len(images)
            sample_count += len(images)
            
        g, l1, kl, adv, d = (totals / sample_count).tolist()
        history.append(dict(epoch=epoch + 1, g_loss=g, l1=l1, kl=kl, adv=adv, d_loss=d))
        print(f'Epoch {epoch + 1:02d}: G={g:.4f}, L1={l1:.4f}, KL={kl:.4f}, adv={adv:.4f}, D={d:.4f}')
    return history

# 结果展示函数
@torch.no_grad()
def show_results(model, prefix):
    was_training = model.training
    model.eval()
    axis = torch.linspace(-3, 3, 21, device=device)
    y, x = torch.meshgrid(axis.flip(0), axis, indexing='ij')
    z = torch.stack((x, y), dim=-1).reshape(-1, 2)
    images = model.decode(z).reshape(21, 21, 28, 28)
    canvas = images.permute(0, 2, 1, 3).reshape(21 * 28, 21 * 28)
    grid_image = Image.fromarray(canvas.clamp(0, 1).mul(255).byte().cpu().numpy())
    grid_image.save(output_dir / f"{prefix}_grid.png")

    first_five_index = (train_data.targets == 5).nonzero(as_tuple=True)[0][0].item()
    input_image, _ = train_data[first_five_index]
    mu, lvar = model.encode(input_image.unsqueeze(0).to(device))
    eps = torch.randn(10, 2, generator=torch.Generator().manual_seed(42)).to(device)
    z_samples = mu + torch.exp(0.5 * lvar) * eps
    outputs = model.decode(z_samples).reshape(2, 5, 28, 28)
    canvas = outputs.permute(0, 2, 1, 3).reshape(2 * 28, 5 * 28)
    
    original = Image.fromarray(input_image.squeeze(0).mul(255).byte().numpy())
    generated = Image.fromarray(canvas.clamp(0, 1).mul(255).byte().cpu().numpy())
    original.save(output_dir / 'input_five.png')
    generated.save(output_dir / f"{prefix}_five.png")
    print(prefix)
    display(grid_image)
    display(original.resize((112, 112), Image.Resampling.NEAREST))
    display(generated.resize((560, 224), Image.Resampling.NEAREST))
    model.train(was_training)

# 线性VAE训练
linear_vae_history = train_vae(linearModel, make_train_dataloader(), device)
show_results(linearModel, 'linear_before_gan')

# 线性对抗VAE
linear_gan_history = train_gan(linearModel, linearDiscriminator, make_train_dataloader(), device)
show_results(linearModel, 'linear_after_gan')

# 卷积VAE
conv_vae_history = train_vae(convModel, make_train_dataloader(), device)
show_results(convModel, 'conv_before_gan')

# 卷积对抗VAE
conv_gan_history = train_gan(convModel, convDiscriminator, make_train_dataloader(), device)
show_results(convModel, 'conv_after_gan')
```

## 三、运行结果

### 1. 训练损失

#### 1.1 VAE 预训练

预训练阶段两组都优化 L1 + KL，训练 100 轮，每 10 轮记录一次总损失：

| 预训练轮次 | conv：L1 + KL | linear：L1 + KL |
| --- | ---: | ---: |
| 10 | 75.4132 | 77.0604 |
| 20 | 72.3023 | 74.0476 |
| 30 | 70.6946 | 72.4324 |
| 40 | 69.5406 | 71.1870 |
| 50 | 68.6729 | 70.2493 |
| 60 | 67.9942 | 69.5622 |
| 70 | 67.4939 | 69.0651 |
| 80 | 67.0529 | 68.6321 |
| 90 | 66.6990 | 68.2763 |
| 100 | 66.3634 | 67.9819 |

两组预训练总损失均逐步降低，后期下降幅度减小。可以看出来卷积VAE的表现确实要比全连接VAE的表现要更佳，从损失角度。

#### 1.2 加入对抗训练

| 模型 | 对抗轮次 | G 总损失 | L1 | KL | adv | D 损失 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| conv | 1 | 66.0776 | 59.9915 | 5.8953 | 0.1908 | 0.1837 |
| conv | 5 | 66.1668 | 59.8873 | 5.9286 | 0.3509 | 0.0628 |
| conv | 10 | 66.1311 | 59.8113 | 5.9401 | 0.3796 | 0.0487 |
| conv | 20 | 66.0317 | 59.6681 | 5.9634 | 0.4002 | 0.0403 |
| conv | 30 | 65.9962 | 59.5934 | 5.9954 | 0.4074 | 0.0368 |
| conv | 40 | 65.8750 | 59.4604 | 6.0025 | 0.4122 | 0.0352 |
| linear | 1 | 67.9187 | 62.3453 | 5.3585 | 0.2148 | 0.1621 |
| linear | 5 | 68.0147 | 62.2343 | 5.3766 | 0.4038 | 0.0372 |
| linear | 10 | 67.9971 | 62.1667 | 5.3993 | 0.4311 | 0.0258 |
| linear | 20 | 67.9202 | 62.0674 | 5.4052 | 0.4475 | 0.0194 |
| linear | 30 | 67.8316 | 61.9634 | 5.4142 | 0.4540 | 0.0171 |
| linear | 40 | 67.7448 | 61.8651 | 5.4222 | 0.4575 | 0.0154 |

两组在对抗阶段的训练 L1 均缓慢下降，KL 略有增加；G 总损失在前期略升，后期缓慢下降。与此同时，adv 持续增加、D 损失持续降低，说明判别器对当前生成样本的区分能力逐步增强，生成器相对于不断变化的判别器并没有持续改善对抗目标。这可能是判别器比较好训练一点，故性能提升高，而判别器强了后生成器的表现自然就相对起来差了。

### 2. 二维隐空间范围中生成的图像

两个坐标轴分别取 $-3,-2.7,\ldots,2.7,3$ 共 21 个点，生成 $21\times21$ 张图像。每张图像为 $28\times28$，拼接后的网格大小为 $588\times588$。横轴 $z_1$ 从左到右由 $-3$ 增至 3，纵轴 $z_2$ 从上到下由 3 减至 $-3$。

#### 2.1 全连接模型：GAN 前后

![全连接 VAE 预训练后的完整生成网格](/linear_before_gan_grid.png)

图 1：linear 完成 100 轮 VAE 预训练后的网格。

![全连接 VAE 继续对抗训练后的完整生成网格](/linear_after_gan_grid.png)

图 2：同一个 linear 模型继续对抗训练 40 轮后的网格。

全连接模型形成了较连续的数字分区：除了2以外的数字都能比较好的找到。但部分笔画带有颗粒、空洞，中央区域有较暗或不完整的样本。加入 GAN 后，大部分数字的布局与轮廓基本保持不变，变化主要表现为局部笔画亮度、粗细和边缘细节，没有观察到明显的整体清晰度提升。

#### 2.2 卷积模型：GAN 前后

![卷积 VAE 预训练后的完整生成网格](/conv_before_gan_grid.png)

图 3：conv 完成 100 轮 VAE 预训练后的网格。

![卷积 VAE 继续对抗训练后的完整生成网格](/conv_after_gan_grid.png)

图 4：同一个 conv 模型继续对抗训练 40 轮后的网格。

当前卷积网格背景较干净，多数主要笔画比全连接网格更平滑，且1-9的数字都能在图像中找到较为清晰的例子，这与我在作业中的测试结果是一致的，卷积VAE表现要优于全连接VAE。加入 GAN 前后，整体布局和类别分区基本保持一致，没有明显修复这种不均衡现象。因此，本次卷积结果虽然有较低的训练重构误差，但不能据此认为它在类别覆盖与整体生成质量上全面更好。

### 3. 给定输入数字 5，采样 10 组随机噪声后的输出

两组均固定 MNIST 训练集中的第一张数字 5，按照数据集原始顺序选择，不根据生成效果更换输入。原图大小为 $28\times28$，下面放大展示。

![](/input_five.png)

图 5：两种架构、GAN 前后共同使用的输入数字 5。

对同一输入编码得到 $\mu(x)$ 和 $\ell(x)$ 后，分别采样 10 组二维标准正态噪声：

$$
z^{(t)}=\mu(x)+\exp\left(\frac{\ell(x)}2\right)\odot\epsilon^{(t)},
\qquad\epsilon^{(t)}\sim\mathcal N(0,I_2),\quad t=1,\ldots,10.
$$

输出结果如下：

![](/linear_before_gan_five.png)

图 6：linear 在 GAN 前的十次采样。

![](/linear_after_gan_five.png)

图 7：linear 在 GAN 后的十次采样，排列与噪声序列与图 6 一致。

![](/conv_before_gan_five.png)

图 8：conv 在 GAN 前的十次采样。

![](/conv_after_gan_five.png)

图 9：conv 在 GAN 后的十次采样，排列与噪声序列与图 8 一致。

在当前这批结果中，两种架构的输出在视觉上均保留了数字 5 的主要结构。全连接结果的弯曲笔画、转折处有轻微变化，部分边缘较模糊；卷积结果整体较平滑，但某些顶部或弯折处也不完整。加入 GAN 后，变化仍以局部亮度、笔画粗细和细节为主，没有出现明显的整体形态改善，变化得比较认真才能看出来一点。

## 四、实验对比

### 1. 相同训练预算下的架构比较

两组均使用 100 轮预训练和 40 轮对抗训练，对抗权重均为 1，判别器结构、批量大小、学习率及损失形式一致。以下比较双方对抗第 40 轮的训练统计：

| 指标 | conv | linear |
| --- | ---: | ---: |
| 训练 G 总损失 | 65.8750 | 67.7448 |
| 训练 L1 | 59.4604 | 61.8651 |
| 训练 KL | 6.0025 | 5.4222 |
| 训练 adv | 0.4122 | 0.4575 |
| 训练 D 损失 | 0.0352 | 0.0154 |
| 训练 L1 / 784 | 0.075842 | 0.078910 |

卷积配置最后一轮的训练 L1 比全连接配置低约 3.89%，但 KL 较高。但结合第三部分给出来的图像来说，可以说卷积VAE的重建表现直观上是比全连接VAE效果要好的。

### 2. 同一模型加入 GAN 前后的变化

本次已经在同一个模型的预训练结束和对抗训练结束两个时点保存图片，因此可以直接比较图 1 与图 2、图 3 与图 4，以及对应的数字 5 采样。四次输出使用相同网格和固定噪声，减少了展示时随机样本变化的干扰。

从图片看，两组加入 GAN 后的整体布局、数字类别和主要轮廓都基本保留，局部笔画有所变化，但没有观察到明显、大幅的视觉改善。训练记录中，conv 的 L1 从对抗第 1 轮的 59.9915 降到第 40 轮的 59.4604，linear 从 62.3453 降到 61.8651；这说明对抗阶段内重构目标有小幅进展，但是肉眼较难分辨这个进展。

### 3. 当前结果的局限与原因分析

当前卷积模型在 GAN 前的网格中就存在重复数字区域较大、部分过渡图像不明确的问题。对抗训练后这些现象仍然保留，说明 GAN 没有明显修复该次预训练学到的二维生成布局。二维隐变量的容量、重构与 KL 的权重和初始化都可能影响结果，但从现有代码运行无法判断这些因素。

此外，对抗网络的论文似乎主要用于人脸生成这种较为复杂的图像任务，而手写数字该数据集可能较为简单，普通的卷积VAE和全连接VAE就已经完成得较好，故即使再加上对抗网络也难以再有明显提升。

## 五、实验总结

本实验在二维隐空间 VAE 上增加带谱归一化的卷积判别器，以 L1 重构、KL 正则化和最小二乘对抗目标联合训练。先完成 100 轮 VAE 预训练，再交替更新判别器与 VAE，同时使用后验重构图像和先验生成图像参与对抗训练。

按照作业要求，两种架构都在 GAN 前后展示了完整的 $21\times21$ 隐空间网格，以及训练集中第一张数字 5 的十次后验采样。本次两组均使用 100 轮预训练、40 轮对抗训练、L1 + KL + adv 作为整体损失。

卷积VAE和全连接VAE两组分别比较 GAN 前后结果，主要变化是局部笔画与亮度，未观察到明显的整体视觉提升。两种模型对当前输入数字 5 均保留了主要结构。
