# 基于半二次分裂算法的 L1 TV 正则化图像去噪

**姓名**　李云浩　　 **学号**　241880324

## 一、解题思路

### 1. 题目情境与实验方案

本实验使用 `test.png` 中一张 $256\times256$ 的蝴蝶灰度图像。先将像素值除以 255 得到原图张量 $x\in[0,1]^{256\times256}$，然后用种子 0 生成均值为 0、标准差为 $\sigma=25/255$ 的高斯白噪声，得到含噪图像 $y=x+\sigma\varepsilon$，其中 $\varepsilon$ 的各像素独立服从标准正态分布。加噪、迭代和计算 PSNR 时均保留浮点像素值，绘图时统一使用 $[0,1]$ 的灰度显示范围。

我完成了作业要求的两项实验任务：

1. 对同一张含噪图像分别取 $\lambda=5,10,15$，展示去噪结果，并以 $x$ 为参考计算 PSNR。
2. 将无噪原图 $x$ 直接输入求解器，固定 $\lambda=10$，沿用其余算法参数。对比处理前后的图像并计算 PSNR，观察 TV 对真实图像细节的影响。

两组实验的初始惩罚系数为 $\mu_0=10$，增长因子为 $\rho=1.2$，迭代 50 次。

### 2. L1 TV 图像去噪模型

记求解器收到的图像为 $b$，估计结果为 $u$，水平和竖直前向差分分别为 $D_h$ 和 $D_v$，记 $Du=(D_hu,D_vu)$。实验一取 $b=y$，实验二取 $b=x$。求解的目标函数为

$$
\min_u \frac{1}{2\sigma^2}\|u-b\|_F^2+\lambda\|Du\|_1,
\qquad
\|Du\|_1=\sum_{i,j}\left(|(D_hu)_{ij}|+|(D_vu)_{ij}|\right).
$$

二次保真项约束输出接近输入，对应加性高斯噪声模型。TV 项把两个方向的相邻像素差分别取绝对值再求和，得到各向异性 L1 TV。平坦区域会因噪声出现许多小梯度。惩罚这些梯度能抑制灰度起伏，同时保留部分强边缘。较大的 $\lambda$ 会加强平滑，也可能使真实纹理消失。

本实现用 `torch.roll` 计算前向差分，采用了周期边界：末列与首列相邻，末行与首行相邻。以 $D^*$ 表示 $D$ 的伴随，代码中的 `gradient_adjoint` 对两个方向分别做反向移位和差分，再将结果相加。

### 3. 半二次分裂及迭代步骤

HQS 算法引入辅助变量 $z=(z_h,z_v)$ 代替 TV 项中的 $Du$。对约束 $z=Du$ 使用二次惩罚，得到

$$
\min_{u,z}\frac{1}{2\sigma^2}\|u-b\|_F^2+\lambda\|z\|_1
+\frac{\mu}{2}\|Du-z\|_F^2.
$$

我令 $u^0=b$，然后按以下步骤迭代。

1. 固定 $u^k$，对两个方向的梯度分别逐元素做软阈值，得到 $z^{k+1}$。

   $$
   z^{k+1}=\operatorname{soft}(Du^k,\lambda/\mu_k),
   \qquad
   \operatorname{soft}(a,t)=\operatorname{sign}(a)\max(|a|-t,0).
   $$

2. 固定 $z^{k+1}$，对关于 $u$ 的二次目标求导并令其为零，得到线性方程。

   $$
   (\sigma^{-2}I+\mu_kD^*D)u^{k+1}
   =\sigma^{-2}b+\mu_kD^*z^{k+1}.
   $$

   周期差分使 $D^*D$ 可由二维离散傅里叶变换对角化。其特征值为
   $$
   L(f_h,f_v)=4\sin^2(\pi f_h)+4\sin^2(\pi f_v)
   $$
   ，其中 $f_h,f_v$ 为归一化频率。代码用 `rfft2` 将方程右端变换到频域，逐频率除以 $\sigma^{-2}+\mu_kL(f_h,f_v)$，再用 `irfft2` 得到更新后的图像。

3. 令 $\mu_{k+1}=\rho\mu_k$，逐步加强 $z$ 与 $Du$ 的一致性。完成 50 轮后返回最终的 $u$。

## 二、运行代码

将下面的代码和 `test.png` 放在同一目录运行。代码自动选择 CUDA 或 CPU，并将两组对比图保存为 PNG。

```python
from pathlib import Path
import numpy as np
import torch
from PIL import Image
import matplotlib.pyplot as plt

def psnr(x, y):
    return -10 * torch.log10((x - y).square().mean())

device = "cuda" if torch.cuda.is_available() else "cpu"
img = Image.open("test.png").convert("L")
x = torch.from_numpy(np.array(img)).float() / 255.0
x = x.to(device)

# Add Gaussian noise without clipping
torch.manual_seed(0)
sigma = 25 / 255
y = x + sigma * torch.randn_like(x)

# 辅助函数
def gradient(u):
    dh = torch.roll(u, -1, dims=1) - u
    dv = torch.roll(u, -1, dims=0) - u
    return dh, dv

def gradient_adjoint(zh, zv):
    return (torch.roll(zh, 1, dims=1) - zh + torch.roll(zv, 1, dims=0) - zv)

def soft_threshold(x, threshold):
    return x.sign() * (x.abs() - threshold).clamp_min(0)

# HQS 算法实现
@torch.no_grad
def tv_denoise_hqs(y, sigma, lam, mu, rho, num_iter):
    height, width = y.shape
    fh = torch.fft.rfftfreq(width, device=y.device, dtype=y.dtype)
    fv = torch.fft.fftfreq(height, device=y.device, dtype=y.dtype)
    laplacian = 4 * ((torch.pi * fh).sin().square()[None, :] + (torch.pi * fv).sin().square()[:, None])
    fidelity = sigma ** -2
    y_hat = fidelity * torch.fft.rfft2(y)
    u = y
    
    for _ in range(num_iter):
        dh, dv = gradient(u)
        zh = soft_threshold(dh, lam / mu)
        zv = soft_threshold(dv, lam / mu)
        rhs_hat = y_hat + mu * torch.fft.rfft2(gradient_adjoint(zh, zv))
        u_hat = rhs_hat / (fidelity + mu * laplacian)
        u = torch.fft.irfft2(u_hat, s=y.shape)
        mu *= rho
    
    return u

# 图像保存函数
def save_images(panels, filename):
    fig, axes = plt.subplots(1, len(panels), figsize=(2.8 * len(panels), 3.2), layout="constrained")
    for ax, (image, title) in zip(axes, panels):
        ax.imshow(image.cpu().numpy(), cmap="gray", vmin=0, vmax=1)
        ax.set_title(title)
        ax.axis("off")

    fig.savefig(filename, dpi=300)
    plt.close(fig)
    
# 任务一
panels = [(x, "original"), (y, f"Noisy\n{psnr(x, y).item():.2f} dB")]
for lam in (5, 10, 15):
    out = tv_denoise_hqs(y, sigma=sigma, lam=lam, mu=10.0, rho=1.2, num_iter=50)
    score = psnr(x, out).item()
    print(f"λ = {lam:2d}: {score:.2f} dB")
    panels.append((out, f"λ = {lam}\n{score:.2f} dB"))
    
save_images(panels, "noisy_comparison.png")

# 任务二
out_clean = tv_denoise_hqs(x, sigma, 10, 10.0, 1.2, 50)
clean_psnr = psnr(x, out_clean).item()
print(f"原图像处理后的 PSNR = {score:.2f} dB")

save_images([(x, "Original"),(out_clean, f"Processed (λ = 10)\n{clean_psnr:.2f} dB"),], "clean_comparison.png")
```

## 三、运行结果与分析

以归一化原图 $x$ 为参考，峰值取 1，图像 $u$ 的 PSNR 为

$$
\operatorname{PSNR}(x,u)
=-10\log_{10}\left(\frac{1}{HW}\|x-u\|_F^2\right).
$$

表中为 CUDA 下运行的结果。

### 1. 含噪图像的去噪结果

![同一含噪图像在三个正则化权重下的去噪结果](/noisy_comparison.png)

图 1　从左到右依次为原图、含噪图像、$\lambda=5$、$\lambda=10$ 和 $\lambda=15$ 的去噪结果。

| 图像 | PSNR（dB） |
| --- | ---: |
| 含噪图像 | 20.16 |
| $\lambda=5$ | **27.29** |
| $\lambda=10$ | 26.63 |
| $\lambda=15$ | 24.83 |

加噪后的图像出现了明显的噪点，随着 $\lambda$ 的数值增大，噪点呈现出减少趋势。但是$\lambda$增大的过程中也使得蝴蝶前的花朵变得模糊、平滑化，蝴蝶身体的清晰度也有所下降。根据 PSNR 指标的结果显示，$\lambda$ 取 $5$ 的时候，去噪后的图像与原图像最接近，说明适度的$\lambda$能够使噪点平滑，但是过大的话，可能会将图像的细节也平滑点，从而造成另一种方面的失真。

### 2. 直接处理未加噪的原图

![无噪原图与 L1 TV 处理结果](/clean_comparison.png)

图 2　左侧为无噪原图，右侧为以原图直接输入、$\lambda=10$ 时的处理结果。

处理后的图像与原图比较，PSNR 为 **27.17 dB**。对比图 2 可以看到，蝴蝶的主要翅脉和黑白分区依然清楚，细小白斑及翅缘的亮线有所变弱，左下方的植物显著变得模糊。背景中一些连续的灰度过渡变成了接近常值的区域，呈现出 TV 平滑常见的阶梯效应。

根据图像对比我们可以看出，即使输入是清晰图像，TV 项仍会惩罚其中的真实梯度，因此优化后的图像牺牲了一部分纹理来降低总变差。

## 四、实验总结

本实验用 PyTorch 实现了基于半二次分裂的 L1 TV 图像去噪，通过软阈值更新梯度辅助变量，并在周期边界下用 FFT 更新图像。对于本次加噪的蝴蝶图像，三个权重均提高了 PSNR，其中 $\lambda=5$ 在所测范围内表现最好，PSNR 从 20.16 dB 提高到 27.29 dB。将无噪原图直接输入后，较大的轮廓仍能保留，弱边缘与细纹理有所损失。两组结果体现了 TV 正则化在抑制像素波动和保留局部细节之间的权衡。
