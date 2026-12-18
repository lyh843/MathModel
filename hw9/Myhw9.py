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
panels = [(x, "original"), (y, f"Noisy\n{psnr(x, y).item():.2} db")]
for lam in (5, 10, 15):
    out = tv_denoise_hqs(y, sigma=sigma, lam=lam, mu=10.0, rho=1.2, num_iter=50)
    score = psnr(x, out).item()
    print(f"λ = {lam:2d}: {score:.2f} dB")
    panels.append((out, f"λ = {lam}\n{score:.2f} dB"))
    
save_images(panels, "noisy_comparison.png")

# 任务二
out_clean = tv_denoise_hqs(x, sigma, 10, 10.0, 1.2, 50)
clean_psnr = psnr(x, out_clean).item()
print(f"原图像处理后的 PSNR = {clean_psnr:.2f} dB")

save_images([(x, "Original"),(out_clean, f"Processed (λ = 10)\n{clean_psnr:.2f} dB"),], "clean_comparison.png")