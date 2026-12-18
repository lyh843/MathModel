from pathlib import Path
import cv2
import matplotlib.pyplot as plt
from matplotlib.colors import hsv_to_rgb
import numpy as np
import torch
import torch.nn.functional as F

def load_image(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    assert bgr is not None
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    image = torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
    return gray, image

output_dir = Path("output")
output_dir.mkdir(exist_ok=True)

ref_gray, ref = load_image(Path("01.png"))
src_gray, src = load_image(Path("02.png"))

dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)  # 计算两张图片之间的运动
flow = torch.from_numpy(dis.calc(ref_gray, src_gray, None))     # 记录图片中每一个像素移动的方向和距离

def warp_image(image, flow):
    # 将坐标与 flow 中的偏移进行叠加计算
    _, height, width = image.shape
    y, x = torch.meshgrid(torch.arange(height), torch.arange(width), indexing='ij')
    sample_x = x + flow[..., 0]
    sample_y = y + flow[..., 1]
    # 坐标归一化
    valid = (sample_x >= 0) & (sample_x <= width - 1) & (sample_y >= 0) & (sample_y <= height - 1)
    grid_x = 2 * (sample_x + 0.5) / width - 1
    grid_y = 2 * (sample_y + 0.5) / height - 1
    # 图像变形
    grid = torch.stack((grid_x, grid_y), dim=-1)
    warped = F.grid_sample(image[None], grid[None], mode='bilinear', padding_mode='border', align_corners=False)
    return warped[0], valid

def psnr(reference, image):
    mse = (reference - image).square().mean()
    return (-10 * torch.log10(mse)).item()

aligned, valid = warp_image(src, flow)
before, after = psnr(ref, src), psnr(ref, aligned)
print(f'有效采样像素比例 {valid.float().mean().item():.2%}')
print(f'整图 PSNR      {before:.2f} → {after:.2f} dB（{after - before:+.2f} dB）')

u, v = flow.numpy().transpose(2, 0, 1)
magnitude = np.hypot(u, v)
limit = float(np.percentile(magnitude, 95))
hue = (np.arctan2(v, u) / (2 * np.pi)) % 1.0
brightness = np.clip(magnitude / max(limit, 1e-6), 0.0, 1.0)
flow_rgb = hsv_to_rgb(np.stack((hue, np.ones_like(hue), brightness), axis=-1))

fig, axes = plt.subplots(2, 2, figsize=(11, 6.9), dpi=120, layout='constrained')
panels = (
    (ref.permute(1, 2, 0).numpy(), '(a) Reference · 01.png'),
    (src.permute(1, 2, 0).numpy(), f'(b) Before alignment · 02.png · {before:.2f} dB'),
    (flow_rgb, f'(c) DIS optical flow · 01 → 02 · scale 0–{limit:.1f} px'),
    (aligned.permute(1, 2, 0).numpy(), f'(d) After alignment · {after:.2f} dB'),
)

for ax, (image, title) in zip(axes.flat, panels):
    ax.imshow(image, interpolation='nearest')
    ax.set_title(title, loc='left', fontsize=11)
    ax.set_axis_off()

fig.savefig(output_dir / "alignment.png", dpi=200)
plt.close(fig)