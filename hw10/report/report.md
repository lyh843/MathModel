# 基于光流估计的图像对齐

**姓名**　李云浩　　 **学号**　241880324

## 一、解题思路

### 1. 题目情境与实验方案

本实验使用两张分辨率为 $640\times360$ 的街景图像，两张图像的主要区别在于照片的背景整体发生了移动，前景的行人也在迈步。本次作业中，我采用 DIS 光流估计方法来分别估计各个像素的位移。

1. 将两幅图像转为灰度图，调用 OpenCV 中的 DIS 算法估计从第一幅图到第二幅图的光流，并用颜色表示光流的方向和大小。
2. 根据光流，用 PyTorch 对第二幅 RGB 图像进行重采样。以第一幅图为参考，分别计算对齐前后的 PSNR，比较图像对齐效果。

### 2. DIS 光流估计的基本原理与算法流程

**（1）从亮度不变假设到图像块匹配**

记 `01.png` 和 `02.png` 对应的 RGB 图像为 $I_1,I_2$，灰度图像为 $G_1,G_2$。对于第一张图像中的一个像素 $\mathbf p=(x,y)^T$，设它在第二张图像中发生了位移 $\mathbf f(\mathbf p)=(u,v)^T$。如果该点在两帧中都可见，且亮度近似不变，则有

$$
G_1(\mathbf p)\approx G_2(\mathbf p+\mathbf f(\mathbf p)).
$$

当位移较小时，将右侧在 $\mathbf p$ 处作一阶泰勒展开，令 $G_x,G_y$ 为第二帧的水平、竖直灰度导数，$G_t=G_2(\mathbf p)-G_1(\mathbf p)$，得到光流约束方程

$$
G_xu+G_yv+G_t\approx 0.
$$

DIS（Dense Inverse Search，稠密逆搜索）假设小图像块 $P$ 内的像素具有近似相同的位移 $\mathbf d$。记 $r_{\mathbf p}(\mathbf d)=G_2(\mathbf p+\mathbf d)-G_1(\mathbf p)$，$\bar r$ 为块内残差的均值。本实验使用的 `MEDIUM` 预设开启了均值归一化，块匹配目标为

$$
\min_{\mathbf d}\sum_{\mathbf p\in P}
\left[r_{\mathbf p}(\mathbf d)-\bar r(\mathbf d)\right]^2,\qquad
\bar r(\mathbf d)=\frac{1}{|P|}\sum_{\mathbf p\in P}r_{\mathbf p}(\mathbf d).
$$

例如，若第二帧中整个图像块的灰度都增加了 5，则每个残差和残差均值都会增加 5，两者相减后这一变化被抵消。这样就能减小局部亮度整体变化对匹配的影响。

**（2）用图像金字塔确定初始位移**

一阶近似只在位移较小时比较准确。DIS 对两帧图像逐层降采样，先在低清晰度上搜索。例如，原图中水平 8 个像素的位移，宽高各缩小为原来的 $1/4$ 后就只有 2 个像素。设原图为第 0 层，每升一层宽高减半。由第 $l+1$ 层进入第 $l$ 层时，初始光流为

$$
\mathbf f_l^{(0)}=2\operatorname{Upsample}(\mathbf f_{l+1}).
$$

上采样将光流恢复到下一层的网格大小，乘 2 则把位移换算成该层的像素单位。每一层都依次进行块搜索、稠密化和细化。本实验中最细搜索层为第 1 层，即 $320\times180$，最后再将光流恢复到原图大小。

**（3）逆组合搜索求解单个图像块的位移**

每层使用 $8\times8$ 的模板块，水平和竖直步长均为 3。由于相邻块有重叠，算法还会尝试相邻块已经求出的位移，将匹配误差较小的候选值作为迭代起点。

设当前位移为 $\mathbf d_k$。固定第二张图像中当前采样的图像块，反过来给第一帧的模板施加一个小位移 $\Delta\mathbf d$，使 $G_1(\mathbf p+\Delta\mathbf d)$ 接近 $G_2(\mathbf p+\mathbf d_k)$。记模板梯度为 $\mathbf g_{\mathbf p}=\nabla G_1(\mathbf p)$，则

$$
G_1(\mathbf p+\Delta\mathbf d)\approx G_1(\mathbf p)+\mathbf g_{\mathbf p}^T\Delta\mathbf d.
$$

为说明更新方向，先忽略均值归一化。代入上式后，求解增量就变成一个只有两个未知数的最小二乘问题：

$$
\min_{\Delta\mathbf d}\sum_{\mathbf p\in P}
\left[r_{\mathbf p}(\mathbf d_k)-\mathbf g_{\mathbf p}^T\Delta\mathbf d\right]^2.
$$

对 $\Delta\mathbf d$ 求导并令导数为零，得到

$$
\underbrace{\left(\sum_{\mathbf p\in P}\mathbf g_{\mathbf p}\mathbf g_{\mathbf p}^T\right)}_{\mathbf H}
\Delta\mathbf d=\sum_{\mathbf p\in P}\mathbf g_{\mathbf p}r_{\mathbf p}(\mathbf d_k),
\qquad \mathbf d_{k+1}=\mathbf d_k-\Delta\mathbf d.
$$

增量作用在第一帧的模板上，换回第二张图像的采样位置时要取逆变换。对于平移，逆变换就是减去该增量。

**（4）由重叠图像块得到稠密光流**

设覆盖像素 $\mathbf p$ 的图像块集合为 $\mathcal P(\mathbf p)$，第 $i$ 个块的位移为 $\mathbf d_i$。将各块给出的位移分别代入该像素，按灰度误差的大小计算权重：

$$
w_i(\mathbf p)=\frac{1}{\max\{1,|G_2(\mathbf p+\mathbf d_i)-G_1(\mathbf p)|\}},\qquad
\mathbf f(\mathbf p)=\frac{\sum_{i\in\mathcal P(\mathbf p)}w_i(\mathbf p)\mathbf d_i}
{\sum_{i\in\mathcal P(\mathbf p)}w_i(\mathbf p)}.
$$

这里的灰度值取自 8 位图像。若行人轮廓附近的一个像素同时被背景块和行人块覆盖，两块给出的灰度误差分别为 12 和 2，则行人块的权重是背景块的 6 倍。这样，同一个块内不同像素最终也可以具有不同的位移。

**（5）变分细化**

块匹配得到的光流在纹理很少的区域容易出现波动。DIS 以融合后的光流为初值，通过变分方法进一步调整。将亮度一致性、梯度一致性和空间平滑性三项简写为

$$
E(\mathbf f)=\delta E_{\mathrm{gray}}(\mathbf f)+\gamma E_{\mathrm{grad}}(\mathbf f)+\alpha E_{\mathrm{smooth}}(\mathbf f).
$$

第一项比较对应点的灰度，第二项比较对应点附近的灰度梯度，第三项惩罚相邻位置的光流突变。前两项使窗框、立杆等边缘尽量重合，第三项使纹理较少的路面可以借助周围像素确定运动。

### 3. 根据光流对第二幅图像进行变形

`dis.calc(ref_gray, src_gray, None)` 返回的光流尺寸为 $360\times640\times2$。其中 $u(x,y)$ 表示水平位移，向右为正；$v(x,y)$ 表示竖直位移，向下为正。参考图中 $(x,y)$ 处的像素在第二幅图中的对应位置为 $(x',y')$，因此对齐结果为

$$
(x',y')=(x+u(x,y),\ y+v(x,y)),\qquad
\widehat I_2(x,y)=I_2(x',y').
$$

这里虽然是将第二幅图对齐到第一幅图，但采样时仍然要加上光流。

在 `warp_image` 中，我使用 `grid_sample` 完成上述反向采样。由于设置了 `align_corners=False`，需要按像素中心将采样坐标归一化为

$$
g_x=\frac{2(x'+0.5)}{W}-1,\qquad
g_y=\frac{2(y'+0.5)}{H}-1.
$$

这里的 $0.5$ 来自像素中心到像素左边界或上边界的距离。例如，第一列像素中心的归一化横坐标为 $-1+1/W$，最后一列为 $1-1/W$。

光流一般不是整数。令 $i=\lfloor x'\rfloor$、$j=\lfloor y'\rfloor$，$a=x'-i$、$b=y'-j$。`grid_sample` 对每个颜色通道先沿水平方向插值，再沿竖直方向插值，即

$$
\begin{aligned}
\widehat I_2(x,y)={}&(1-b)\left[(1-a)I_2(i,j)+aI_2(i+1,j)\right]
+b\left[(1-a)I_2(i,j+1)+aI_2(i+1,j+1)\right].
\end{aligned}
$$

四个权重之和为 1。若采样点越界，`padding_mode='border'` 将其限制在最近的图像边界上。

### 4. 光流方向与幅值的可视化

为了在同一张图中区分运动方向和位移大小，我将每个像素的光流向量 $(u,v)$ 转为极坐标。记幅值为 $m=\sqrt{u^2+v^2}$，方向角为 $\theta=\operatorname{atan2}(v,u)$。再将它们分别映射到 HSV 色彩空间的亮度和色相，饱和度固定为 1：

$$
H_{\mathrm{HSV}}=\left(\frac{\theta}{2\pi}\right)\bmod 1,\qquad
S=1,\qquad V=\min\left(\frac{m}{\max(m_{95},10^{-6})},1\right).
$$

分别用红色、黄绿色、青色和紫色表示右移、下移、左移和上移。

## 二、运行代码

```python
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
```

## 三、运行结果与分析

### 1. 光流可视化与图像对齐结果

![参考图像、待对齐图像、DIS 光流及对齐后的图像](/alignment.png)

图 1　左上为参考图像，右上为待对齐图像，左下为从第一幅图到第二幅图的光流，右下为对齐后的图像。

我用 HSV 色彩空间中的色相表示运动方向，用亮度表示位移大小。

图 1 中，建筑物和路面大部分呈红色，说明背景在两帧间主要向右移动。前景行人的上身呈青绿色，迈向画面左侧的鞋尖呈亮黄色，另一只脚附近的颜色则明显偏暗，可视化后的光流整体符合两个图像之间的关系，能够展现出行人和背景的运动方向不同、以及行人两脚的位移大小有所差别。对比右上和右下两幅图，图中央的路牌立杆向左移回了接近参考图的位置，行人迈出的鞋子也更接近左上图中的位置。

### 2. 对齐前后的 PSNR

将 RGB 像素值除以 255 后，峰值取 1。记待评价图像为 $J$，以 $I_1$ 为参考，对整幅图像的三个颜色通道计算均方误差和 PSNR。

$$
\operatorname{MSE}(I_1,J)=\frac{\|I_1-J\|_F^2}{3HW},\qquad
\operatorname{PSNR}(I_1,J)=-10\log_{10}\operatorname{MSE}(I_1,J).
$$

| 图像 | 相对于参考图像的 PSNR（dB） |
| --- | ---: |
| 对齐前的图像 $I_2$ | 18.41 |
| 对齐后的图像 $\widehat I_2$ | **33.07** |

对齐后 PSNR 提高了 **14.66 dB**。

## 四、实验总结

本实验用 DIS 估计了两幅街景图像之间的稠密光流，并用 PyTorch 的双线性采样将第二幅图像对齐到第一幅图像。光流图的可视化能够清晰反映出背景的位移、行人上身和双脚的运动差异。利用各个位置的位移分别进行采样后，整图 PSNR 从 18.41 dB 提高到 33.07 dB。
