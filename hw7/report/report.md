# 基于 Zero-DCE 的暗光图像增强

**姓名**　李云浩　　 **学号**　241880324

## 一、解题思路

### 1. 题目情境与实验方案

本实验我使用两张南苏西区的夜晚照片来测试，`photo1.jpg` 是十九食前的一个小池塘的夜景，`photo2.jpg` 是苏教旁的一个绿化带。两张照片均为 $1638\times922$ 的 RGB 图像，代码文件不进一步处理分辨率。我按照官方仓库实现搭建 DCE-Net，加载作者提供的预训练权重 `Epoch99.pth`，分别对两张照片进行增强。

### 2. 图像增强原理

Zero-DCE 的整体思想是通过 CNN 预测一组图像增强曲线的参数，然后利用这些参数对原始图像进行逐元素、多次迭代的增强，从而获得增强后的图像。

输入一张图像： $I \in \mathbb{R}^{B \times 3 \times H \times W}$，先通过四层卷积层来逐层提取出图像特征，得到特征 $(x_1, x_2, x_3, x_4)$。剩下三层卷积对跨层的特征融合后再做处理，第五层的卷积融合了$x_3, x_4$，第六层的特征融合了$x_2, x_5$，第七层的特征融合了$x_1, x_6$，因此最后一层的输出是包含之前所有提取出的特征信息的，最终输出 24 通道的参数预测结果。最后一层的激活函数改用 tanh，能够限制输出范围在$(-1, 1)$区间内，使后续图像增强过程更为稳定。输出的24通道的参数，可以划分为8组增强曲线参数$(r_1, r_2, r_3, r_4, r_5, r_6, r_7, r_8)$，每组3个通道用于表示"RGB".

获取增强曲线参数后，便是对原输入图像进行增强。迭代公式如下（乘法采用逐元素乘法）：
$$
LE(x) = x + r(x^2 - x)
$$

由于$x$输入网络时已归一化到$[0, 1]$，因此在$r=-1$时，$LE(x) =2x-x^2 \geq x$ 会使像素值增大即图像变亮；在$r = 1$时，$LE(x) = 2x-x^2 \leq x$会使像素值减小即图像变暗。通过利用卷积网络求得的增强曲线参数对输入图像进行上述公式的8次迭代，最终便得到增强后的图像。

### 3. 网络架构

DCE-Net 包含七层卷积。卷积核均为 $3\times3$，步长和填充均为 1，不使用池化，特征图从头到尾保持输入的高和宽。第 5、6、7 层沿通道维拼接较早层的特征，使输出参数图能够同时利用浅层和深层信息。记第 $i$ 层的特征为 $x_i$，层间连接如下：

| 层 | 输入 | 通道数变化 | 激活函数 |
| --- | --- | --- | --- |
| `e_conv1` | 原图 $I$ | $3\to32$ | ReLU |
| `e_conv2` | $x_1$ | $32\to32$ | ReLU |
| `e_conv3` | $x_2$ | $32\to32$ | ReLU |
| `e_conv4` | $x_3$ | $32\to32$ | ReLU |
| `e_conv5` | 拼接 $x_3$ 与 $x_4$ | $64\to32$ | ReLU |
| `e_conv6` | 拼接 $x_2$ 与 $x_5$ | $64\to32$ | ReLU |
| `e_conv7` | 拼接 $x_1$ 与 $x_6$ | $64\to24$ | `tanh` |

模型共有 79,416 个参数。最后一层输出的 24 个通道由 `torch.split(x_r, 3, dim=1)` 拆为八组，每组对应一次 RGB 曲线调整。`tanh` 将参数限制在 $[-1,1]$ 内。

### 4. 无参考损失函数

官方实现通过以下四项损失约束最终增强图与曲线参数：

| 损失 | 官方代码中的计算方式 | 作用 |
| --- | --- | --- |
| 空间一致性 $L_{\mathrm{spa}}$ | 分别对原图和增强图取 RGB 通道均值，再做 $4\times4$ 块平均。比较对应块在上下左右四个方向的亮度差，计算增强前后亮度差变化的平方。 | 保留邻近区域的相对亮度关系，避免破坏局部对比。 |
| 曝光控制 $L_{\mathrm{exp}}$ | 对增强图求 $16\times16$ 块的平均亮度，计算各块均值与目标值 0.6 的均方差。 | 约束局部曝光，减轻过暗或过亮。 |
| 颜色恒常性 $L_{\mathrm{col}}$ | 记增强图的全局 RGB 通道均值为 $m_R,m_G,m_B$，惩罚 $\sqrt{(m_R-m_G)^4+(m_R-m_B)^4+(m_G-m_B)^4}$。 | 基于灰度世界假设，抑制整体偏色，不要求每个像素的三个通道相等。 |
| 曲线参数平滑 $L_{\mathrm{TV}}$ | 对各参数图的水平、竖直相邻位置计算平方差，并分别按该方向的位置数归一化。 | 抑制曲线参数在相邻位置突然改变。 |

官方训练代码将这四项损失继续加权求和：

$$
L=L_{\mathrm{spa}}+10L_{\mathrm{exp}}+5L_{\mathrm{col}}+200L_{\mathrm{TV}}.
$$

## 二、运行代码

```python
from PIL import Image
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 网络架构
class enhance_net_nopool(nn.Module):
    def __init__(self):
        super(enhance_net_nopool, self).__init__()
        self.relu = nn.ReLU(inplace=True)
        
        number_f = 32
        self.e_conv1 = nn.Conv2d(3, number_f, 3, 1, 1, bias=True)
        self.e_conv2 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        self.e_conv3 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        self.e_conv4 = nn.Conv2d(number_f, number_f, 3, 1, 1, bias=True)
        self.e_conv5 = nn.Conv2d(number_f * 2, number_f, 3, 1, 1, bias=True)
        self.e_conv6 = nn.Conv2d(number_f * 2, number_f, 3, 1, 1, bias=True)
        self.e_conv7 = nn.Conv2d(number_f * 2, 24, 3, 1, 1, bias=True)
        
    def forward(self, x):
        x1 = self.relu(self.e_conv1(x))
        x2 = self.relu(self.e_conv2(x1))
        x3 = self.relu(self.e_conv3(x2))
        x4 = self.relu(self.e_conv4(x3))
        
        x5 = self.relu(self.e_conv5(torch.cat([x3, x4], 1)))
        x6 = self.relu(self.e_conv6(torch.cat([x2, x5], 1)))
        
        x_r = F.tanh(self.e_conv7(torch.cat([x1, x6], 1)))
        r1, r2, r3, r4, r5, r6, r7, r8 = torch.split(x_r, 3, dim=1)
        
        x = x + r1 * (torch.pow(x, 2) - x)
        x = x + r2 * (torch.pow(x, 2) - x)
        x = x + r3 * (torch.pow(x, 2) - x)
        enhance_image_1 = x + r4 * (torch.pow(x, 2) - x)
        x = enhance_image_1 + r5 * (torch.pow(enhance_image_1, 2) - enhance_image_1)
        x = x + r6 * (torch.pow(x, 2) - x)
        x = x + r7 * (torch.pow(x, 2) - x)
        enhance_image = x + r8 * (torch.pow(x, 2) - x)
        r = torch.cat([r1, r2, r3, r4, r5, r6, r7, r8], 1)
        return enhance_image_1, enhance_image, r

# 图片处理函数
def enhance(model, photo, photo_name):
    image = photo.convert("RGB")
    original = np.asarray(image, dtype=np.float32) / 255.0
    x = torch.from_numpy(original).permute(2, 0, 1).unsqueeze(0).to(device)
    
    with torch.inference_mode():
        _, enhanced, _ = model(x)
        
    result = enhanced[0].permute(1, 2, 0).cpu().numpy().clip(0, 1)
    Image.fromarray((result * 255).round().astype(np.uint8)).save(f"{photo_name}_enhanced.png")
    
model = enhance_net_nopool()
model.load_state_dict(torch.load("Epoch99.pth", map_location='cpu', weights_only=True))
model.to(device).eval()

photo1 = Image.open("photo1.jpg")
photo2 = Image.open("photo2.jpg")

enhance(model, photo1, "photo1")
enhance(model, photo2, "photo2")

# 求像素均值
def rgb_mean(photo_name):
    with Image.open(photo_name) as image:
        pixels = np.asarray(image.convert("RGB"))
        return pixels.mean() / 255.0
    
for name in ("photo1", "photo2"):
    before = rgb_mean(f"{name}.jpg")
    after = rgb_mean(f"{name}_enhanced.png")
    print(f"{name}: {before:.4f} -> {after:.4f}")
```

## 三、运行结果与分析

### 1. 十九食前的池塘

| 原图 | Zero-DCE 增强结果 |
| --- | --- |
| ![建筑与水面夜景原图](/photo1.jpg) | ![建筑与水面夜景增强图](/photo1_enhanced.png) |
| ![路灯与树木夜景原图](/photo2.jpg) | ![路灯与树木夜景增强图](/photo2_enhanced.png) |

### 2. 整体亮度变化

对原始 JPG 和保存后的 PNG 分别计算全图 RGB 像素均值，之后除以 255，使结果落在 $[0,1]$ 内。

| 输入文件 | 输出文件 | 分辨率（宽 × 高） | 增强前 RGB 均值 | 增强后 RGB 均值 |
| --- | --- | --- | ---: | ---: |
| `photo1.jpg` | `photo1_enhanced.png` | 1638 × 922 | 0.0514 | 0.2621 |
| `photo2.jpg` | `photo2_enhanced.png` | 1638 × 922 | 0.0921 | 0.3387 |

两张照片的均值均明显上升，与对照图中的整体提亮一致。

## 四、实验总结

本实验使用官方 DCE-Net 架构与预训练权重，在保持原始分辨率的情况下完成了两张校园暗光照片的增强。DCE-Net 从每张输入图预测八组 RGB 曲线参数，通过逐像素迭代调整亮度。两张照片中原先不易辨认的建筑、树木和地面细节都变得更清晰，但暗部噪声和灯光眩光有时也会随之增强。

**参考资料：** Guo 等，[Zero-Reference Deep Curve Estimation for Low-Light Image Enhancement](https://openaccess.thecvf.com/content_CVPR_2020/html/Guo_Zero-Reference_Deep_Curve_Estimation_for_Low-Light_Image_Enhancement_CVPR_2020_paper.html)，CVPR 2020；[Zero-DCE 官方代码与权重](https://github.com/Li-Chongyi/Zero-DCE/tree/e0f4adc54d0f23348c4a9b84acc08fe8778d5bfd/Zero-DCE_code)。
