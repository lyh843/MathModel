# 基于 L2 正则化最小二乘的图像颜色映射

**姓名：** 李云浩    **学号：** 241880324

## 一、解题思路

### 1. 数据处理与特征设计

本实验将$(\text{img1_input.png}, \text{img1_output.png})$以8:2的比例划分为训练集和验证集，学习同一位置输入 RGB 像素与目标 RGB 像素之间的颜色映射，再将该映射应用于测试图像 `img2_input.png`。

首先，三个图像的信息如下：

| 数据 | 张量形状（通道、高、宽） | 像素数 |
| --- | --- | ---: |
| 训练输入图像 | $(3,956,1224)$ | 1,170,144 |
| 训练目标图像 | $(3,956,1224)$ | 1,170,144 |
| 测试输入图像 | $(3,928,1026)$ | 952,128 |

对于归一化后的输入像素 $x=[R,G,B]^\mathsf{T}$，我设计如下14维的非线性特征：

$$
\phi(x)=
[1,R,G,B,RG,RB,GB,R^2,G^2,B^2,R^3,G^3,B^3,RGB]^\mathsf{T}.
$$

特征包括一个常数项、三个一次项、三个二阶通道交叉项、三个平方项、三个立方项以及一个三通道乘积项，共 $d=14$ 维。一次项刻画各通道的线性变换，平方项和立方项用于拟合非线性的颜色与亮度变化，交叉项和 $RGB$ 项表达通道间的相互作用。

### 2. L2 正则化最小二乘模型

按照题目中每行对应一个像素的约定，构造特征矩阵和目标矩阵：

$$
X=
\begin{bmatrix}
\phi(x_1)^\mathsf{T}\\
\vdots\\
\phi(x_N)^\mathsf{T}
\end{bmatrix}
\in\mathbb{R}^{N\times14},
\qquad
Y\in\mathbb{R}^{N\times3}.
$$

令 $W\in\mathbb{R}^{14\times3}$ 为颜色映射参数，则预测结果为 $\widehat{Y}=XW$，优化目标为

$$
\min_W J(W)
=\underbrace{\|XW-Y\|_F^2}_{\text{数据拟合项}}
+\lambda\underbrace{\|W\|_F^2}_{\text{L2 正则化项}},
\qquad \lambda=0.01.
$$

数据拟合项采用所有像素、所有 RGB 通道的平方误差之和；正则化项约束参数大小。本

目标函数对 $W$ 的梯度为

$$
\nabla_W J=2X^\mathsf{T}(XW-Y)+2\lambda W.
$$

脚本在每次迭代中计算全部训练像素的预测值，显式构造上述目标函数，调用 `loss.backward()` 自动计算梯度，再通过 Adam 的 `optimizer.step()` 更新 $W$。

### 3. 训练与预测流程

训练具体设置如下：

| 项目 | 设置 |
| --- | --- |
| 特征维度与参数形状 | 14 维，$W\in\mathbb{R}^{14\times3}$ |
| 参数初始化 | `torch.randn`，随机种子设置为42 |
| 优化器 | Adam |
| L2 正则化系数 | $\lambda=0.01$ |
| 训练次数 | 30,000 |
| 初始学习率 | 0.01 |
| 学习率调度 | `StepLR(step_size=10000, gamma=0.5)` |
| 日志输出间隔 | 每 3,000 次更新，同时输出验证集的数据拟合项误差 |

由于 `schedule.step()` 位于每次参数更新之后，三段训练实际使用的学习率分别为：第 1 至 10,000 次使用 0.01，第 10,001 至 20,000 次使用 0.005，第 20,001 至 30,000 次使用 0.0025。

训练完成后，乘以 255 转换为原始像素尺度，来计算所有 RGB 元素的平均绝对误差。随后对测试图像构造同样的 14 维特征，计算预测值，恢复图像形状，截断至 $[0,1]$ 后保存。

> 其中上述参数的确定是通过额外的代码实验来确定的，实验中对比的参数如下：
>
> - 特征维度：4维一次项；7维增加交叉项；10维增加平方项；14维增加三个立方项和 RGB 乘积
> - 优化器：全批量 SGD (momentum=0.9)、Adam
> - $\lambda: [0.01, 0.1, 1, 10, 100]$
>
> 最终验证出 14维 & Adam & $\lambda = 0.01$ 为最佳配置，最终的代码也采用这一配置。

## 二、运行代码

文件结构如下：

```text
hw1/
|-- img1_input.png       # 训练与验证用的输入图像
|-- img1_output.png      # 训练与验证用的目标图像
|-- img2_input.png       # 测试输入图像
|-- hw1.py				 # 作业代码
|-- img1_predicted.png   # img1 的预测图像
|-- img1_comparison.png  # img1 输入、预测、目标的横排对比图
|-- img2_predicted.png   # img2 的预测图像
|-- img2_comparison.png  # img2 输入与预测的横排对比图
```

其中`hw1.py`代码如下：

```python
import torch
from PIL import Image
from torchvision import transforms

device = 'cuda' if torch.cuda.is_available() else 'cpu'

img1_input = Image.open("img1_input.png").convert("RGB")
img1_output = Image.open("img1_output.png").convert("RGB")
img2_input = Image.open("img2_input.png").convert("RGB")

transform = transforms.ToTensor()

img1_input_tensor = transform(img1_input).to(device=device)
img1_output_tensor = transform(img1_output).to(device=device)
img2_input_tensor = transform(img2_input).to(device=device)

def transform_rgb(img):
    img_r = torch.flatten(img[0])
    img_g = torch.flatten(img[1])
    img_b = torch.flatten(img[2])
    return torch.stack([torch.ones_like(img_r), img_r, img_g, img_b, img_r * img_g, img_r * img_b, img_g * img_b, img_r ** 2, img_g ** 2, img_b ** 2, img_r ** 3, img_g ** 3, img_b ** 3, img_r * img_g * img_b])

X = transform_rgb(img1_input_tensor).to(device=device)
print(X.shape)

torch.manual_seed(42)
W = torch.randn(14, 3, dtype=torch.float32, device=device, requires_grad=True)
lam = 0.01
epochs = 30000
optimizer = torch.optim.Adam([W], lr=0.01)
schedule = torch.optim.lr_scheduler.StepLR(
    optimizer,
    step_size=10000,
    gamma=0.5
)
y_true = torch.flatten(img1_output_tensor, start_dim=1).to(device=device)

generator = torch.Generator().manual_seed(42)
indices = torch.randperm(X.shape[1], generator=generator).to(X.device)
n_train = int(X.shape[1] * 0.8)

train_idx = indices[:n_train]
val_idx = indices[n_train:]

X_train, y_train = X[:, train_idx], y_true[:, train_idx]
X_val, y_val = X[:, val_idx], y_true[:, val_idx]

for epoch in range(epochs):
    optimizer.zero_grad()
    y_pred = W.T @ X_train
    
    data_loss = torch.sum((y_pred - y_train) ** 2)
    struct_loss = torch.sum(W ** 2)
    loss = data_loss + lam * struct_loss
    loss.backward()
    
    optimizer.step()
    schedule.step()
    
    if (epoch + 1) % 3000 == 0:
        with torch.no_grad():
            val_data_loss = torch.sum((W.T @ X_val - y_val) ** 2)
            print(f"epoch={epoch + 1}, loss = {loss.item():.6f}, data_loss = {data_loss.item():.6f}, struct_loss = {struct_loss.item():.6f}, val_data_loss = {val_data_loss.item():.6f}")
        
error = torch.abs(W.T @ X - torch.flatten(img1_output_tensor, start_dim=1)).mean() * 255
print(f"Error = {error:.6f}")

img1_input_tensor_transform, img2_input_tensor_transform = transform_rgb(img1_input_tensor), transform_rgb(img2_input_tensor)
img1_output, img2_output = W.T @ img1_input_tensor_transform, W.T @ img2_input_tensor_transform
img1_output, img2_output = img1_output.reshape_as(img1_input_tensor), img2_output.reshape_as(img2_input_tensor)
img1_output, img2_output = img1_output.clamp(0, 1), img2_output.clamp(0, 1)
img1_output, img2_output = transforms.ToPILImage()(img1_output), transforms.ToPILImage()(img2_output)
img1_output.save("img1_predicted.png")
img2_output.save("img2_predicted.png")
```

## 三、训练结果

### 1. 训练图像

![](/img1_comparison.png)

### 2. 损失变化

表中` data_loss`表示为$\|XW - Y\|^2_F$,  `struct_loss` 表示 $\|W\|_F^2$；由于 $\lambda=0.01$，实际加入总损失的正则化贡献是该列数值的 0.01 倍。

| 迭代次数 | 总损失 `loss` | 数据拟合项 `data_loss` | 正则化项 `struct_loss` | 验证集数据拟合项 `val_data_loss` |
| ---: | ---: | ---: | ---: | ---: |
| 3,000 | 10147.258789 | 10144.062500 | 319.673706 | 2530.085693 |
| 6,000 | 5232.933594 | 5221.388672 | 1154.473999 | 1297.209351 |
| 9,000 | 3876.904541 | 3843.214600 | 3368.997803 | 955.264526 |
| 12,000 | 3209.670410 | 3132.996582 | 7667.375000 | 779.503784 |
| 15,000 | 2942.759033 | 2825.417969 | 11734.114258 | 702.969604 |
| 18,000 | 2824.999512 | 2672.433838 | 15256.556641 | 664.640991 |
| 21,000 | 2779.176758 | 2602.119873 | 17705.697266 | 646.935791 |
| 24,000 | 2759.886230 | 2566.788086 | 19309.824219 | 638.032227 |
| 27,000 | 2749.383545 | 2543.675781 | 20570.773438 | 632.191711 |
| 30,000 | 2743.580078 | 2528.382080 | 21519.804688 | 628.333130 |

从第 3,000 次到第 30,000 次的日志记录，总损失由 10147.258789 降至 2743.580078，下降约 **72.96%**；验证集数据拟合项由 2530.085693 降至 628.333130。前期损失下降较快，后期下降速度逐渐减缓，优化最终趋于稳定。

代码按像素数的 80% 向下取整划分训练集，因此训练集包含 $N_{\mathrm{train}}=936115$ 个像素，验证集包含 $N_{\mathrm{val}}=234029$ 个像素。两组数据拟合项均为平方误差之和，将最后一条日志的数据除以各自的 RGB 元素数可换算得到归一化尺度下的训练均方误差：

$$
\mathrm{MSE}_{\mathrm{train}}
=\frac{2528.382080}{3\times936115}
\approx0.000900310,
\qquad
\mathrm{RMSE}_{\mathrm{train},\,0\text{–}255}
=255\sqrt{\mathrm{MSE}_{\mathrm{train}}}
\approx7.651319.
$$

对应的验证集误差为：

$$
\mathrm{MSE}_{\mathrm{val}}
=\frac{628.333130}{3\times234029}
\approx0.000894951,
\qquad
\mathrm{RMSE}_{\mathrm{val},\,0\text{–}255}
=255\sqrt{\mathrm{MSE}_{\mathrm{val}}}
\approx7.628510.
$$

训练集与验证集的均方误差接近，且各记录点的验证损失持续下降，未在这些记录点观察到验证损失回升。在当前验证集上，未观察到明显的过拟合迹象。

### 3. L1 平均绝对误差

设 $y_{i,c}$ 和 $\widehat{y}_{i,c}$ 分别为归一化后的目标值与模型浮点预测值。脚本计算所有训练像素、所有 RGB 通道的平均绝对误差，并换算至 0–255 像素尺度：

$$
\mathrm{Error}_{0\text{–}255}
=\frac{255}{3N}
\sum_{i=1}^{N}\sum_{c\in\{R,G,B\}}
|y_{i,c}-\widehat{y}_{i,c}|.
$$

算得结果为：
$$
\text{Error}_{0-255} = 5.608175
$$

## 四、测试结果

**图像对比：**

![](/img2_comparison.png)

从已有预测图可以观察到：

1. 输入图整体偏暗、偏绿的现象明显减轻，建筑立面、道路和前景树木的细节更加清晰。
2. 天空呈现浅蓝色，建筑中的红色装饰、灰色墙面及绿色草地具有更明确的色彩区分。

这些现象说明，从训练图像对中学习到的颜色映射在本次测试场景中也产生了可见的亮度和色彩调整效果。

综上，当前实现采用 14 维多项式特征、$\lambda=0.01$ 的 L2 正则化最小二乘目标，以及 Adam 和分段衰减学习率进行 30,000 次迭代训练。训练出来的参数矩阵，应用在测试图上后，输出图像在视觉上呈现出明显的亮度与色彩改善。
