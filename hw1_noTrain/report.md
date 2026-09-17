# 基于 L2 正则化最小二乘的图像颜色映射

**姓名：** 李云浩    **学号：** 241880324

## 一、解题思路

### 1. 数据处理与特征设计

本实验使用 `img1_input.png` 与 `img1_output.png` 中相同位置的像素建立颜色映射，通过 L2 正则化最小二乘的正规方程直接求解参数，再将该映射应用于 `img2_input.png`。拟合阶段使用图像对中的全部像素，不划分验证集。

三个输入文件的信息如下：

| 数据 | 张量形状（通道、高、宽） | 像素数 |
| --- | --- | ---: |
| 拟合输入图像 | $(3,956,1224)$ | 1,170,144 |
| 拟合目标图像 | $(3,956,1224)$ | 1,170,144 |
| 测试输入图像 | $(3,928,1026)$ | 952,128 |

首先将图像转换为 RGB 格式，再使用 `transforms.ToTensor()` 将像素值归一化到 $[0,1]$。对于输入像素 $x=[R,G,B]^\mathsf{T}$，按照代码中的排列顺序构造如下特征：

$$
\phi(x)=
[1,R,B,G,RB,BG,RG,R^2,B^2,G^2,R^3,B^3,G^3,RBG]^\mathsf{T}.
$$

该特征映射共 14 维，包含常数项、三个一次项、三个二阶通道交叉项、三个平方项、三个立方项以及一个三通道乘积项。一次项用于描述各通道的线性变化，高次项用于刻画非线性的亮度与颜色变化，交叉项用于表达不同通道间的相互作用。特征中的通道排列不改变目标图像的 RGB 输出顺序，预测时保持相同的特征排列即可。

为比较不同特征组合的拟合效果，分别取上述特征向量的前 4、7、10、14 项进行了实验：

| 特征维度 | 特征组成 |
| ---: | --- |
| 4 | 常数项与三个一次项 |
| 7 | 在 4 维基础上增加 $RB,BG,RG$ |
| 10 | 在 7 维基础上增加 $R^2,B^2,G^2$ |
| 14 | 在 10 维基础上增加 $R^3,B^3,G^3,RBG$ |

### 2. L2 正则化最小二乘模型

设拟合图像包含 $N$ 个像素，特征维度为 $d$，则

$$
X=[\phi(x_1),\ldots,\phi(x_N)]\in\mathbb{R}^{d\times N},
\qquad
Y=[y_1,\ldots,y_N]\in\mathbb{R}^{3\times N}.
$$

令 $W\in\mathbb{R}^{d\times3}$ 为参数矩阵，预测值为

$$
\widehat{Y}=W^\mathsf{T}X.
$$

对应的优化目标为

$$
\min_W J(W)
=\underbrace{\|W^\mathsf{T}X-Y\|_F^2}_{\text{数据拟合项}}
+\lambda\underbrace{\|W\|_F^2}_{\text{L2 正则化项}},
\qquad \lambda=0.01.
$$

数据拟合项对全部像素、全部 RGB 通道的平方误差求和；正则化项约束权重大小，常数特征对应的权重也参与正则化。

### 3. 解析解推导与实现

利用 Frobenius 范数在转置下不变的性质，可将目标函数写为

$$
J(W)=\|X^\mathsf{T}W-Y^\mathsf{T}\|_F^2+\lambda\|W\|_F^2.
$$

对参数矩阵 $W$ 求导：

$$
\nabla_W J(W)
=2X(X^\mathsf{T}W-Y^\mathsf{T})+2\lambda W.
$$

令梯度等于零，整理得到正规方程：

$$
(XX^\mathsf{T}+\lambda I_d)W=XY^\mathsf{T}.
$$

由于 $\lambda>0$，对于任意非零向量 $v$，有

$$
v^\mathsf{T}(XX^\mathsf{T}+\lambda I_d)v
=\|X^\mathsf{T}v\|_2^2+\lambda\|v\|_2^2>0.
$$

因此系数矩阵在数学上正定且可逆，目标函数具有唯一最小值，解析解为

$$
W^*=(XX^\mathsf{T}+\lambda I_d)^{-1}XY^\mathsf{T}.
$$

代码根据上述公式构造系数矩阵和右端矩阵，通过线性方程求解器计算 $W$：

```python
I = torch.eye(dim, dtype=torch.float32, device=device)
A = X @ X.T + lam * I
B = X @ Y.T
W = torch.linalg.solve(A, B)
```

### 4. 求解与预测设置

| 项目 | 设置 |
| --- | --- |
| 拟合数据 | `img1` 图像对的全部 1,170,144 个像素 |
| 候选特征维度 | 4、7、10、14 |
| L2 正则化系数 | $\lambda=0.01$ |
| 参数求解 | 构造正规方程，调用 `torch.linalg.solve` |
| 数值类型 | `torch.float32` |
| 计算设备 | 优先 CUDA，否则使用 CPU |
| 维度选择依据 | 拟合图像上的总目标函数 $J(W)$ 最小 |
| 图像后处理 | 裁剪到 $[0,1]$，乘以 255，四舍五入，转换为 `uint8` |

程序分别求解四组特征对应的参数，保存总损失最小的模型，用它生成两张预测图像。

## 二、运行代码

文件结构如下：

```text
hw1_noTrain/
|-- img1_input.png        # 拟合输入图像
|-- img1_output.png       # 拟合目标图像
|-- img2_input.png        # 测试输入图像
|-- hw1.py                # 解析求解与预测脚本
|-- img1_predicted.png    # img1 预测图像
|-- img2_predicted.png    # img2 预测图像
|-- report.md            # 实验报告
```

完整代码如下，共 68 行：

```python
import torch
from PIL import Image
from torchvision import transforms

device = 'cuda' if torch.cuda.is_available() else 'cpu'

img1_input = Image.open("img1_input.png").convert("RGB")
img1_output = Image.open("img1_output.png").convert("RGB")
img2_input = Image.open("img2_input.png").convert("RGB")

transform = transforms.ToTensor()

img1_input_tensor = transform(img1_input).to(device, dtype=torch.float32)
img1_output_tensor = transform(img1_output).to(device, dtype=torch.float32)
img2_input_tensor = transform(img2_input).to(device, dtype=torch.float32)

def transform_rgb(img, dim=14):
    r = torch.flatten(img[0])
    g = torch.flatten(img[1])
    b = torch.flatten(img[2])
    rgb_list = [torch.ones_like(r), r, b, g, r * b, b * g, r * g, r ** 2, b ** 2, g ** 2, r ** 3, b ** 3, g ** 3, r * b * g]
    return torch.stack([rgb_list[i] for i in range(dim)])

dim_list = [4, 7, 10, 14]
W_list = []
X_list = []
dim_loss = []
best_loss = float('inf')
best_dim_idx = 0
for idx, dim in enumerate(dim_list):
    X = transform_rgb(img1_input_tensor, dim).to(device)
    Y = torch.flatten(img1_output_tensor, start_dim=1).to(device)

    lam = 0.01
    I = torch.eye(dim, dtype=torch.float32, device=device)
    A = X @ X.T + lam * I
    B = X @ Y.T
    W = torch.linalg.solve(A, B)

    Y_pred = W.T @ X
    loss = ((W.T @ X - Y) ** 2).sum() + lam * (W ** 2).sum()

    dim_loss.append(loss)
    W_list.append(W)
    X_list.append(X)

    print(f"dim = {dim}, loss = {loss.item()}")

    if loss.item() < best_loss:
        best_loss = loss.item()
        best_dim_idx = idx

print(f"best_dim = {dim_list[best_dim_idx]}, best_loss = {best_loss}")

Y_best_pred = W_list[best_dim_idx].T @ X_list[best_dim_idx]
img1_predicted_tensor = Y_best_pred.reshape_as(img1_input_tensor)
img2_predicted_tensor = (W_list[best_dim_idx].T @ transform_rgb(img2_input_tensor, dim_list[best_dim_idx])).reshape_as(img2_input_tensor)

def transform_img(img_tensor):
    return (img_tensor.clamp(0, 1) * 255).round().to('cpu')

img1_predicted = transforms.ToPILImage()(transform_img(img1_predicted_tensor).to(torch.uint8))
img2_predicted = transforms.ToPILImage()(transform_img(img2_predicted_tensor).to(torch.uint8))
img1_predicted.save("img1_predicted.png")
img2_predicted.save("img2_predicted.png")

error = (transform_img(img1_output_tensor) - transform_img(img1_predicted_tensor)).abs().mean()
print(f"Error = {error}")
```

## 三、拟合结果

### 1. 拟合图像

下图从左到右分别为输入图像、预测图像和目标图像：

![img1 输入、预测与目标图像对比](/img1_comparison.png)

输入图像整体偏暗、偏绿。经过映射后，预测图中的白色天花板、木色桌椅、绿色植物和紫色花盆得到较清晰的区分，整体亮度与目标图像接近。预测图与目标图在部分天花板、植物和花盆区域仍存在色彩或局部明暗差异，表明当前特征能够较好地拟合整体颜色变化，但并未完全复现目标图像。==例如小吃字体部分存在部分==

### 2. 不同特征维度的损失

本次脚本运行记录如下。表中的 `loss` 为归一化像素尺度下的数据平方误差之和与正则化贡献之和，即 $J(W)$。

| 特征维度 | 总损失 `loss` |
| ---: | ---: |
| 4 | 55888.3046875 |
| 7 | 12397.2734375 |
| 10 | 10801.1484375 |
| 14 | 3340.6279296875 |

程序最终选择 $d=14$，对应 $W\in\mathbb{R}^{14\times3}$，共 42 个参数。相对于 4 维特征，14 维特征的总损失下降约 **94.02%**。增加二阶交叉项后损失大幅下降，进一步加入立方项和三通道乘积项后也有明显改善，说明这些非线性特征有助于描述本图像对中的颜色映射。

四组特征逐级包含前一组特征。在精确求解下，新增特征的权重可以设为零，因此增加特征不会提高最优目标函数值；本次实验的具体降幅则反映了新增特征带来的拟合收益。这里的“最佳维度”仅指当前拟合数据上的总损失最小，并非通过独立验证集选出的泛化最优维度。

### 3. L1 平均绝对误差

记模型归一化浮点预测为 $\widehat{y}_{i,c}$，保存图片时使用的整数像素为

$$
\widehat{p}_{i,c}
=\operatorname{round}\!\left(255\operatorname{clip}(\widehat{y}_{i,c},0,1)\right).
$$

设目标图像的整数像素为 $p_{i,c}$，则脚本报告的平均绝对误差为

$$
\mathrm{Error}
=\frac{1}{3N}\sum_{i=1}^{N}\sum_{c\in\{R,G,B\}}
|p_{i,c}-\widehat{p}_{i,c}|,
\qquad N=1,170,144.
$$

本次运行输出：

```text
best_dim = 14, best_loss = 3340.6279296875
Error = 5.453637599945068
```

因此，0–255 像素尺度下的 L1 平均绝对误差为

$$
\boxed{\mathrm{Error}\approx5.453638}.
$$

该误差对应裁剪、取整后的最终预测图片。独立读取 `img1_predicted.png` 与 `img1_output.png`，以双精度计算得到 MAE 为 5.453637614971605，与脚本结果在上述保留位数下一致。

## 四、测试结果

将选出的 14 维颜色映射应用于测试图像，得到以下结果，左侧为输入图像，右侧为预测图像：

![img2 输入与预测图像对比](/img2_comparison.png)

从图中可以观察到：

1. 输入图像明显偏暗、偏绿，预测图像整体亮度提高，建筑立面、道路和前景树木更易辨认。
2. 天空呈现浅蓝色，建筑中的红色装饰、灰色墙面与绿色草地具有更明确的色彩区分。

本实验采用最高 14 维的多项式特征与 $\lambda=0.01$ 的 L2 正则化最小二乘模型，通过正规方程直接求解颜色映射参数。最终模型在拟合图像上的整数像素 MAE 约为 5.453638，应用于测试图像后产生了明显的亮度与色彩调整效果。
