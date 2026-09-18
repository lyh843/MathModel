# 基于 L2 正则化最小二乘的图像颜色映射

**姓名：** 李云浩　　**学号：** 241880324

## 一、解题思路

### 1. 数据处理

程序读取 `img1_input.png`、`img1_output.png` 和 `img2_input.png`，将图片转换为 RGB，再用 `transforms.ToTensor()` 将像素值归一化到 $[0,1]$。实际输入形状为：

| 数据                | 张量形状（通道、高、宽） |    像素数 |
| ------------------- | ------------------------ | --------: |
| `img1_input.png`  | $(3,956,1224)$         | 1,170,144 |
| `img1_output.png` | $(3,956,1224)$         | 1,170,144 |
| `img2_input.png`  | $(3,928,1026)$         |   952,128 |

程序优先使用 CUDA，否则使用 CPU。本次实际运行使用 CPU，所有特征、目标和参数均为 `torch.float32`。

### 2. 特征选取过程

代码先用 `transform_rgb` 对四组维度进行对比。其完整特征顺序为

$$
\phi(R,G,B)=
[1,R,B,G,RB,BG,RG,R^2,B^2,G^2,R^3,B^3,G^3,RBG]^{\mathsf T}.
$$

代码依次取前 4、7、10、14 项，进行了L2损失的对比实验：

| 维度 | 特征                          |
| ---: | ----------------------------- |
|    4 | $1,R,B,G$                   |
|    7 | 前 4 项 +$RB,BG,RG$         |
|   10 | 前 7 项 +$R^2,B^2,G^2$      |
|   14 | 前 10 项 +$R^3,B^3,G^3,RBG$ |

后续对特征又进行了一定范围内的实验，综合对比最大最小值、高斯特征、通道之间差的绝对值等特征（该对比实验主要通过该代码实现，故最终代码没有包含这个对比实验的代码），最终预测使用的是以下 13 维：

$$
\phi(R,G,B)=
[
1, R^{0.5},R,R^{1.5},R^2,
G^{0.5},G,G^{1.5},G^2,
B^{0.5},B,B^{1.5},B^2
]^{\mathsf T}.
$$

该特征包含常数项，以及每个通道的 $0.5、1、1.5、2$ 次幂。最终代码在这套特征上重新求解参数，并用它生成 `img1_predicted.png` 和 `img2_predicted.png`。

### 4. L2 正则化最小二乘

设训练图像有 $N$ 个像素，特征维度为 $d$，令

$$
X=[\phi(x_1),\ldots,\phi(x_N)]\in\mathbb R^{d\times N},
\qquad
Y=[y_1,\ldots,y_N]\in\mathbb R^{3\times N}.
$$

令 $W\in\mathbb R^{d\times3}$，预测值为

$$
\widehat Y=W^{\mathsf T}X.
$$

使用 $λ=0.01$，最小化

$$
J(W)=\|W^{\mathsf T}X-Y\|_F^2+\lambda\|W\|_F^2.
$$

令梯度为零得到正规方程

$$
(XX^{\mathsf T}+\lambda I_d)W=XY^{\mathsf T}.
$$

后续调用`torch.linalg.solve()`函数对方程进行求解。

### 5. 图像保存与误差

预测值保存前先裁剪到 $[0,1]$，乘以 255 并四舍五入：

$$
\widehat p=255\cdot\operatorname{round}\left(\operatorname{clip}(\widehat y,0,1)\right).
$$

脚本中的 `Error` 是目标图像和同样处理后的预测值之间的所有 RGB 元素平均绝对误差：

$$
\mathrm{Error}=
\frac{1}{3N}\sum_{i=1}^{N}\sum_{c\in\{R,G,B\}}
|p_{i,c}-\widehat p_{i,c}|,
\qquad N=1,170,144.
$$

误差单位为 0–255 像素值。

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

img1_input_tensor = transform(img1_input).to(device, dtype=torch.float32)
img1_output_tensor = transform(img1_output).to(device, dtype=torch.float32)
img2_input_tensor = transform(img2_input).to(device, dtype=torch.float32)

def transform_rgb(img, dim=14):
    r = torch.flatten(img[0])
    g = torch.flatten(img[1])
    b = torch.flatten(img[2])
    rgb_list = [torch.ones_like(r), r, b, g, r * b, b * g, r * g, r ** 2, b ** 2, g ** 2, r ** 3, b ** 3, g ** 3, r * b * g]
    return torch.stack([rgb_list[i] for i in range(dim)])

print("="*30, "rfb_list = [torch.ones_like(r), r, b, g, r * b, b * g, r * g, r ** 2, b ** 2, g ** 2, r ** 3, b ** 3, g ** 3, r * b * g]", "="*30)

dim_list = [4, 7, 10, 14]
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
  
    print(f"dim = {dim}, loss = {loss.item():.6f}")

print("="*30, "rfb_list = [torch.ones_like(r), r ** 0.5, r, r ** 1.5, r ** 2, g ** 0.5, g, g ** 1.5, g ** 2, b ** 0.5, b, b ** 1.5, b ** 2]", "="*30)

def transform_rgb_best(img):
    r = torch.flatten(img[0])
    g = torch.flatten(img[1])
    b = torch.flatten(img[2])
    rgb_list = [torch.ones_like(r), r ** 0.5, r, r ** 1.5, r ** 2, g ** 0.5, g, g ** 1.5, g ** 2, b ** 0.5, b, b ** 1.5, b ** 2]
    return torch.stack([rgb for rgb in rgb_list])

X = transform_rgb_best(img1_input_tensor).to(device)
Y = torch.flatten(img1_output_tensor, start_dim=1).to(device)

lam = 0.01
I = torch.eye(X.size(0), dtype=torch.float32, device=device)
A = X @ X.T + lam * I
B = X @ Y.T
W = torch.linalg.solve(A, B)

Y_pred = W.T @ X
loss = ((W.T @ X - Y) ** 2).sum() + lam * (W ** 2).sum()

print(f"loss = {loss.item():.6f}")

img1_predicted_tensor = Y_pred.reshape_as(img1_input_tensor)
img2_predicted_tensor = (W.T @ transform_rgb_best(img2_input_tensor)).reshape_as(img2_input_tensor)

def transform_img(img_tensor):
    return (img_tensor.clamp(0, 1) * 255).round().to('cpu')

img1_predicted = transforms.ToPILImage()(transform_img(img1_predicted_tensor).to(torch.uint8))
img2_predicted = transforms.ToPILImage()(transform_img(img2_predicted_tensor).to(torch.uint8))
img1_predicted.save("img1_predicted.png")
img2_predicted.save("img2_predicted.png")

error = (transform_img(img1_output_tensor) - transform_img(img1_predicted_tensor)).abs().mean()
print(f"Error = {error:.6f}")
```

## 三、训练结果

### 1. 训练图像

![](/img1_comparison.png)

### 2. 损失对比实验

采用以下特征序列：

$$
\phi(R,G,B)=
[1,R,B,G,RB,BG,RG,R^2,B^2,G^2,R^3,B^3,G^3,RBG]^{\mathsf T}.
$$

分别取前4、7、10、14维特征进行的对比实验结果如下：

| 特征维度数量 | `loss`     |
| ------------ | ------------ |
| 4            | 55888.304688 |
| 7            | 12397.273438 |
| 10           | 10801.148438 |
| 14           | 3340.627930  |

这里的 `loss` 是归一化像素上的平方误差总和加 L2 正则项：

$$
\mathrm{loss}=\|W^{\mathsf T}X-Y\|_F^2+0.01\|W\|_F^2.
$$

可以看到14 维多项式相对于 4 维特征使该目标函数下降约 **94.01%**，说明特征维度提升对`loss`下降有显著作用。

后续经过大量不同特征的实验，更改为以下特征序列：

$$
\phi(R,G,B)=
[
1, R^{0.5},R,R^{1.5},R^2,
G^{0.5},G,G^{1.5},G^2,
B^{0.5},B,B^{1.5},B^2
]^{\mathsf T}.
$$

计算得L2损失为：

$$
Loss = 1513.943848
$$

它比同一次运行中的 14 维多项式基线低约 **54.61%**。

### 3. L1 平均绝对误差

最终采用上述实验得出的最优特征维度，计算所有训练像素、所有 RGB 通道的平均绝对误差，并换算至 0–255 像素尺度：

$$
\mathrm{Error}=
\frac{1}{3N}\sum_{i=1}^{N}\sum_{c\in\{R,G,B\}}
|p_{i,c}-\widehat p_{i,c}|,
\qquad N=1,170,144.
$$

算得结果为：

$$
\text{Error}= 3.095143
$$

## 四、测试结果

### 1. 测试图像

![](/img2_comparison.png)

从已有预测图可以观察到：

1. 输入图整体偏暗、偏绿的现象明显减轻，建筑立面、道路和前景树木的细节更加清晰。
2. 天空呈现浅蓝色，建筑中的红色装饰、灰色墙面及绿色草地具有更明确的色彩区分。

这些现象说明，从训练图像对中学习到的颜色映射在本次测试场景中也产生了可见的亮度和色彩调整效果。
