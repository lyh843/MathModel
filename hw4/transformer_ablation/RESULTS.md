# 注意力头数与位置编码对照实验

## 结论

本次实验中，**单头加位置编码与四头加位置编码的重构表现接近**。
单头的测试 L1 相对高约 0.12%，测试 MSE 则略低，不能据此认定四头全面优于单头。
关闭位置编码后，测试 L1 相对高约 1.00%，量化 MSE 也更高，但模型仍能正常重建数字。

三组均只有一个初始化和一个训练随机种子组合。这些是当前结构、训练预算和随机种子下的
观察，不能据此声称统计显著，也不能断言位置编码在所有卷积 VQ-VAE 中都不可缺少。

## 实验设置

- 实验时模型与诊断函数从 `../Myhw4_conv.ipynb` 提取，不执行原 Notebook 的训练单元。
  原模型现已原样归档到 `reference_models.py`，复现脚本使用归档模型，保持本次实验的结构与源码哈希。
- 三组分别为：四头加位置编码、单头加位置编码、四头无位置编码。
- 每组使用全部 60,000 张 MNIST 训练图片，从头训练 100 轮。
- batch size 为 256；Adam 学习率为 `4e-5`。
- 损失为 L1 + codebook MSE + commitment MSE，后两项系数均为 1。
- hard Gumbel-Softmax 温度从 1.0 线性降至 0.5。
- 三组的起始 state_dict 张量完全一致，初始化种子与数据打乱种子均为 42，
  Gumbel 采样种子独立重置为 142，开启 PyTorch 确定性算法。
- 无位置编码组保留但冻结位置参数，且不将其加入 token，以对齐初始化时的随机数消耗。
- 主表使用全部 10,000 张测试图片，评估时使用确定性的最高分码字。
- 热力图与 PCA 使用相同的 256 张固定测试图片，具体编号保存在 `summary.json`。

完整配置、源码哈希和指标见 [summary.json](summary.json)，数值表见 [metrics.csv](metrics.csv)。
每组约训练 17.5 分钟，三组累计约 52.5 分钟。

## 完整测试集结果

| 配置 | 测试 L1 ↓ | 测试 MSE ↓ | 量化 MSE ↓ | 使用码字数 | 有效码字数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 四头加位置编码 | 0.036583 | 0.008421 | 0.001719 | 28/64 | 20.05 |
| 单头加位置编码 | 0.036627 | 0.008334 | 0.001716 | 26/64 | 17.56 |
| 四头无位置编码 | 0.036949 | 0.008557 | 0.002467 | 39/64 | 20.98 |

L1 和重构 MSE 均按像素平均。量化 MSE 是 Encoder 特征与所选码字的均方差。
有效码字数是码字使用分布的 perplexity，不等于非零计数的码字数量。
无位置编码组使用更多码字，却没有得到更低的重构误差，因此不能将码字使用数直接视为质量评分。

单头与四头加位置编码的总参数和可训练参数均为 168,929，实际训练时间也接近。
在固定 `d_model=32` 的情况下，改变头数主要改变注意力子空间的划分，
并不减少 Q/K/V 和输出投影矩阵的参数量。无位置编码组可训练参数为 167,361，少了 1,568 个位置参数。

## 图像观察

- [训练曲线与测试 L1](training_and_test.png)：单头与四头曲线接近；无位置编码组进入明显下降阶段较晚。
- [数字 0 至 9 对照](digits_comparison.png)：固定展示训练集中每个数字首次出现的样本，不筛选结果；
  三组都能保留主要形状，局部笔画和模糊程度有差别。
- [同一数字 5 的加噪重建](noisy_five_comparison.png)：三组使用同一份标准差为 `5/255` 的高斯噪声。
  这是固定样本展示，不构成模型整体去噪能力的评估。
- [码字使用热力图与 PCA](codebook_comparison.png)：各组共享热力图色条；
  PCA 由各模型的 Encoder 特征与自身码本分别拟合，不是跨模型共用的坐标系。

主表码字数使用全部测试集；图中码字数使用 256 张测试图片，所以可能小于主表。
例如单头组主表使用 26 个码字，图中使用 25 个；无位置编码组分别为 39 和 35 个。

## 在 Notebook 中加载实验权重

当前 Notebook 已改成单头、无位置编码的精简结构，使用 `MyConvTFVQVAE()` 创建。
本报告的单头组仍然有位置编码，与精简结构不同。要创建这个实验模型，
请从归档文件导入原来的类：

```python
from transformer_ablation.reference_models import MyConvTFVQVAE as ReferenceTFVQVAE

tf_model = ReferenceTFVQVAE(nhead=1, use_position=True).to(device)
```

也可以直接加载本次已训练好的单头权重，无需再次训练：

```python
tf_model = ReferenceTFVQVAE(nhead=1, use_position=True).to(device)
saved = torch.load('transformer_ablation/head1_position/weights.pt',
                   map_location=device, weights_only=True)
tf_model.load_state_dict(saved['model_state_dict'])
tf_model.temperature = saved['temperature']
tf_model.eval()
```

以上相对路径以 `hw4/` 为工作目录；模型结构参数必须与权重对应。
复现实验命令见 [README.md](README.md)。
