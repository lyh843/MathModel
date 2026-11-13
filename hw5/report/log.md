# 作业 5 实验运行记录

本记录来自当前 `hw5/Myhw5.py` 直接预测图像版本的一次完整复跑，模型从随机初始化开始训练。输出头预测每块的干净像素，模型通过 `unpatchify` 直接返回去噪图像。执行时工作目录为 `hw5`，只将 `output_dir` 指向临时目录，保持模型、训练、样本选择和评估代码不变。复跑图片分别收录为本目录的 `digits_comparison.png` 和 `test_comparison.png`。

- Python 环境：`MathModel`
- PyTorch：`2.14.0+cu130`
- 设备：NVIDIA GeForce RTX 4060 Laptop GPU，CUDA
- 随机种子：42
- 模型参数量：202,016
- 训练配置：MNIST 60,000 张，批量大小 256，Adam，学习率 0.001，20 轮

## 训练与评估输出

```text
Epoch 01/20: L1=0.07153
Epoch 02/20: L1=0.03884
Epoch 03/20: L1=0.03309
Epoch 04/20: L1=0.02973
Epoch 05/20: L1=0.02858
Epoch 06/20: L1=0.02783
Epoch 07/20: L1=0.02654
Epoch 08/20: L1=0.02600
Epoch 09/20: L1=0.02541
Epoch 10/20: L1=0.02478
Epoch 11/20: L1=0.02457
Epoch 12/20: L1=0.02352
Epoch 13/20: L1=0.02321
Epoch 14/20: L1=0.02341
Epoch 15/20: L1=0.02269
Epoch 16/20: L1=0.02249
Epoch 17/20: L1=0.02222
Epoch 18/20: L1=0.02180
Epoch 19/20: L1=0.02078
Epoch 20/20: L1=0.02026
0: noisy PSNR=14.149 dB, denoised PSNR=25.120 dB, noisy L1=0.156, denoised L1=0.021
1: noisy PSNR=14.219 dB, denoised PSNR=29.659 dB, noisy L1=0.156, denoised L1=0.012
2: noisy PSNR=14.418 dB, denoised PSNR=24.054 dB, noisy L1=0.152, denoised L1=0.023
3: noisy PSNR=14.092 dB, denoised PSNR=24.019 dB, noisy L1=0.158, denoised L1=0.024
4: noisy PSNR=14.125 dB, denoised PSNR=25.073 dB, noisy L1=0.158, denoised L1=0.020
5: noisy PSNR=14.167 dB, denoised PSNR=23.971 dB, noisy L1=0.156, denoised L1=0.022
6: noisy PSNR=13.620 dB, denoised PSNR=24.215 dB, noisy L1=0.167, denoised L1=0.024
7: noisy PSNR=14.309 dB, denoised PSNR=26.513 dB, noisy L1=0.155, denoised L1=0.018
8: noisy PSNR=14.085 dB, denoised PSNR=23.817 dB, noisy L1=0.160, denoised L1=0.024
9: noisy PSNR=14.258 dB, denoised PSNR=26.038 dB, noisy L1=0.156, denoised L1=0.019
test.png: noisy PSNR=14.112 dB, denoised PSNR=10.178 dB, noisy L1=0.157, denoised L1=0.277
```

## 复跑后的额外检查

两种输入的输出尺寸均与输入一致，输出数值均为有限值；对由递增像素构成的非恒定图像执行 Patch 拆分与还原，结果与输入完全一致。L1 反向传播后，全部模型参数均得到有限梯度。随后临时将输出头的权重和偏置置零，对两种尺寸的全一输入均得到全零输出，验证模型直接返回预测图像。检查在训练和评估全部结束后进行，不影响上述训练随机序列、评估指标和图片。

```text
Parameter count: 202016
Device: cuda
Shape check: (2, 1, 28, 28) -> (2, 1, 28, 28)
Shape check: (2, 1, 32, 32) -> (2, 1, 32, 32)
Backward check: all parameter gradients present and finite
Direct output check: zero head produces zero image for both sizes
```
