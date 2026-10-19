# MathModel

数学建模课程作业，包含图像拟合、MNIST VAE、VAE-GAN 和 VQ-VAE 实验。

## Python 环境

环境名称为 `MathModel`，使用 Python 3.11。`environment.yml` 包含项目依赖及常用科学计算工具：

- 深度学习与图像处理：PyTorch、TorchVision、Pillow（当前配置使用 CPU 版 PyTorch）。
- 科学计算与数据分析：NumPy、SciPy、Pandas、SymPy、scikit-learn、openpyxl。
- 可视化：Matplotlib、Seaborn。
- 交互式开发：JupyterLab、Notebook、IPython/ipykernel、ipywidgets、nbconvert、tqdm。

激活已有环境：

```bash
conda activate MathModel
```

在项目根目录创建环境并注册 Notebook 内核：

```bash
conda env create -f environment.yml
conda run -n MathModel python -m ipykernel install --user --name MathModel --display-name "MathModel"
```

启动 JupyterLab：

```bash
conda activate MathModel
jupyter lab
```

打开 `.ipynb` 后选择 **MathModel** 内核；在 VS Code 中也选择 `MathModel` 环境作为 Python 解释器和 Notebook 内核。

不激活环境也可以运行脚本，例如：

```bash
conda run -n MathModel python hw2/conv_vae.py
```

部分作业通过 `./data` 访问数据、通过相对路径保存结果，运行时请将工作目录切换到对应的 `hw*` 目录，或按照脚本提供的路径参数设置。
