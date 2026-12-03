# CIFAR-10 图像分类：CNN、注意力与迁移学习对比

本项目对应《当代人工智能作业三》，使用 PyTorch 完成图像分类模型设计、训练、验证、测试、误差分析和可解释性分析。代码包含基础 CNN、SE 通道注意力、轻量 CIFAR-ResNet18、ImageNet 预训练 MobileNetV3-Small，以及数据增强、标签平滑、学习率调度和早停的完整对照实验。

## 1. 项目结构

```text
lab3/
├─ main.py                    # 统一命令行：训练、评估、汇总、可解释性
├─ src/
│  ├─ data.py                 # 分层划分、数据增强、DataLoader
│  ├─ models.py               # CNN、SE、ResNet18、MobileNet 微调
│  ├─ engine.py               # 训练循环、验证、早停、续训、指标
│  └─ analysis.py             # 曲线、混淆矩阵、误差图库、Grad-CAM
├─ tests/test_core.py         # 不依赖数据下载的核心测试
├─ artifacts/
│  ├─ smoke/                  # 小样本流程验证（运行后生成），不能作为正式性能
│  └─ formal/                 # 完整 CIFAR-10 正式实验结果
├─ data/                      # CIFAR-10 原始数据（不纳入版本库）
├─ report.md                  # 实验报告源文件
├─ 实验三报告_乔奕博_10242140474.pdf   # 报告 PDF（5 页）
├─ 当代人工智能作业三.pdf       # 作业要求原文
└─ requirements.txt
```

## 2. 环境与安装

- Python 3.10+（本次实际运行：Python 3.13.9）
- PyTorch 2.2+（本次实际运行：2.15.0+cpu）
- Windows / Linux / macOS 均可；自动检测 CUDA，无 GPU 时使用 CPU

```powershell
python -m pip install -r requirements.txt
```

若 Windows 出现重复加载 `libiomp5md.dll`，在启动训练前执行：

```powershell
$env:KMP_DUPLICATE_LIB_OK="TRUE"
```

项目入口已设置该兼容变量。正式实验保存 `environment.json`，记录 Python、PyTorch、硬件、线程数等信息。

## 3. 数据集与划分

首次运行会自动下载 CIFAR-10。所有正式实验共享固定的分层随机划分：

| 子集 | 来源 | 样本数 | 用途 |
|---|---|---:|---|
| 训练集 | 官方 50,000 张训练图像 | 45,000 | 参数学习 |
| 验证集 | 官方 50,000 张训练图像 | 5,000 | 选模、调参、早停 |
| 测试集 | 官方独立测试集 | 10,000 | 最终分类性能 |

随机种子为 42，每类在训练/验证子集中的比例一致。索引保存在各实验的 `split_indices.npz`。验证和测试阶段不使用随机增强，测试集不参与模型选择。

若官方地址下载过慢，可先手动下载内容一致的镜像，再使用 `--no-download`：

```powershell
mkdir data -Force
curl.exe -L "https://dataset.bj.bcebos.com/cifar/cifar-10-python.tar.gz" -o "data\cifar-10-python.tar.gz"
```

## 4. 快速验证

运行 10 项核心测试：

```powershell
python -m unittest discover -s tests -v
```

运行全部模型的端到端小样本验证：

```powershell
python main.py all --mode smoke --threads 8
```

`smoke` 使用 512/256/256 张训练/验证/测试图像，各训练 1 轮，只验证模型、checkpoint、曲线、混淆矩阵、误差图库、Grad-CAM 和特征图能否正确生成。其准确率不得作为正式实验结果。

另有 `pilot` 模式（5,000/1,000/1,000 张、3 轮），用于正式训练前检查：

```powershell
python main.py train --experiment cnn_se --mode pilot --threads 8
```

## 5. 正式实验复现

### 5.1 一键运行全部实验

```powershell
python main.py all --mode formal --threads 8 --no-download
```

省略 `--no-download` 时会在数据不存在的情况下自动下载。有 CUDA 的环境默认自动使用 GPU，也可显式传入 `--device cuda`。完整流程在训练、汇总与可视化之后，还会对最终模型执行 `analyze`（温度标定、四视图 TTA、t-SNE 特征空间）。

### 5.2 单独运行某个实验

```powershell
python main.py train --experiment cnn_basic_aug --mode formal --threads 8 --no-download
python main.py train --experiment cnn_se --mode formal --threads 8 --no-download
python main.py train --experiment resnet18 --mode formal --threads 8 --no-download
python main.py train --experiment resnet18_ft --mode formal --threads 8 --no-download
```

可选实验名：

| 实验名 | 目的 |
|---|---|
| `cnn_no_aug` | 基础 CNN，无增强 |
| `cnn_basic_aug` | 基础 CNN＋随机裁剪/水平翻转 |
| `cnn_strong_aug` | 基础 CNN＋RandAugment/RandomErasing |
| `cnn_se` | SE 通道注意力消融 |
| `cnn_se_label_smoothing` | 标签平滑损失消融 |
| `resnet18` | 不同 CNN 架构对比 |
| `resnet18_ft` | 在 ResNet18 最佳权重上低学习率微调（配合 TTA） |
| `resnet18_v2` | ResNet18 延长到 30 轮并加入标签平滑（性能最优的基线） |
| `resnet18_ft_v2` | 在 `resnet18_v2` 最佳权重上低学习率微调，最终模型 |
| `mobilenet_pretrained` | ImageNet 预训练模型分阶段微调 |

从头训练的五组 SmallCNN/SE-SmallCNN 与 ResNet18 均默认最多 12 轮，MobileNet 微调最多 10 轮，构成同预算的架构对比；`resnet18_ft` 在 ResNet18 最佳权重基础上以 3e-4 学习率再微调 4 轮，用于演示低学习率微调与 TTA 的叠加收益。`resnet18_v2` 针对 12 轮预算下验证损失仍未收敛的问题，把训练延长到 30 轮并加入 `label_smoothing=0.1`；`resnet18_ft_v2` 在其最佳权重上以 3e-4 微调 8 轮，为最终模型。所有实验均以验证损失选择最佳权重并恢复该权重，同时配置了早停（SmallCNN patience 5，ResNet18 与迁移学习 patience 3，`resnet18_v2` patience 8，微调 patience 2–4）；若验证损失在预算内持续下降，则不会提前停止，这一点会在 `training_summary.json` 的 `early_stopped` 字段中如实记录。注意 `resnet18_ft` 依赖 `artifacts/formal/resnet18/best.pt`，`resnet18_ft_v2` 依赖 `artifacts/formal/resnet18_v2/best.pt`，需先完成对应训练。可以通过 `--epochs`、`--batch-size` 临时覆盖预算，覆盖值会写入该次实验的 `config.json`。

### 5.3 断点续训

```powershell
python main.py train --experiment cnn_se --mode formal --resume --threads 8 --no-download
```

续训读取 `last.pt` 中的模型、优化器、调度器、历史、早停计数器和最佳验证损失。最终评估始终重新加载 `best.pt`。

### 5.4 只评估、汇总或生成解释性图表

```powershell
python main.py evaluate --experiment all --mode formal --threads 8 --no-download
python main.py summarize --mode formal
python main.py visualize --mode formal --threads 8 --no-download
python main.py analyze --experiment resnet18_ft_v2 --mode formal --threads 8 --no-download
```

`evaluate` 不更新参数，会重新计算测试指标和预测文件；每个实验除标准测试外还会自动计算**测试时增强（TTA）**指标：对原图与水平翻转图的预测概率取平均。TTA 只用于测试阶段，不参与模型选择，因此不改变“按验证集选模”的原则。`summarize` 读取各实验真实 `metrics.json`；`visualize` 对比基础 CNN 与 SE-CNN 的 Grad-CAM，并生成特征图和增强示例。`analyze` 只做推理期分析：在验证集上拟合温度标定并报告 ECE、计算四视图 TTA 准确率、用 t-SNE 可视化测试集特征空间，结果写入 `interpretability/advanced_analysis.json`。

## 6. 训练设置

- SmallCNN：三个卷积块（16/32/64 通道），每块含两层 3×3 Conv、BatchNorm、ReLU、池化和 Dropout，末端为全局平均池化与分类头。
- SE-CNN：仅增加 Squeeze-and-Excitation 通道权重，其余结构与训练配置保持一致。
- CIFAR-ResNet18：18 层残差结构，基础宽度 32；首层为 3×3、stride=1，不使用 ImageNet 版本的最大池化。
- MobileNetV3-Small：载入 ImageNet 权重，输入调整为 64×64；第 1 轮仅训练分类头，之后解冻末端 4 个特征模块，骨干学习率为分类头的 0.1 倍。
- 优化器：AdamW；初始学习率 0.001；weight decay 为 0.0005；梯度范数裁剪为 1.0。
- 调度器：CosineAnnealingLR，最小学习率 0.000001。
- 训练预算：SmallCNN/SE 与基础 ResNet18 为 12 轮；`resnet18_v2` 延长到 30 轮；低学习率微调为 4/8 轮；MobileNet 迁移为 10 轮。
- 正则化：BatchNorm、Dropout、权重衰减；标签平滑组与 `resnet18_v2`/`resnet18_ft_v2` 使用 `label_smoothing=0.1`。
- 基础增强：32×32 随机裁剪（padding=4）和随机水平翻转。
- 强增强：基础增强＋RandAugment（2 个操作、强度 9）＋RandomErasing（p=0.25）。

## 7. 输出文件说明

每个实验目录 `artifacts/<mode>/<experiment>/` 包含：

| 文件 | 内容 |
|---|---|
| `config.json` / `environment.json` | 完整参数与运行环境 |
| `split_indices.npz` | 可复现的数据划分 |
| `history.csv` / `training_curves.png` | 逐轮 loss、accuracy、学习率与曲线 |
| `best.pt` / `last.pt` | 最佳验证权重与最新续训状态 |
| `training_summary.json` | 最佳轮次、验证指标、训练时间（按有效轮次累加）、早停状态 |
| `metrics.json` | 总准确率、宏平均指标、每类指标、混淆矩阵，以及 TTA 准确率/F1 |
| `predictions.csv` / `test_outputs.npz` | 每张测试图像的预测、置信度和类别概率 |
| `evaluation_confusion_matrix*.png` | 原始及归一化混淆矩阵 |
| `misclassified_*.png` | 高置信度错误和典型混淆对图库 |

跨实验汇总位于 `artifacts/formal/comparison.csv`、`summary.json` 和 `model_comparison.png`。增强示例、Grad-CAM 与特征图位于 `artifacts/formal/augmentation_examples.png` 和 `artifacts/formal/interpretability/`；`analyze` 额外生成 `calibration.png`（可靠性曲线与置信度分布）、`feature_tsne.png`（测试集特征 t-SNE）与 `advanced_analysis.json`（温度、ECE、两/四视图 TTA 准确率）。

## 8. 常见问题

- **下载慢或失败**：使用第 3 节镜像手动下载，保留文件名不变，再加 `--no-download`。
- **内存不足**：增加命令参数 `--batch-size 64`。
- **Windows 多进程 DataLoader 问题**：保持默认 `--num-workers 0`。
- **CUDA 不可用**：使用默认 `--device auto` 或显式 `--device cpu`。
- **只需检查结果，不要重训**：使用 `evaluate`，不要再次使用 `train` 或 `all`。
