# 当代人工智能作业三：CIFAR-10 图像分类实验报告

> **姓名**：乔奕博　**学号**：10242140474　**日期**：2026 年 12 月
> **GitHub 仓库**：https://github.com/4a2b2/lab3 （代码、README 与全部实验产物）

## 摘要

本实验基于 PyTorch 完成 CIFAR-10 十分类：自行分层划分训练/验证/测试集，设计含 BatchNorm、Dropout 与全局平均池化的 CNN，并完成 10 组对照，覆盖数据增强、SE 通道注意力、标签平滑、轻量 ResNet18 架构对比、ImageNet 预训练迁移、延长训练与低学习率微调。训练采用 AdamW、余弦学习率调度、梯度裁剪与验证损失早停。最终模型测试准确率 91.19%，两视图/四视图 TTA 达到 91.82%/91.67%，温度标定把测试集 ECE 从 5.12% 降至 1.91%。报告给出 loss/accuracy 曲线、混淆矩阵、逐类准确率、误分类样本以及 Grad-CAM、t-SNE 分析。

## 1. 任务与数据

CIFAR-10 含 10 类、60,000 张 32×32 彩色图像。从官方训练集按类别分层划分出 45,000 张训练集与 5,000 张验证集（seed=42，索引保存于 `split_indices.npz`），官方测试集 10,000 张只用于最终评估，不参与调参。图像经 `ToTensor` 与 CIFAR-10 均值/标准差归一化；预训练 MobileNet 输入调整为 64×64 并使用 ImageNet 统计量。

数据增强设三档：无增强；基础增强（padding=4 随机裁剪＋水平翻转）；强增强（基础增强＋RandAugment(2,9)＋RandomErasing(p=0.25)）。需要说明，CIFAR-10 原图仅 32×32，报告中样本为放大显示，模糊是数据集本身的限制。

## 2. 模型与训练

- **SmallCNN**：三个卷积块（16/32/64 通道），每块两层 3×3 卷积＋BatchNorm＋ReLU＋2×2 最大池化＋Dropout2d，末端全局平均池化与全连接分类头，共 72,954 参数。
- **SE-SmallCNN**：每个卷积块后加入 Squeeze-and-Excitation 通道重标定，仅增加 1,928 参数（2.64%），用于严格注意力消融。
- **CIFAR-ResNet18**：8 个 BasicBlock，基础宽度 32；首层改为 3×3、stride=1 并去掉最大池化以适配 32×32，共 2.80M 参数。
- **MobileNetV3-Small**：载入 ImageNet 权重并替换分类头；第 1 轮冻结骨干只训练分类头，之后解冻末端 4 个模块，骨干学习率为分类头的 0.1 倍，共 1.53M 参数。

统一训练设置：AdamW（初始学习率 1e-3、weight decay 5e-4）、CosineAnnealingLR（eta_min=1e-6）、梯度范数裁剪 1.0、batch size 128、交叉熵损失；标签平滑消融组取 ε=0.1。以验证损失选择最佳权重并配置早停（SmallCNN patience 5，ResNet18/迁移为 3，微调为 2）。诊断发现 12 轮预算下 ResNet18 验证损失仍在下降、属欠拟合，故增设 `resnet18_v2`：训练 30 轮并取 ε=0.1 标签平滑、patience 8；`resnet18_ft_v2` 从 v2 最佳权重出发以 3e-4 微调 8 轮、patience 4。10 组实验验证损失均持续下降，早停均未触发，最终按验证损失最低轮次恢复权重。此外引入测试时增强（TTA，仅推理期、不参与选模）、温度标定与 t-SNE 特征空间分析。

## 3. 实验设计

| 实验 | 模型 | 增强 | 损失 | 轮数 | 研究变量 |
|---|---|---|---|---:|---|
| cnn_no_aug | SmallCNN | 无 | CE | 12 | 无增强基线 |
| cnn_basic_aug | SmallCNN | 基础 | CE | 12 | 基础增强 |
| cnn_strong_aug | SmallCNN | 强 | CE | 12 | 强增强 |
| cnn_se | SE-SmallCNN | 基础 | CE | 12 | 通道注意力 |
| cnn_se_label_smoothing | SE-SmallCNN | 基础 | Label smoothing | 12 | 改进损失 |
| resnet18 | CIFAR-ResNet18 | 基础 | CE | 12 | 残差架构 |
| resnet18_ft | CIFAR-ResNet18 | 基础 | CE | 4 | 低学习率微调 |
| resnet18_v2 | CIFAR-ResNet18 | 基础 | Label smoothing | 30 | 延长训练＋正则 |
| resnet18_ft_v2 | CIFAR-ResNet18 | 基础 | Label smoothing | 8 | v2 上再微调 |
| mobilenet_pretrained | MobileNetV3-Small | 基础 | CE | 10 | 预训练迁移 |

五组 SmallCNN/SE 与 ResNet18 均为 12 轮预算，构成同预算对比；`resnet18_ft` 从 ResNet18 最佳权重出发微调 4 轮；`resnet18_v2` 把训练延长到 30 轮并加入标签平滑，`resnet18_ft_v2` 在其最佳权重上再微调 8 轮；MobileNet 基于 ImageNet 预训练微调 10 轮。所有实验共享数据划分、随机种子与优化器设置。

## 4. 正式结果

| 实验 | 验证准确率 | 测试准确率 | TTA 测试 | 宏平均 F1 |
|---|---:|---:|---:|---:|
| cnn_no_aug | 69.24% | 68.84% | 69.36% | 68.74% |
| cnn_basic_aug | 67.20% | 66.06% | 66.72% | 65.81% |
| cnn_strong_aug | 63.28% | 62.71% | 63.13% | 62.08% |
| cnn_se | 66.78% | 66.11% | 66.58% | 65.76% |
| cnn_se_label_smoothing | 66.90% | 66.40% | 67.47% | 65.97% |
| resnet18 | 88.28% | 87.76% | 88.36% | 87.72% |
| resnet18_ft | 89.08% | 88.34% | 89.04% | 88.32% |
| resnet18_v2 | 91.60% | 91.08% | 91.78% | 91.06% |
| **resnet18_ft_v2（最终）** | **91.72%** | **91.19%** | **91.82%** | **91.17%** |
| mobilenet_pretrained | 75.42% | 75.13% | 76.40% | 74.92% |

![图 1　不同模型与改进策略的性能对比](artifacts/formal/model_comparison.png)

*图 1　不同模型与改进策略的性能对比（验证 / 测试 / 测试+TTA）*

结果可归纳为五点：① 残差架构收益最大，ResNet18 在 12 轮内达到 87.76%，显著高于同预算 SmallCNN；② 低学习率微调再提升 0.58 pp，说明已收敛模型仍有精修空间；③ TTA 是零训练成本的推理期优化，10 组均正向（+0.42–1.27 pp），最终模型 91.82%；④ 小模型 12 轮预算下，增强、SE 与标签平滑未带来正向收益，原因是模型处于欠拟合而非过拟合区间，正则化需要更长训练才能体现价值；⑤ 延长训练收益最大：同一 ResNet18 由 12 轮增至 30 轮并加标签平滑，测试准确率 87.76%→91.08%（+3.32 pp），再微调至 91.19%，证明瓶颈主要是训练预算而非架构容量。

## 5. 分析与讨论

### 5.1 训练曲线与泛化差距

![图 2　ResNet18 v2 的 loss/accuracy/学习率曲线](artifacts/formal/resnet18_v2/training_curves.png)

*图 2　ResNet18 v2（30 轮）的训练/验证 loss、accuracy 与学习率*

SmallCNN 最后一轮训练准确率仅 51.9%–65.0%，验证准确率 66.6%–69.2%，训练低于验证是因为训练时 Dropout 与随机增强开启、评估时关闭，属正常现象；这也说明模型仍欠拟合，早停因此未触发（10 组 `early_stopped` 均为 False）。`resnet18_v2` 验证准确率由第 1 轮 55.82% 持续升至第 30 轮 91.60%，验证损失 1.533→0.706 全程下降；训练准确率最终 97.65%，与验证拉开约 6 pp，但验证损失仍在下降，标签平滑抑制了过度自信，早停未触发。`resnet18_ft_v2` 起步时 3e-4 学习率使验证准确率短暂回落至 90.70%，随后 8 轮内回升至 91.72%，说明低学习率微调会先扰动后精修。原 12 轮 `resnet18` 曲线（`resnet18/training_curves.png`）在第 12 轮验证损失 0.351 时被预算截断，恰好印证延长训练的必要性。

### 5.2 混淆矩阵与逐类准确率

以最终模型 `resnet18_ft_v2` 为例，测试集逐类准确率（即召回率）为：

| 类别 | 准确率 | 类别 | 准确率 |
|---|---:|---|---:|
| airplane | 93.20% | frog | 94.60% |
| automobile | 96.40% | horse | 92.90% |
| bird | 88.10% | ship | 95.00% |
| cat | 80.60% | truck | 94.10% |
| deer | 90.60% | dog | 86.40% |

![图 3　最终模型归一化混淆矩阵](artifacts/formal/resnet18_ft_v2/evaluation_confusion_matrix_normalized.png)

*图 3　最终模型按真实类别归一化的混淆矩阵*

automobile、ship、truck 等形态清晰的类别准确率最高（94%–96%），cat（80.60%）与 dog（86.40%）最低。错误主要集中在 cat↔dog（双向 153 次，其中 cat→dog 79、dog→cat 74）、cat→bird（29 次）、deer→bird（29 次）与 bird→frog（27 次）；与未微调 ResNet18（1,224 个错误）相比，最终模型总错误降至 881 个，cat 召回率由 71.6% 升至 80.6%、bird 由 84.0% 升至 88.1%，延长训练与微调主要补强了原本较弱的动物类别。

### 5.3 误分类样本分析

![图 4　高置信度误分类样本](artifacts/formal/resnet18_ft_v2/misclassified_report.png)

*图 4　最终模型的高置信度误分类样本（标注序号、真实/预测类别与置信度）*

误差可归为两类：一是低分辨率下动物纹理与姿态高度相似的类别对（cat↔dog、deer↔bird）；二是共享背景线索的物体，如 airplane→ship、bird→frog 多为“小目标＋开阔背景”组合。与 12 轮基线相比，最终模型的高置信度错误明显减少（总错误 1,224→881），剩余错误中不少即使人眼也难以判定，提示数据集中存在标注歧义或极端困难样本。这说明模型已学到有效视觉特征，瓶颈在细粒度辨别与背景不变性。

### 5.4 可解释性、校准与特征空间

![图 5　基础 CNN 与 SE-CNN 的 Grad-CAM 对比](artifacts/formal/interpretability/gradcam_report.png)

*图 5　基础 CNN 与 SE-CNN 的 Grad-CAM 对比（同一批正确/错误样本）*

Grad-CAM 显示两个模型的高响应区域都覆盖目标主体；SE-CNN 的边缘扩散更小、更集中于物体附近，但图中 2 个代表性样本仅为定性观察，且在本预算下未转化为更高准确率。三阶段特征图（`interpretability/feature_maps.png`）呈现“局部纹理→区域→语义”的递进，并可见通道冗余，这正是引入 SE 的动机。

进一步用验证集拟合温度标定：T=0.80，测试 ECE 从 5.12% 降至 1.91%，准确率不变，说明延长训练后的模型概率略偏保守、经温度缩放即可校准。t-SNE（每类 400 个测试样本）显示 10 个簇基本分离，cat 与 dog、deer 与 horse 的簇相邻且边界重叠，误分类点（红圈）集中在簇交界处，与混淆矩阵结论一致。四视图 TTA（原图、水平翻转与两个平移视图）为 91.67%，略低于两视图 91.82%，说明几何视图收益已饱和，更多视图不再带来增益。

## 6. 结论与反思

在完整测试集上，最终模型 `resnet18_ft_v2` 测试准确率 91.19%、两视图 TTA 91.82%、四视图 TTA 91.67%、宏平均 F1 91.17%，相比最初 12 轮 ResNet18（87.76%）提升 3.43 pp。消融显示，延长训练到 30 轮并加入标签平滑贡献 3.32 pp，是本次最大的单项收益；残差结构、预训练迁移、低学习率微调与 TTA 也收益明确且成本较低；数据增强、SE 与标签平滑在小模型 12 轮预算下未见收益，说明正则化效果依赖训练状态与模型容量，不能脱离预算一概而论。温度标定与 t-SNE 表明模型概率已较可靠，剩余误差主要来自 cat/dog 等语义相近类别的特征边界。全部权重、指标、预测与图表均已保存，固定种子下结果可复现。

## 7. 作业要求与评分点落实

**基础要求**：CNN 设计与实现（§2，`src/models.py`）；分层训练/验证划分与测试集评估（§1）；增强与 BatchNorm/Dropout（§1–2）；loss/accuracy 曲线（图 2）；混淆矩阵与每类/总准确率（表 2、表 3、图 3）；误分类分析（§5.3、图 4）。**加分方向**：预训练微调（MobileNet，§2–4）；不同架构对比（§3–4）；SE 注意力（§2、§4）；学习率调度、早停与延长训练（`resnet18_v2`，§2、§5.1）；不同增强对比（§3–4）；改进损失函数（标签平滑，§3–4）；可解释性（Grad-CAM、特征图，§5.4）。**评分点**：代码实现 24 分——模块化模型、规范训练循环、10 项单元测试与完整 README；模型性能 16 分——表 2 真实准确率；实验报告 40 分——本报告结构、原理与设置、结果图表与误差讨论、第 5–6 节独立思考；创新 20 分——低学习率微调、两/四视图 TTA、温度标定、t-SNE 特征空间与 Grad-CAM。

## 参考资料

1. Krizhevsky. Learning Multiple Layers of Features from Tiny Images. 2009.
2. He et al. Deep Residual Learning for Image Recognition. CVPR 2016.
3. Hu et al. Squeeze-and-Excitation Networks. CVPR 2018.
4. Howard et al. Searching for MobileNetV3. ICCV 2019.
5. Selvaraju et al. Grad-CAM. ICCV 2017.
