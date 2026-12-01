"""训练曲线、误差分析与模型可解释性可视化。"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as font_manager
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import confusion_matrix


def configure_plot_style():
    available = {font.name for font in font_manager.fontManager.ttflist}
    for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Arial Unicode MS"):
        if name in available:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            break
    plt.rcParams["axes.unicode_minus"] = False
    sns.set_theme(style="whitegrid", rc={"font.sans-serif": plt.rcParams["font.sans-serif"]})


def _parent(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def denormalize(image, mean, std):
    array = image.detach().cpu().numpy().transpose(1, 2, 0)
    array = array * np.asarray(std) + np.asarray(mean)
    return np.clip(array, 0, 1)


def plot_history(history, output_path, title="训练过程"):
    configure_plot_style()
    frame = pd.DataFrame(history) if not isinstance(history, pd.DataFrame) else history
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    axes[0].plot(frame["epoch"], frame["train_loss"], label="训练集")
    axes[0].plot(frame["epoch"], frame["val_loss"], label="验证集")
    axes[0].set(title=f"{title}：Loss", xlabel="Epoch", ylabel="Loss")
    axes[0].legend()
    axes[1].plot(frame["epoch"], frame["train_accuracy"], label="训练集")
    axes[1].plot(frame["epoch"], frame["val_accuracy"], label="验证集")
    axes[1].set(title=f"{title}：Accuracy", xlabel="Epoch", ylabel="Accuracy")
    axes[1].legend()
    axes[2].plot(frame["epoch"], frame["learning_rate"], color="#2b6cb0")
    axes[2].set(title="学习率调度", xlabel="Epoch", ylabel="Learning rate")
    fig.tight_layout()
    fig.savefig(_parent(output_path), dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrices(targets, predictions, class_names, output_prefix):
    configure_plot_style()
    matrix = confusion_matrix(targets, predictions, labels=np.arange(len(class_names)))
    for normalize, suffix, title in (
        (False, "confusion_matrix.png", "混淆矩阵（样本数）"),
        (True, "confusion_matrix_normalized.png", "混淆矩阵（按真实类别归一化）"),
    ):
        values = matrix.astype(float) if normalize else matrix
        if normalize:
            values = values / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(
            values,
            annot=True,
            fmt=".2f" if normalize else "d",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            cbar=True,
            ax=ax,
        )
        ax.set(title=title, xlabel="预测类别", ylabel="真实类别")
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        plt.setp(ax.get_yticklabels(), rotation=0)
        fig.tight_layout()
        fig.savefig(_parent(Path(f"{output_prefix}_{suffix}")), dpi=180, bbox_inches="tight")
        plt.close(fig)
    return matrix


def plot_experiment_comparison(records, output_path):
    """records 需包含 name、best_val_accuracy、test_accuracy，可选 tta_test_accuracy。"""
    configure_plot_style()
    frame = pd.DataFrame(records)
    has_tta = "tta_test_accuracy" in frame and frame["tta_test_accuracy"].notna().any()
    x = np.arange(len(frame))
    width = 0.26 if has_tta else 0.36
    fig, ax = plt.subplots(figsize=(max(12, len(frame) * 1.7), 5.6))
    offset = width if has_tta else width / 2
    bars_val = ax.bar(x - offset, frame["best_val_accuracy"] * 100, width, label="验证集")
    bars_test = ax.bar(x, frame["test_accuracy"] * 100, width, label="测试集")
    ax.bar_label(bars_val, fmt="%.2f", padding=2, fontsize=7)
    ax.bar_label(bars_test, fmt="%.2f", padding=2, fontsize=7)
    if has_tta:
        bars_tta = ax.bar(
            x + offset,
            frame["tta_test_accuracy"].fillna(0) * 100,
            width,
            label="测试集 + TTA",
            color="#2f855a",
        )
        for bar, value in zip(bars_tta, frame["tta_test_accuracy"]):
            if pd.notna(value):
                ax.annotate(
                    f"{value * 100:.2f}",
                    (bar.get_x() + bar.get_width() / 2, value * 100),
                    ha="center",
                    va="bottom",
                    fontsize=7,
                )
    ax.set_xticks(x, frame["name"], rotation=25, ha="right")
    ax.set(ylabel="Accuracy (%)", title="不同模型与改进策略性能对比", ylim=(0, 100))
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(_parent(output_path), dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_error_gallery(
    dataset,
    targets,
    predictions,
    probabilities,
    class_names,
    mean,
    std,
    output_path,
    max_items=20,
    pairs=False,
):
    """保存高置信度误分类图库，或主要混淆对的代表样本。"""
    configure_plot_style()
    targets = np.asarray(targets)
    predictions = np.asarray(predictions)
    probabilities = np.asarray(probabilities)
    confidence = probabilities.max(axis=1)
    errors = np.flatnonzero(targets != predictions)
    if len(errors) == 0:
        return []

    if pairs:
        matrix = confusion_matrix(targets, predictions, labels=np.arange(len(class_names)))
        matrix = matrix.copy()
        np.fill_diagonal(matrix, 0)
        pair_order = np.dstack(np.unravel_index(np.argsort(matrix.ravel())[::-1], matrix.shape))[0]
        selected = []
        for true_class, predicted_class in pair_order:
            if matrix[true_class, predicted_class] == 0 or len(selected) >= max_items:
                continue
            candidates = errors[
                (targets[errors] == true_class) & (predictions[errors] == predicted_class)
            ]
            candidates = candidates[np.argsort(confidence[candidates])[::-1]][:2]
            selected.extend(candidates.tolist())
        selected = selected[:max_items]
    else:
        selected = errors[np.argsort(confidence[errors])[::-1]][:max_items].tolist()

    columns = 5
    rows = int(np.ceil(len(selected) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(15, 3.4 * rows), squeeze=False)
    for axis in axes.ravel():
        axis.axis("off")
    for axis, position in zip(axes.ravel(), selected):
        image, _ = dataset[position]
        # CIFAR-10 原图为 32×32，使用最近邻插值保持像素边界清晰
        axis.imshow(denormalize(image, mean, std), interpolation="nearest")
        axis.set_title(
            f"#{position} 真实: {class_names[targets[position]]}\n"
            f"预测: {class_names[predictions[position]]} ({confidence[position]:.1%})",
            fontsize=9,
        )
        axis.axis("off")
    fig.suptitle("典型混淆对样本" if pairs else "高置信度误分类样本", fontsize=15)
    fig.tight_layout()
    fig.savefig(_parent(output_path), dpi=180, bbox_inches="tight")
    plt.close(fig)
    return selected


class GradCAM:
    """通过目标层激活与梯度生成 Grad-CAM。"""

    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients = None

        def forward_hook(_module, _inputs, output):
            self.activations = output
            output.register_hook(self._save_gradient)

        self.handle = target_layer.register_forward_hook(forward_hook)

    def _save_gradient(self, gradient):
        self.gradients = gradient

    def generate(self, image, class_index=None):
        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        logits = self.model(image)
        if class_index is None:
            class_index = int(logits.argmax(dim=1).item())
        score = logits[:, class_index].sum()
        score.backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=image.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam[0, 0].detach().cpu().numpy()
        cam -= cam.min()
        cam /= max(float(cam.max()), 1e-8)
        return cam, class_index

    def close(self):
        self.handle.remove()


def _overlay_cam(image, cam):
    heatmap = plt.get_cmap("jet")(cam)[..., :3]
    return np.clip(0.45 * image + 0.55 * heatmap, 0, 1)


def save_gradcam_comparison(
    models,
    dataset,
    positions,
    class_names,
    mean,
    std,
    output_path,
    device,
):
    """models 为 (显示名, 模型, 目标层) 列表，各模型使用相同样本。"""
    configure_plot_style()
    rows = len(positions)
    columns = 1 + len(models)
    fig, axes = plt.subplots(rows, columns, figsize=(4 * columns, 3.4 * rows), squeeze=False)
    for row, position in enumerate(positions):
        image, target = dataset[position]
        original = denormalize(image, mean, std)
        axes[row, 0].imshow(original, interpolation="nearest")
        axes[row, 0].set_title(f"原图 #{position}\n真实: {class_names[target]}", fontsize=10)
        for column, (name, model, target_layer) in enumerate(models, start=1):
            cam_generator = GradCAM(model, target_layer)
            try:
                cam, predicted = cam_generator.generate(image.unsqueeze(0).to(device))
            finally:
                cam_generator.close()
            axes[row, column].imshow(_overlay_cam(original, cam), interpolation="nearest")
            axes[row, column].set_title(
                f"{name}\n关注类别: {class_names[predicted]}", fontsize=10
            )
    for axis in axes.ravel():
        axis.axis("off")
    fig.suptitle("基础 CNN 与 SE 注意力模型的 Grad-CAM 对比", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(_parent(output_path), dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_feature_maps(model, layers, image, output_path, device, max_channels=8):
    """展示多个卷积阶段的前若干通道特征图。"""
    configure_plot_style()
    activations = []
    handles = []

    def make_hook(store):
        def hook(_module, _inputs, output):
            store.append(output.detach().cpu())

        return hook

    for layer in layers:
        store = []
        activations.append(store)
        handles.append(layer.register_forward_hook(make_hook(store)))
    model.eval()
    with torch.no_grad():
        model(image.unsqueeze(0).to(device))
    for handle in handles:
        handle.remove()

    rows = len(layers)
    fig, axes = plt.subplots(rows, max_channels, figsize=(16, 2.5 * rows), squeeze=False)
    for row, store in enumerate(activations):
        feature = store[0][0]
        for column in range(max_channels):
            axis = axes[row, column]
            channel = feature[min(column, feature.shape[0] - 1)].numpy()
            axis.imshow(channel, cmap="viridis", interpolation="nearest")
            axis.axis("off")
            if column == 0:
                axis.set_title(f"Stage {row + 1}\n通道 0", fontsize=9)
            elif row == 0:
                axis.set_title(f"通道 {column}", fontsize=9)
    fig.suptitle("SE-CNN 不同卷积阶段的特征图", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(_parent(output_path), dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_augmentation_examples(image_array, transforms_with_names, mean, std, output_path):
    """对同一图像重复应用不同训练增强，直观展示随机变换。"""
    configure_plot_style()
    repeats = 5
    image = Image.fromarray(image_array)
    fig, axes = plt.subplots(len(transforms_with_names), repeats, figsize=(13, 7), squeeze=False)
    for row, (name, transform) in enumerate(transforms_with_names):
        for column in range(repeats):
            tensor = transform(image)
            axes[row, column].imshow(denormalize(tensor, mean, std), interpolation="nearest")
            axes[row, column].axis("off")
            if column == 0:
                axes[row, column].set_title(name, loc="left", fontsize=11)
    fig.suptitle("不同数据增强策略示例（同一原图的随机结果）", fontsize=15)
    fig.tight_layout()
    fig.savefig(_parent(output_path), dpi=180, bbox_inches="tight")
    plt.close(fig)


def _calibration_bins(targets, probabilities, bins=15):
    """按最大置信度分箱，返回每箱的平均置信度、实际准确率与样本占比。"""
    confidence = probabilities.max(axis=1)
    correct = (probabilities.argmax(axis=1) == targets).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    mean_confidence, accuracy, share = [], [], []
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (confidence > low) & (confidence <= high)
        if not mask.any():
            continue
        mean_confidence.append(confidence[mask].mean())
        accuracy.append(correct[mask].mean())
        share.append(mask.mean())
    return np.asarray(mean_confidence), np.asarray(accuracy), np.asarray(share)


def save_calibration_diagram(
    targets,
    probabilities_before,
    probabilities_after,
    ece_before,
    ece_after,
    temperature,
    output_path,
    bins=15,
):
    """绘制可靠性曲线（标定前后）与正确/错误样本的置信度分布。"""
    configure_plot_style()
    targets = np.asarray(targets)
    probabilities_before = np.asarray(probabilities_before)
    probabilities_after = np.asarray(probabilities_after)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    axes[0].plot([0, 1], [0, 1], "--", color="gray", label="理想校准")
    for probabilities, label, color in (
        (probabilities_before, f"标定前 ECE={ece_before:.2%}", "#2b6cb0"),
        (probabilities_after, f"标定后 ECE={ece_after:.2%}", "#2f855a"),
    ):
        mean_confidence, accuracy, _ = _calibration_bins(targets, probabilities, bins)
        axes[0].plot(mean_confidence, accuracy, "o-", color=color, label=label, markersize=5)
    axes[0].set(
        title=f"可靠性曲线（温度 T={temperature:.2f}）",
        xlabel="平均置信度",
        ylabel="实际准确率",
        xlim=(0, 1),
        ylim=(0, 1),
    )
    axes[0].legend(loc="upper left")

    confidence = probabilities_before.max(axis=1)
    correct = probabilities_before.argmax(axis=1) == targets
    axes[1].hist(
        confidence[correct], bins=25, range=(0, 1), alpha=0.65, label="预测正确", color="#2b6cb0"
    )
    axes[1].hist(
        confidence[~correct], bins=25, range=(0, 1), alpha=0.65, label="预测错误", color="#c53030"
    )
    axes[1].set(title="预测置信度分布", xlabel="最大类别概率", ylabel="样本数")
    axes[1].legend(loc="upper left")

    fig.tight_layout()
    fig.savefig(_parent(output_path), dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_feature_tsne(features, targets, predictions, class_names, output_path, seed=42):
    """用 t-SNE 将全局池化特征降到二维，观察类别簇与误分类样本的位置。"""
    from sklearn.manifold import TSNE

    configure_plot_style()
    kwargs = dict(
        n_components=2,
        perplexity=30,
        init="pca",
        random_state=seed,
    )
    try:
        embedding = TSNE(learning_rate="auto", **kwargs).fit_transform(np.asarray(features))
    except (TypeError, ValueError):
        embedding = TSNE(**kwargs).fit_transform(np.asarray(features))
    fig, ax = plt.subplots(figsize=(10, 8))
    cmap = plt.get_cmap("tab10")
    for label, name in enumerate(class_names):
        mask = targets == label
        ax.scatter(
            embedding[mask, 0],
            embedding[mask, 1],
            s=8,
            color=cmap(label),
            alpha=0.55,
            label=name,
            linewidths=0,
        )
    wrong = targets != predictions
    ax.scatter(
        embedding[wrong, 0],
        embedding[wrong, 1],
        s=22,
        facecolors="none",
        edgecolors="#c53030",
        linewidths=0.7,
        label="误分类",
    )
    ax.set(title="ResNet18 微调模型测试集特征的 t-SNE 可视化", xlabel="维度 1", ylabel="维度 2")
    ax.legend(loc="best", fontsize=8, markerscale=2, ncol=2)
    fig.tight_layout()
    fig.savefig(_parent(output_path), dpi=180, bbox_inches="tight")
    plt.close(fig)
