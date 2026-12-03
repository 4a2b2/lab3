"""CIFAR-10 图像分类作业的统一命令行入口。"""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.analysis import (
    plot_experiment_comparison,
    plot_history,
    plot_confusion_matrices,
    save_augmentation_examples,
    save_calibration_diagram,
    save_error_gallery,
    save_feature_maps,
    save_feature_tsne,
    save_gradcam_comparison,
)
from src.data import CLASS_NAMES, build_transforms, create_dataloaders
from src.engine import (
    compute_classification_metrics,
    evaluate,
    evaluate_tta,
    evaluate_tta_multiview,
    expected_calibration_error,
    extract_features,
    extract_logits,
    fit_temperature,
    load_checkpoint,
    resolve_device,
    save_json,
    save_predictions,
    set_seed,
    train_model,
)
from src.models import build_model

BASE_CONFIG = {
    "seed": 42,
    "val_size": 5000,
    "batch_size": 128,
    "epochs": 12,
    "learning_rate": 1e-3,
    "min_learning_rate": 1e-6,
    "weight_decay": 5e-4,
    "label_smoothing": 0.0,
    "dropout": 0.3,
    "early_stopping_patience": 5,
    "early_stopping_min_delta": 1e-4,
    "grad_clip": 1.0,
    "image_size": 32,
    "use_imagenet_stats": False,
    "pretrained": False,
    "train_limit": None,
    "val_limit": None,
    "test_limit": None,
}

EXPERIMENTS = {
    "cnn_no_aug": {
        "model_name": "small_cnn",
        "augmentation": "none",
        "description": "基础 CNN，无数据增强",
    },
    "cnn_basic_aug": {
        "model_name": "small_cnn",
        "augmentation": "basic",
        "description": "基础 CNN，随机裁剪与水平翻转",
    },
    "cnn_strong_aug": {
        "model_name": "small_cnn",
        "augmentation": "strong",
        "description": "基础 CNN，RandAugment 与 RandomErasing 强增强",
    },
    "cnn_se": {
        "model_name": "small_cnn_se",
        "augmentation": "basic",
        "description": "加入 SE 通道注意力的 CNN",
    },
    "cnn_se_label_smoothing": {
        "model_name": "small_cnn_se",
        "augmentation": "basic",
        "label_smoothing": 0.1,
        "description": "SE-CNN 与标签平滑损失",
    },
    "resnet18": {
        "model_name": "resnet18",
        "augmentation": "basic",
        "epochs": 12,
        "early_stopping_patience": 3,
        "description": "基础宽度 32 的轻量 CIFAR-ResNet18 架构",
    },
    "resnet18_ft": {
        "model_name": "resnet18",
        "augmentation": "basic",
        "epochs": 4,
        "learning_rate": 3e-4,
        "min_learning_rate": 1e-6,
        "early_stopping_patience": 2,
        "init_weights": "artifacts/formal/resnet18/best.pt",
        "description": "ResNet18 最佳权重的低学习率微调（配合测试时增强）",
    },
    "resnet18_v2": {
        "model_name": "resnet18",
        "augmentation": "basic",
        "epochs": 30,
        "learning_rate": 1e-3,
        "early_stopping_patience": 8,
        "label_smoothing": 0.1,
        "description": "ResNet18 v2：label_smoothing=0.1 + 30 epochs 充分训练",
    },
    "resnet18_ft_v2": {
        "model_name": "resnet18",
        "augmentation": "basic",
        "epochs": 8,
        "learning_rate": 3e-4,
        "min_learning_rate": 1e-6,
        "early_stopping_patience": 4,
        "label_smoothing": 0.1,
        "init_weights": "artifacts/formal/resnet18_v2/best.pt",
        "description": "ResNet18 v2 最佳权重的低学习率微调 + label_smoothing",
    },
    "mobilenet_pretrained": {
        "model_name": "mobilenet_v3_small",
        "augmentation": "basic",
        "pretrained": True,
        "image_size": 64,
        "use_imagenet_stats": True,
        "epochs": 10,
        "early_stopping_patience": 3,
        "learning_rate": 1e-3,
        "backbone_lr_factor": 0.1,
        "head_epochs": 1,
        "unfreeze_tail": 4,
        "description": "ImageNet 预训练 MobileNetV3-Small 分阶段微调",
    },
}


def experiment_config(name, mode, epochs=None, batch_size=None):
    if name not in EXPERIMENTS:
        raise KeyError(f"未知实验: {name}")
    config = dict(BASE_CONFIG)
    config.update(EXPERIMENTS[name])
    config.update({"name": name, "mode": mode})
    if mode == "smoke":
        config.update(
            {
                "epochs": 1,
                "batch_size": 64,
                "train_limit": 512,
                "val_limit": 256,
                "test_limit": 256,
                "early_stopping_patience": 2,
            }
        )
    elif mode == "pilot":
        config.update(
            {
                "epochs": 3,
                "train_limit": 5000,
                "val_limit": 1000,
                "test_limit": 1000,
                "early_stopping_patience": 3,
            }
        )
    elif mode != "formal":
        raise ValueError(f"未知运行模式: {mode}")
    if epochs is not None:
        config["epochs"] = epochs
    if batch_size is not None:
        config["batch_size"] = batch_size
    return config


def selected_experiments(name):
    return list(EXPERIMENTS) if name == "all" else [name]


def make_data(config, data_dir, num_workers=0, download=True):
    return create_dataloaders(
        data_dir=data_dir,
        augmentation=config["augmentation"],
        image_size=config["image_size"],
        use_imagenet_stats=config["use_imagenet_stats"],
        batch_size=config["batch_size"],
        val_size=config["val_size"],
        seed=config["seed"],
        train_limit=config["train_limit"],
        val_limit=config["val_limit"],
        test_limit=config["test_limit"],
        num_workers=num_workers,
        download=download,
    )


def train_experiment(name, args, device):
    config = experiment_config(name, args.mode, args.epochs, args.batch_size)
    output_dir = Path(args.output_root) / args.mode / name
    output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(config["seed"])
    print(f"\n===== {name}: {config['description']} =====", flush=True)
    loaders = make_data(config, args.data_dir, args.num_workers, not args.no_download)
    np.savez_compressed(output_dir / "split_indices.npz", **loaders.split_indices)
    model = build_model(
        config["model_name"],
        pretrained=config["pretrained"],
        dropout=config["dropout"],
    )
    resume_path = output_dir / "last.pt" if args.resume else None
    if args.resume and not resume_path.exists():
        raise FileNotFoundError(f"无法续训，文件不存在: {resume_path}")
    init_weights = config.get("init_weights")
    if init_weights and not args.resume:
        load_checkpoint(model, init_weights, device)
        print(f"从 {init_weights} 载入权重开始微调", flush=True)
    model, _, summary = train_model(
        model,
        loaders,
        config,
        output_dir,
        device,
        resume_path=resume_path,
    )
    evaluate_experiment(name, args, device, loaders=loaders, model=model)
    return summary


def evaluate_experiment(name, args, device, loaders=None, model=None):
    """在完整测试集上评估最佳权重，并保存指标、预测、混淆矩阵与误差图。"""
    output_dir = Path(args.output_root) / args.mode / name
    with (output_dir / "config.json").open(encoding="utf-8") as file:
        config = json.load(file)
    if loaders is None:
        loaders = make_data(config, args.data_dir, args.num_workers, not args.no_download)
    if model is None:
        model = build_model(
            config["model_name"],
            pretrained=False,
            dropout=config["dropout"],
        )
        load_checkpoint(model, output_dir / "best.pt", device)
    model = model.to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=config.get("label_smoothing", 0.0))
    result = evaluate(model, loaders.test_loader, criterion, device, return_predictions=True)
    with (output_dir / "training_summary.json").open(encoding="utf-8") as file:
        training_summary = json.load(file)
    metrics = compute_classification_metrics(result["targets"], result["predictions"])
    tta = evaluate_tta(model, loaders.test_loader, device)
    tta_metrics = compute_classification_metrics(tta["targets"], tta["predictions"])
    metrics.update(
        {
            "experiment": name,
            "description": config["description"],
            "model_name": config["model_name"],
            "mode": config["mode"],
            "test_loss": result["loss"],
            "test_samples": len(result["targets"]),
            "tta_test_accuracy": tta_metrics["test_accuracy"],
            "tta_macro_f1": tta_metrics["macro_f1"],
            "tta_per_class": tta_metrics["per_class"],
            **training_summary,
        }
    )
    save_json(metrics, output_dir / "metrics.json")
    save_predictions(
        output_dir / "predictions.csv",
        loaders.split_indices["test"],
        result["targets"],
        result["predictions"],
        result["probabilities"],
        CLASS_NAMES,
    )
    plot_history(pd.read_csv(output_dir / "history.csv"), output_dir / "training_curves.png", title=name)
    plot_confusion_matrices(
        result["targets"],
        result["predictions"],
        CLASS_NAMES,
        output_dir / "evaluation",
    )
    save_error_gallery(
        loaders.test_dataset,
        result["targets"],
        result["predictions"],
        result["probabilities"],
        CLASS_NAMES,
        loaders.mean,
        loaders.std,
        output_dir / "misclassified_high_confidence.png",
        max_items=20,
    )
    save_error_gallery(
        loaders.test_dataset,
        result["targets"],
        result["predictions"],
        result["probabilities"],
        CLASS_NAMES,
        loaders.mean,
        loaders.std,
        output_dir / "misclassified_pairs.png",
        max_items=20,
        pairs=True,
    )
    print(
        f"{name} | best epoch {metrics['best_epoch']} | "
        f"val {metrics['best_val_accuracy']:.2%} | test {metrics['test_accuracy']:.2%}",
        flush=True,
    )
    np.savez_compressed(
        output_dir / "test_outputs.npz",
        targets=result["targets"],
        predictions=result["predictions"],
        probabilities=result["probabilities"],
        indices=loaders.split_indices["test"],
    )
    return metrics


def summarize(args):
    mode_dir = Path(args.output_root) / args.mode
    records = []
    for name in EXPERIMENTS:
        metrics_path = mode_dir / name / "metrics.json"
        if not metrics_path.exists():
            continue
        with metrics_path.open(encoding="utf-8") as file:
            metrics = json.load(file)
        seconds = metrics["training_seconds"]
        records.append(
            {
                "name": name,
                "description": metrics["description"],
                "best_epoch": metrics["best_epoch"],
                "epochs_ran": metrics["epochs_ran"],
                "training_seconds": seconds,
                "seconds_per_epoch": seconds / max(metrics["epochs_ran"], 1),
                "early_stopped": metrics["early_stopped"],
                "best_val_accuracy": metrics["best_val_accuracy"],
                "test_accuracy": metrics["test_accuracy"],
                "tta_test_accuracy": metrics.get("tta_test_accuracy"),
                "macro_f1": metrics["macro_f1"],
            }
        )
    if not records:
        raise RuntimeError(f"{mode_dir} 下没有可汇总的 metrics.json。")
    frame = pd.DataFrame(records)
    frame.to_csv(mode_dir / "comparison.csv", index=False, encoding="utf-8-sig")
    save_json(records, mode_dir / "summary.json")
    plot_experiment_comparison(records, mode_dir / "model_comparison.png")
    print("\n" + frame.to_string(index=False, float_format=lambda value: f"{value:.4f}"), flush=True)
    return records


def visualize(args, device):
    """生成跨模型 Grad-CAM、SE 特征图与数据增强示例。"""
    mode_dir = Path(args.output_root) / args.mode
    names = ("cnn_basic_aug", "cnn_se")
    models = []
    se_bundle = None
    for name in names:
        output_dir = mode_dir / name
        with (output_dir / "config.json").open(encoding="utf-8") as file:
            config = json.load(file)
        bundle = make_data(config, args.data_dir, args.num_workers, not args.no_download)
        model = build_model(config["model_name"], pretrained=False, dropout=config["dropout"])
        load_checkpoint(model, output_dir / "best.pt", device)
        model = model.to(device)
        label = "CNN" if name == "cnn_basic_aug" else "CNN + SE"
        models.append((label, model, model.target_layer))
        if name == "cnn_se":
            se_bundle = bundle

    predictions = pd.read_csv(mode_dir / "cnn_se" / "predictions.csv")
    incorrect = predictions.loc[~predictions["correct"]].sort_values("confidence", ascending=False)
    correct = predictions.loc[predictions["correct"]].sort_values("confidence", ascending=False)
    positions = incorrect.head(3).index.tolist() + correct.head(3).index.tolist()
    if not positions:
        positions = list(range(min(6, len(se_bundle.test_dataset))))
    save_gradcam_comparison(
        models,
        se_bundle.test_dataset,
        positions,
        CLASS_NAMES,
        se_bundle.mean,
        se_bundle.std,
        mode_dir / "interpretability" / "gradcam_comparison.png",
        device,
    )
    image, _ = se_bundle.test_dataset[positions[0]]
    se_model = models[1][1]
    save_feature_maps(
        se_model,
        se_model.feature_layers,
        image,
        mode_dir / "interpretability" / "feature_maps.png",
        device,
    )

    raw_image = se_bundle.test_dataset.dataset.data[
        int(se_bundle.split_indices["test"][positions[0]])
    ]
    transforms_with_names = []
    for augmentation, label in (("none", "无增强"), ("basic", "基础增强"), ("strong", "强增强")):
        transform, _, _, _ = build_transforms(augmentation=augmentation)
        transforms_with_names.append((label, transform))
    save_augmentation_examples(
        raw_image,
        transforms_with_names,
        se_bundle.mean,
        se_bundle.std,
        mode_dir / "augmentation_examples.png",
    )
    print(f"可解释性与增强示例已保存到 {mode_dir}", flush=True)


def analyze(args, device):
    """温度标定、多视图 TTA 与特征空间可视化（仅推理，不参与选模）。"""
    mode_dir = Path(args.output_root) / args.mode
    name = "resnet18_ft_v2" if args.experiment == "all" else args.experiment
    output_dir = mode_dir / name
    if not (output_dir / "best.pt").exists():
        raise FileNotFoundError(f"缺少 {output_dir / 'best.pt'}，请先训练或评估该实验。")
    with (output_dir / "config.json").open(encoding="utf-8") as file:
        config = json.load(file)
    loaders = make_data(config, args.data_dir, args.num_workers, not args.no_download)
    model = build_model(config["model_name"], pretrained=False, dropout=config["dropout"])
    load_checkpoint(model, output_dir / "best.pt", device)
    model = model.to(device)
    print(f"\n===== 高级分析: {name}（温度标定 / 多视图 TTA / t-SNE）=====", flush=True)

    val_logits, val_targets = extract_logits(model, loaders.val_loader, device)
    test_logits, test_targets = extract_logits(model, loaders.test_loader, device)
    temperature, val_nll = fit_temperature(val_logits, val_targets)

    def to_probabilities(logits, scale=1.0):
        logits = torch.as_tensor(logits, dtype=torch.float32)
        return torch.softmax(logits / scale, dim=1).numpy()

    val_before = to_probabilities(val_logits)
    val_after = to_probabilities(val_logits, temperature)
    test_before = to_probabilities(test_logits)
    test_after = to_probabilities(test_logits, temperature)

    tta_two = evaluate_tta(model, loaders.test_loader, device)
    tta_four = evaluate_tta_multiview(model, loaders.test_loader, device)
    tta_two_accuracy = float((tta_two["targets"] == tta_two["predictions"]).mean())
    tta_four_accuracy = float((tta_four["targets"] == tta_four["predictions"]).mean())

    features, feature_targets, feature_predictions = extract_features(
        model, loaders.test_loader, device
    )
    rng = np.random.default_rng(config["seed"])
    selected = np.concatenate(
        [
            rng.choice(
                np.flatnonzero(feature_targets == label),
                min(400, int((feature_targets == label).sum())),
                replace=False,
            )
            for label in range(10)
        ]
    )
    interpret_dir = mode_dir / "interpretability"
    save_feature_tsne(
        features[selected],
        feature_targets[selected],
        feature_predictions[selected],
        CLASS_NAMES,
        interpret_dir / "feature_tsne.png",
    )
    save_calibration_diagram(
        test_targets,
        test_before,
        test_after,
        expected_calibration_error(test_targets, test_before),
        expected_calibration_error(test_targets, test_after),
        temperature,
        interpret_dir / "calibration.png",
    )

    report = {
        "experiment": name,
        "temperature": temperature,
        "val_nll_after_temperature": float(val_nll),
        "val_ece_before": expected_calibration_error(val_targets, val_before),
        "val_ece_after": expected_calibration_error(val_targets, val_after),
        "test_ece_before": expected_calibration_error(test_targets, test_before),
        "test_ece_after": expected_calibration_error(test_targets, test_after),
        "test_accuracy_from_logits": float((test_before.argmax(axis=1) == test_targets).mean()),
        "tta_2view_accuracy": tta_two_accuracy,
        "tta_4view_accuracy": tta_four_accuracy,
        "tsne_samples": int(len(selected)),
        "tsne_feature_dim": int(features.shape[1]),
    }
    save_json(report, interpret_dir / "advanced_analysis.json")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return report


def build_parser():
    parser = argparse.ArgumentParser(description="CIFAR-10 CNN 分类、对比实验与可解释性分析")
    parser.add_argument(
        "command", choices=["train", "evaluate", "visualize", "analyze", "summarize", "all"]
    )
    parser.add_argument("--experiment", default="all", choices=["all", *EXPERIMENTS])
    parser.add_argument("--mode", default="formal", choices=["smoke", "pilot", "formal"])
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-root", default="artifacts")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-download", action="store_true")
    return parser


def main():
    args = build_parser().parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(max(1, min(2, args.threads)))
    device = resolve_device(args.device)
    print(f"运行设备: {device}; PyTorch 线程: {args.threads}", flush=True)

    if args.command == "train":
        for name in selected_experiments(args.experiment):
            train_experiment(name, args, device)
        if args.experiment == "all":
            summarize(args)
    elif args.command == "evaluate":
        for name in selected_experiments(args.experiment):
            evaluate_experiment(name, args, device)
        if args.experiment == "all":
            summarize(args)
    elif args.command == "visualize":
        visualize(args, device)
    elif args.command == "analyze":
        analyze(args, device)
    elif args.command == "summarize":
        summarize(args)
    elif args.command == "all":
        for name in selected_experiments(args.experiment):
            train_experiment(name, args, device)
        summarize(args)
        visualize(args, device)
        if args.experiment == "all":
            analyze(args, device)


if __name__ == "__main__":
    main()
