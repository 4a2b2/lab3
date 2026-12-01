"""可复现训练、验证、早停、断点续训与测试评估。"""

import csv
import json
import platform
import random
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from torch import nn

from .models import MobileNetTransfer, count_parameters


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(requested="auto"):
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("请求使用 CUDA，但当前 PyTorch 未检测到可用 GPU。")
    return device


def save_json(data, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def convert(value):
        if isinstance(value, dict):
            return {key: convert(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [convert(item) for item in value]
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, (np.integer,)):
            return int(value)
        if isinstance(value, (np.floating,)):
            return float(value)
        if isinstance(value, Path):
            return str(value)
        return value

    with path.open("w", encoding="utf-8") as file:
        json.dump(convert(data), file, ensure_ascii=False, indent=2)


def save_history(history, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


@dataclass
class EarlyStopping:
    patience: int = 5
    min_delta: float = 0.0
    best_loss: float = float("inf")
    best_epoch: int = 0
    counter: int = 0
    stopped: bool = False

    def step(self, val_loss, epoch):
        improved = val_loss < self.best_loss - self.min_delta
        if improved:
            self.best_loss = float(val_loss)
            self.best_epoch = int(epoch)
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.stopped = True
        return improved

    def state_dict(self):
        return {
            "patience": self.patience,
            "min_delta": self.min_delta,
            "best_loss": self.best_loss,
            "best_epoch": self.best_epoch,
            "counter": self.counter,
            "stopped": self.stopped,
        }

    @classmethod
    def from_state_dict(cls, state):
        return cls(**state)


def _forward_training_stage(model, config, epoch):
    if isinstance(model, MobileNetTransfer):
        model.set_finetune_stage(
            epoch,
            head_epochs=config.get("head_epochs", 1),
            unfreeze_tail=config.get("unfreeze_tail", 4),
        )


def train_one_epoch(model, loader, criterion, optimizer, device, grad_clip=1.0):
    """完成一轮训练；迁移模型冻结层中的 BatchNorm 保持评估状态。"""
    model.train()
    if isinstance(model, MobileNetTransfer):
        model.freeze_frozen_batchnorm()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, targets)
        loss.backward()
        if grad_clip and grad_clip > 0:
            nn.utils.clip_grad_norm_(
                [parameter for parameter in model.parameters() if parameter.requires_grad],
                grad_clip,
            )
        optimizer.step()

        batch_size = targets.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (logits.argmax(dim=1) == targets).sum().item()
        total_samples += batch_size

    return {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
    }


@torch.no_grad()
def evaluate(model, loader, criterion, device, return_predictions=False):
    """在评估模式下计算损失与准确率，可选返回逐样本预测和概率。"""
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    all_targets = []
    all_predictions = []
    all_probabilities = []

    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)
        logits = model(images)
        loss = criterion(logits, targets)
        batch_size = targets.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (logits.argmax(dim=1) == targets).sum().item()
        total_samples += batch_size

        if return_predictions:
            all_targets.extend(targets.cpu().numpy())
            all_predictions.extend(logits.argmax(dim=1).cpu().numpy())
            all_probabilities.append(torch.softmax(logits, dim=1).cpu().numpy())

    result = {
        "loss": total_loss / total_samples,
        "accuracy": total_correct / total_samples,
    }
    if return_predictions:
        result.update(
            {
                "targets": np.asarray(all_targets, dtype=np.int64),
                "predictions": np.asarray(all_predictions, dtype=np.int64),
                "probabilities": np.concatenate(all_probabilities, axis=0),
            }
        )
    return result


def valid_training_seconds(history):
    """累加逐轮实测耗时；系统休眠等异常挂起的轮次不计入。"""
    return float(sum(row["epoch_seconds"] for row in history if row["epoch_seconds"] < 1500))


def _checkpoint(
    model,
    optimizer,
    scheduler,
    epoch,
    config,
    history,
    early_stopping,
    training_seconds,
):
    return {
        "epoch": epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "config": config,
        "history": history,
        "early_stopping": early_stopping.state_dict(),
        "training_seconds": training_seconds,
    }


def load_checkpoint(model, checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    return checkpoint


def train_model(model, loaders, config, output_dir, device, resume_path=None):
    """训练并保存完整状态；验证损失决定最佳权重和早停。"""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(config["seed"])
    model = model.to(device)
    _forward_training_stage(model, config, epoch=1)

    if isinstance(model, MobileNetTransfer):
        optimizer = torch.optim.AdamW(
            [
                {
                    "params": list(model.features.parameters()),
                    "lr": config["learning_rate"] * config.get("backbone_lr_factor", 0.1),
                },
                {
                    "params": list(model.classifier.parameters()),
                    "lr": config["learning_rate"],
                },
            ],
            weight_decay=config["weight_decay"],
        )
    else:
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=config["learning_rate"],
            weight_decay=config["weight_decay"],
        )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config["epochs"], eta_min=config.get("min_learning_rate", 1e-6)
    )
    early_stopping = EarlyStopping(
        patience=config.get("early_stopping_patience", 5),
        min_delta=config.get("early_stopping_min_delta", 0.0),
    )
    history = []
    start_epoch = 1
    previous_seconds = 0.0

    if resume_path:
        checkpoint = load_checkpoint(model, resume_path, device)
        optimizer.load_state_dict(checkpoint["optimizer_state"])
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        history = checkpoint["history"]
        early_stopping = EarlyStopping.from_state_dict(checkpoint["early_stopping"])
        start_epoch = checkpoint["epoch"] + 1
        previous_seconds = checkpoint.get("training_seconds", 0.0)
        print(f"从 {resume_path} 的第 {start_epoch} 轮继续训练", flush=True)

    config = dict(config)
    config["model_parameters"] = count_parameters(model)
    save_json(config, output_dir / "config.json")
    save_json(
        {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "numpy": np.__version__,
            "device": str(device),
            "torch_threads": torch.get_num_threads(),
            "cuda_available": torch.cuda.is_available(),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        output_dir / "environment.json",
    )

    criterion = nn.CrossEntropyLoss(label_smoothing=config.get("label_smoothing", 0.0))
    stopped_early = False

    for epoch in range(start_epoch, config["epochs"] + 1):
        _forward_training_stage(model, config, epoch)
        epoch_start = time.perf_counter()
        train_metrics = train_one_epoch(
            model,
            loaders.train_loader,
            criterion,
            optimizer,
            device,
            grad_clip=config.get("grad_clip", 1.0),
        )
        val_metrics = evaluate(model, loaders.val_loader, criterion, device)
        learning_rates = [group["lr"] for group in optimizer.param_groups]
        epoch_seconds = time.perf_counter() - epoch_start
        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "learning_rate": learning_rates[-1],
            "backbone_learning_rate": learning_rates[0],
            "epoch_seconds": epoch_seconds,
        }
        history.append(row)
        save_history(history, output_dir / "history.csv")

        improved = early_stopping.step(val_metrics["loss"], epoch)
        elapsed = previous_seconds + valid_training_seconds(history)
        payload = _checkpoint(
            model,
            optimizer,
            scheduler,
            epoch,
            config,
            history,
            early_stopping,
            elapsed,
        )
        if improved:
            torch.save(payload, output_dir / "best.pt")
        scheduler.step()
        torch.save(
            _checkpoint(
                model,
                optimizer,
                scheduler,
                epoch,
                config,
                history,
                early_stopping,
                elapsed,
            ),
            output_dir / "last.pt",
        )
        print(
            f"Epoch {epoch:03d}/{config['epochs']} | "
            f"train loss {train_metrics['loss']:.4f}, acc {train_metrics['accuracy']:.2%} | "
            f"val loss {val_metrics['loss']:.4f}, acc {val_metrics['accuracy']:.2%} | "
            f"lr {learning_rates[-1]:.2e} | {epoch_seconds:.1f}s"
            + (" | best" if improved else ""),
            flush=True,
        )
        if early_stopping.stopped:
            stopped_early = True
            print(f"验证损失连续 {early_stopping.patience} 轮未改善，触发早停。", flush=True)
            break

    best_checkpoint = output_dir / "best.pt"
    if not best_checkpoint.exists():
        raise RuntimeError("训练结束但未生成 best.pt。")
    best = load_checkpoint(model, best_checkpoint, device)
    total_seconds = previous_seconds + valid_training_seconds(history)
    summary = {
        "best_epoch": best["epoch"],
        "best_val_loss": best["history"][-1]["val_loss"],
        "best_val_accuracy": best["history"][-1]["val_accuracy"],
        "epochs_ran": len(history),
        "training_seconds": total_seconds,
        "early_stopped": stopped_early,
        "best_checkpoint": str(best_checkpoint),
    }
    save_json(summary, output_dir / "training_summary.json")
    return model, history, summary


@torch.no_grad()
def evaluate_tta(model, loader, device):
    """测试时增强：对原图与水平翻转图的概率取平均后预测。"""
    model.eval()
    all_targets, all_predictions, all_probabilities = [], [], []
    for images, targets in loader:
        images = images.to(device)
        probabilities = (
            torch.softmax(model(images), dim=1)
            + torch.softmax(model(torch.flip(images, dims=[3])), dim=1)
        ) / 2
        all_targets.extend(targets.cpu().numpy())
        all_predictions.extend(probabilities.argmax(dim=1).cpu().numpy())
        all_probabilities.append(probabilities.cpu().numpy())
    return {
        "targets": np.asarray(all_targets, dtype=np.int64),
        "predictions": np.asarray(all_predictions, dtype=np.int64),
        "probabilities": np.concatenate(all_probabilities, axis=0),
    }


@torch.no_grad()
def evaluate_tta_multiview(model, loader, device):
    """多视图 TTA：原图、水平翻转与两个平移视图的概率平均。"""
    model.eval()
    all_targets, all_predictions = [], []
    for images, targets in loader:
        images = images.to(device)
        size = images.shape[-1]
        pad = max(2, size // 8)
        shifted = F.pad(images, (pad, pad, pad, pad), mode="reflect")
        views = [
            images,
            torch.flip(images, dims=[3]),
            shifted[:, :, 1 : 1 + size, 1 : 1 + size],
            shifted[:, :, pad - 1 : pad - 1 + size, pad - 1 : pad - 1 + size],
        ]
        probabilities = sum(torch.softmax(model(view), dim=1) for view in views) / len(views)
        all_targets.extend(targets.cpu().numpy())
        all_predictions.extend(probabilities.argmax(dim=1).cpu().numpy())
    return {
        "targets": np.asarray(all_targets, dtype=np.int64),
        "predictions": np.asarray(all_predictions, dtype=np.int64),
    }


@torch.no_grad()
def extract_logits(model, loader, device):
    """收集整个数据集的 logits 与真实标签，供温度标定等后处理使用。"""
    model.eval()
    logits_list, target_list = [], []
    for images, targets in loader:
        logits_list.append(model(images.to(device)).detach().cpu())
        target_list.append(targets)
    return torch.cat(logits_list).numpy(), torch.cat(target_list).numpy()


def expected_calibration_error(targets, probabilities, bins=15):
    """按最大置信度分箱计算期望校准误差（ECE）。"""
    targets = np.asarray(targets)
    probabilities = np.asarray(probabilities)
    confidence = probabilities.max(axis=1)
    predictions = probabilities.argmax(axis=1)
    correct = (predictions == targets).astype(np.float64)
    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        mask = (confidence > low) & (confidence <= high)
        if not mask.any():
            continue
        ece += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(ece)


def fit_temperature(logits, targets, candidates=None):
    """在验证集上网格搜索温度 T，使负对数似然最小。"""
    logits = torch.as_tensor(logits, dtype=torch.float32)
    targets = torch.as_tensor(targets, dtype=torch.long)
    if candidates is None:
        candidates = np.arange(0.5, 3.01, 0.01)
    best_temperature, best_loss = 1.0, float("inf")
    for temperature in candidates:
        loss = F.cross_entropy(logits / float(temperature), targets).item()
        if loss < best_loss:
            best_loss, best_temperature = loss, float(temperature)
    return best_temperature, best_loss


@torch.no_grad()
def extract_features(model, loader, device):
    """提取全局池化后的特征向量，用于 t-SNE 特征空间可视化。"""
    model.eval()
    captured = []

    def hook(_module, _inputs, output):
        captured.append(output.flatten(1).detach().cpu())

    target_layer = getattr(model, "global_pool", None)
    if target_layer is None:
        raise AttributeError("当前模型没有 global_pool 层，无法提取特征向量。")
    handle = target_layer.register_forward_hook(hook)
    features, targets, predictions = [], [], []
    try:
        for images, labels in loader:
            captured.clear()
            logits = model(images.to(device))
            features.append(captured[-1])
            targets.append(labels)
            predictions.append(logits.argmax(dim=1).cpu())
    finally:
        handle.remove()
    return (
        torch.cat(features).numpy(),
        torch.cat(targets).numpy(),
        torch.cat(predictions).numpy(),
    )


def compute_classification_metrics(targets, predictions):
    targets = np.asarray(targets)
    predictions = np.asarray(predictions)
    precision, recall, f1, support = precision_recall_fscore_support(
        targets, predictions, labels=np.arange(10), zero_division=0
    )
    macro_precision, macro_recall, macro_f1, _ = precision_recall_fscore_support(
        targets, predictions, average="macro", zero_division=0
    )
    return {
        "test_accuracy": float((targets == predictions).mean()),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "per_class": {
            str(label): {
                "precision": float(precision[label]),
                "recall": float(recall[label]),
                "f1": float(f1[label]),
                "support": int(support[label]),
            }
            for label in range(10)
        },
        "confusion_matrix": confusion_matrix(targets, predictions, labels=np.arange(10)).tolist(),
    }


def save_predictions(path, indices, targets, predictions, probabilities, class_names):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    confidence = probabilities.max(axis=1)
    fieldnames = ["row", "dataset_index", "target", "prediction", "confidence", "correct"] + [
        f"probability_{name}" for name in class_names
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row, (index, target, prediction) in enumerate(zip(indices, targets, predictions)):
            record = {
                "row": row,
                "dataset_index": int(index),
                "target": class_names[int(target)],
                "prediction": class_names[int(prediction)],
                "confidence": float(confidence[row]),
                "correct": bool(target == prediction),
            }
            record.update(
                {
                    f"probability_{name}": float(probabilities[row, label])
                    for label, name in enumerate(class_names)
                }
            )
            writer.writerow(record)
