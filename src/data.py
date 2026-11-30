"""CIFAR-10 数据划分、增强与加载。"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

CLASS_NAMES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)
CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class TransformedSubset(Dataset):
    """共享原始 CIFAR 数据，并为不同子集应用独立变换。"""

    def __init__(self, dataset: datasets.CIFAR10, indices, transform):
        self.dataset = dataset
        self.indices = np.asarray(indices, dtype=np.int64)
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        index = int(self.indices[item])
        image = Image.fromarray(self.dataset.data[index])
        if self.transform is not None:
            image = self.transform(image)
        return image, int(self.dataset.targets[index])


@dataclass
class DataBundle:
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    train_dataset: Dataset
    val_dataset: Dataset
    test_dataset: Dataset
    split_indices: dict
    mean: tuple
    std: tuple
    class_names: tuple = CLASS_NAMES


def stratified_split_indices(targets, val_size=5000, seed=42):
    """按类别分层划分训练/验证索引，保证各实验使用相同样本。"""
    targets = np.asarray(targets)
    indices = np.arange(len(targets))
    train_indices, val_indices = train_test_split(
        indices,
        test_size=val_size,
        random_state=seed,
        shuffle=True,
        stratify=targets,
    )
    return np.sort(train_indices), np.sort(val_indices)


def stratified_limit(indices, targets, limit: Optional[int], seed=42):
    """在保持类别比例的前提下限制样本数，供快速验证使用。"""
    indices = np.asarray(indices, dtype=np.int64)
    if limit is None or limit >= len(indices):
        return indices.copy()
    if limit < len(CLASS_NAMES):
        raise ValueError("分层子集样本数不能少于类别数 10。")
    selected, _ = train_test_split(
        indices,
        train_size=limit,
        random_state=seed,
        shuffle=True,
        stratify=np.asarray(targets)[indices],
    )
    return np.sort(selected)


def build_transforms(augmentation="basic", image_size=32, use_imagenet_stats=False):
    """构建训练与评估变换；随机增强只用于训练集。"""
    mean, std = (IMAGENET_MEAN, IMAGENET_STD) if use_imagenet_stats else (CIFAR_MEAN, CIFAR_STD)
    resize = [transforms.Resize((image_size, image_size))] if image_size != 32 else []

    if augmentation not in {"none", "basic", "strong"}:
        raise ValueError(f"未知增强策略: {augmentation}")
    train_ops = []
    if augmentation in {"basic", "strong"}:
        train_ops.extend(
            [
                transforms.RandomCrop(32, padding=4),
                transforms.RandomHorizontalFlip(),
            ]
        )
    if augmentation == "strong":
        train_ops.append(transforms.RandAugment(num_ops=2, magnitude=9))

    train_ops.extend(resize)
    train_ops.extend([transforms.ToTensor(), transforms.Normalize(mean, std)])
    if augmentation == "strong":
        train_ops.append(
            transforms.RandomErasing(
                p=0.25,
                scale=(0.02, 0.20),
                ratio=(0.3, 3.3),
                value="random",
            )
        )

    eval_transform = transforms.Compose(
        resize
        + [
            transforms.ToTensor(),
            transforms.Normalize(mean, std),
        ]
    )
    return transforms.Compose(train_ops), eval_transform, mean, std


def _seed_worker(worker_id):
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)


def create_dataloaders(
    data_dir="data",
    augmentation="basic",
    image_size=32,
    use_imagenet_stats=False,
    batch_size=128,
    val_size=5000,
    seed=42,
    train_limit=None,
    val_limit=None,
    test_limit=None,
    num_workers=0,
    download=True,
):
    """创建训练、验证、测试加载器，测试集不参与划分或调参。"""
    data_dir = Path(data_dir)
    raw_train = datasets.CIFAR10(root=data_dir, train=True, download=download)
    raw_test = datasets.CIFAR10(root=data_dir, train=False, download=download)

    train_indices, val_indices = stratified_split_indices(raw_train.targets, val_size, seed)
    train_indices = stratified_limit(train_indices, raw_train.targets, train_limit, seed)
    val_indices = stratified_limit(val_indices, raw_train.targets, val_limit, seed + 1)
    test_indices = stratified_limit(
        np.arange(len(raw_test.targets)), raw_test.targets, test_limit, seed + 2
    )

    train_transform, eval_transform, mean, std = build_transforms(
        augmentation=augmentation,
        image_size=image_size,
        use_imagenet_stats=use_imagenet_stats,
    )
    train_dataset = TransformedSubset(raw_train, train_indices, train_transform)
    val_dataset = TransformedSubset(raw_train, val_indices, eval_transform)
    test_dataset = TransformedSubset(raw_test, test_indices, eval_transform)

    generator = torch.Generator().manual_seed(seed)
    common = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": False,
        "worker_init_fn": _seed_worker,
        "persistent_workers": num_workers > 0,
    }
    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        generator=generator,
        **common,
    )
    val_loader = DataLoader(val_dataset, shuffle=False, **common)
    test_loader = DataLoader(test_dataset, shuffle=False, **common)

    return DataBundle(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        test_dataset=test_dataset,
        split_indices={
            "train": train_indices,
            "val": val_indices,
            "test": test_indices,
        },
        mean=mean,
        std=std,
    )
