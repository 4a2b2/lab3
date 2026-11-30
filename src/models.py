"""基础 CNN、SE 注意力、CIFAR-ResNet18 与迁移学习模型。"""

import torch
from torch import nn
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small


class SEBlock(nn.Module):
    """Squeeze-and-Excitation 通道注意力。"""

    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.gate = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.gate(self.pool(x))


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dropout=0.1, use_se=False):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.se = SEBlock(out_channels) if use_se else nn.Identity()
        self.pool = nn.MaxPool2d(2)
        self.dropout = nn.Dropout2d(dropout)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.se(x)
        return self.dropout(self.pool(x))


class SmallCNN(nn.Module):
    """适用于 32×32 CIFAR-10 图像的六卷积层分类器。"""

    def __init__(self, num_classes=10, use_se=False, dropout=0.3):
        super().__init__()
        self.features = nn.Sequential(
            ConvBlock(3, 16, dropout=0.05, use_se=use_se),
            ConvBlock(16, 32, dropout=0.10, use_se=use_se),
            ConvBlock(32, 64, dropout=0.15, use_se=use_se),
        )
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )
        self.target_layer = self.features[-1]
        self.feature_layers = list(self.features)
        self._initialize_weights()

    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, 0, 0.01)
                nn.init.zeros_(module.bias)

    def forward(self, x):
        x = self.features(x)
        x = self.global_pool(x)
        return self.classifier(x)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, 3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x):
        identity = self.shortcut(x)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return self.relu(x + identity)


class CIFARResNet18(nn.Module):
    """将首层改为 3×3、stride=1 并移除最大池化的 ResNet18。"""

    def __init__(self, num_classes=10, dropout=0.3, width=32):
        super().__init__()
        self.in_channels = width
        self.stem = nn.Sequential(
            nn.Conv2d(3, width, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(inplace=True),
        )
        self.layer1 = self._make_layer(width, 2, stride=1)
        self.layer2 = self._make_layer(width * 2, 2, stride=2)
        self.layer3 = self._make_layer(width * 4, 2, stride=2)
        self.layer4 = self._make_layer(width * 8, 2, stride=2)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(width * 8, num_classes),
        )
        self.target_layer = self.layer4
        self.feature_layers = [self.layer2, self.layer3, self.layer4]

    def _make_layer(self, out_channels, blocks, stride):
        strides = [stride] + [1] * (blocks - 1)
        layers = []
        for current_stride in strides:
            layers.append(BasicBlock(self.in_channels, out_channels, current_stride))
            self.in_channels = out_channels
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.global_pool(x)
        return self.classifier(x)


class MobileNetTransfer(nn.Module):
    """ImageNet 预训练 MobileNetV3-Small，支持分阶段微调。"""

    def __init__(self, num_classes=10, pretrained=True):
        super().__init__()
        weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = mobilenet_v3_small(weights=weights)
        in_features = self.backbone.classifier[-1].in_features
        self.backbone.classifier[-1] = nn.Linear(in_features, num_classes)
        self.features = self.backbone.features
        self.classifier = self.backbone.classifier
        self.target_layer = self.features[-1]
        self.feature_layers = [self.features[-3], self.features[-2], self.features[-1]]

    def forward(self, x):
        return self.backbone(x)

    def set_finetune_stage(self, epoch, head_epochs=1, unfreeze_tail=4):
        """先仅训练分类头，随后解冻特征提取器末端。"""
        for parameter in self.features.parameters():
            parameter.requires_grad = False
        if epoch > head_epochs:
            for module in self.features[-unfreeze_tail:]:
                for parameter in module.parameters():
                    parameter.requires_grad = True
        for parameter in self.classifier.parameters():
            parameter.requires_grad = True

    def freeze_frozen_batchnorm(self):
        """冻结层中的 BatchNorm 保持评估状态，避免运行统计量被污染。"""
        for module in self.features.modules():
            if isinstance(module, nn.modules.batchnorm._BatchNorm):
                parameters = list(module.parameters(recurse=False))
                if parameters and not any(p.requires_grad for p in parameters):
                    module.eval()


def build_model(model_name, num_classes=10, pretrained=True, dropout=0.3):
    if model_name == "small_cnn":
        return SmallCNN(num_classes=num_classes, use_se=False, dropout=dropout)
    if model_name == "small_cnn_se":
        return SmallCNN(num_classes=num_classes, use_se=True, dropout=dropout)
    if model_name == "resnet18":
        return CIFARResNet18(num_classes=num_classes, dropout=dropout)
    if model_name == "mobilenet_v3_small":
        return MobileNetTransfer(num_classes=num_classes, pretrained=pretrained)
    raise ValueError(f"未知模型: {model_name}")


def count_parameters(model):
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return {"total": total, "trainable": trainable}
