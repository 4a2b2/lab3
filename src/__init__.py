"""CIFAR-10 图像分类实验包。"""

import os

# 当前 Windows 环境同时加载多个 OpenMP 运行库时，需要在导入 PyTorch 前设置。
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
