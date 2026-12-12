"""Định nghĩa mô hình ResNet18 dùng chung cho huấn luyện (train.py) và suy luận (inference ở tuần 3).

Giữ định nghĩa ở một chỗ để lúc nạp lại trọng số luôn dựng đúng kiến trúc đã train.
"""
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


def build_model(num_classes=5, head="linear", freeze="all", pretrained=True):
    """Tạo ResNet18 cho bài toán phân loại `num_classes` lớp.

    head:
        "linear" - thay lớp fc cuối bằng Linear(512 -> num_classes)  (giống ResNet18 gốc)
        "mlp"    - Dropout -> Linear(512 -> 256) -> ReLU -> Dropout -> Linear(256 -> num_classes)
    freeze:
        "all"    - đóng băng toàn bộ backbone, chỉ train phần head            (baseline)
        "layer4" - đóng băng backbone trừ khối layer4, train layer4 + head     (fine-tune)
        "none"   - train toàn bộ mạng
    pretrained:
        True để nạp trọng số ImageNet (đã tải sẵn trong Docker image).
    """
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)

    in_features = model.fc.in_features  # 512
    if head == "linear":
        model.fc = nn.Linear(in_features, num_classes)
    elif head == "mlp":
        model.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )
    else:
        raise ValueError(f"head không hợp lệ: {head}")

    if freeze not in ("all", "layer4", "none"):
        raise ValueError(f"freeze không hợp lệ: {freeze}")
    for name, param in model.named_parameters():
        if name.startswith("fc."):
            param.requires_grad = True
        elif freeze == "all":
            param.requires_grad = False
        elif freeze == "layer4":
            param.requires_grad = name.startswith("layer4.")
        else:
            param.requires_grad = True
    return model


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
