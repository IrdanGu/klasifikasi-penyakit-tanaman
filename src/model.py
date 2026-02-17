"""
Model architecture — Transfer Learning dengan pretrained CNN.
"""

import torch
import torch.nn as nn
from torchvision import models

from src.config import MODEL_NAME, PRETRAINED, FREEZE_BACKBONE


def build_model(num_classes, model_name=MODEL_NAME):
    """
    Build model dengan transfer learning.
    Freeze backbone, ganti classifier head.
    """

    if model_name == "resnet50":
        weights = models.ResNet50_Weights.DEFAULT if PRETRAINED else None
        model = models.resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes),
        )

    elif model_name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.DEFAULT if PRETRAINED else None
        model = models.efficientnet_b0(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, num_classes),
        )

    elif model_name == "mobilenet_v3_small":
        weights = models.MobileNet_V3_Small_Weights.DEFAULT if PRETRAINED else None
        model = models.mobilenet_v3_small(weights=weights)
        in_features = model.classifier[0].in_features
        model.classifier = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.Hardswish(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )

    else:
        raise ValueError(f"Model '{model_name}' not supported. Use: resnet50, efficientnet_b0, mobilenet_v3_small")

    # Freeze backbone
    if FREEZE_BACKBONE:
        for param in model.parameters():
            param.requires_grad = False

        # Unfreeze classifier
        if model_name == "resnet50":
            for param in model.fc.parameters():
                param.requires_grad = True
        elif model_name == "efficientnet_b0":
            for param in model.classifier.parameters():
                param.requires_grad = True
        elif model_name == "mobilenet_v3_small":
            for param in model.classifier.parameters():
                param.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"🧠 Model: {model_name}")
    print(f"   Total params:     {total:,}")
    print(f"   Trainable params: {trainable:,}")
    print(f"   Frozen:           {total - trainable:,}")

    return model


def unfreeze_backbone(model, model_name=MODEL_NAME):
    """Unfreeze semua layer untuk fine-tuning."""
    for param in model.parameters():
        param.requires_grad = True

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"🔓 Backbone unfrozen — {trainable:,} trainable params")
    return model


if __name__ == "__main__":
    model = build_model(num_classes=38)
    print(f"\n{model}")
