"""Build the classifier from training or checkpoint configuration."""

from torch import nn
from torchvision import models


MODEL_NAME = "resnet18"
PRETRAINED_WEIGHTS = models.ResNet18_Weights.IMAGENET1K_V1
DEFAULT_DROPOUT = 0.2


def build_model(config, num_classes, *, pretrained=True):
    model_name = config.get("model", MODEL_NAME)
    if model_name != MODEL_NAME:
        raise ValueError(f"Unsupported model: {model_name}")

    model = models.resnet18(weights=PRETRAINED_WEIGHTS if pretrained else None)
    model.fc = nn.Sequential(
        nn.Dropout(config.get("dropout", DEFAULT_DROPOUT)),
        nn.Linear(model.fc.in_features, num_classes),
    )
    return model
