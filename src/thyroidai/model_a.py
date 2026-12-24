"""Model A: Sıfırdan eğitilen özel PyTorch CNN mimarisi."""

from collections import OrderedDict

import torch
from torch import nn


class ConvBlock(nn.Module):
    """Conv2d(3x3, padding=1, bias=False) -> BatchNorm2d -> ReLU -> MaxPool2d(2)."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3):
        super().__init__()
        padding = kernel_size // 2
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ThyroidCustomCNN(nn.Module):
    """Tiroid B-mode ultrason görüntüleri için rastgele başlangıçlı özel CNN."""

    def __init__(
        self,
        channels: list[int] | tuple[int, ...],
        dropout: float = 0.3,
        in_channels: int = 3,
        num_classes: int = 2,
        kernel_size: int = 3,
    ):
        super().__init__()
        if not channels:
            raise ValueError("Kanal dizisi boş olamaz.")
        self.channels = list(channels)
        self.dropout_p = float(dropout)
        self.in_channels = int(in_channels)
        self.num_classes = int(num_classes)
        self.kernel_size = int(kernel_size)

        blocks = OrderedDict()
        prev = self.in_channels
        for idx, out_ch in enumerate(self.channels, start=1):
            blocks[f"block{idx}"] = ConvBlock(prev, int(out_ch), kernel_size=self.kernel_size)
            prev = int(out_ch)
        self.features = nn.Sequential(blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(p=self.dropout_p)
        self.classifier = nn.Linear(prev, self.num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        x = self.flatten(x)
        x = self.dropout(x)
        return self.classifier(x)


def build_model(
    channels: list[int] | tuple[int, ...],
    dropout: float = 0.3,
    in_channels: int = 3,
    num_classes: int = 2,
    kernel_size: int = 3,
    state_dict: dict | None = None,
) -> ThyroidCustomCNN:
    model = ThyroidCustomCNN(
        channels=channels,
        dropout=dropout,
        in_channels=in_channels,
        num_classes=num_classes,
        kernel_size=kernel_size,
    )
    if state_dict is not None:
        model.load_state_dict(state_dict)
    return model


def summarize_architecture(model: ThyroidCustomCNN, input_size: int = 224) -> dict:
    """Her blok/katman çıkış şeklini ve eğitilebilir/toplam parametre sayısını ölçer."""
    was_training = model.training
    device = next(model.parameters()).device
    model.eval()
    layers = []
    with torch.no_grad():
        x = torch.zeros(1, model.in_channels, input_size, input_size, device=device)
        for name, block in model.features.named_children():
            x = block(x)
            total = sum(p.numel() for p in block.parameters())
            trainable = sum(p.numel() for p in block.parameters() if p.requires_grad)
            layers.append({
                "name": name,
                "output_shape": list(x.shape),
                "total_parameters": total,
                "trainable_parameters": trainable,
            })

        for name, module in (
            ("adaptive_avg_pool", model.pool),
            ("flatten", model.flatten),
            ("dropout", model.dropout),
            ("classifier", model.classifier),
        ):
            x = module(x)
            total = sum(p.numel() for p in module.parameters())
            trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
            layers.append({
                "name": name,
                "output_shape": list(x.shape),
                "total_parameters": total,
                "trainable_parameters": trainable,
            })

    model.train(was_training)
    return {
        "input_shape": [1, model.in_channels, input_size, input_size],
        "channels": list(model.channels),
        "dropout": model.dropout_p,
        "layers": layers,
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
    }
