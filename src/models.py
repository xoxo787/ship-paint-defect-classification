"""Model architecture module for Ship Paint Defect Classification.

Supports state-of-the-art vision backbones:
- ConvNeXt Family (convnext_small, convnext_base)
- Swin Transformer (swin_base_patch4_window12_384)
- EfficientNetV2 (tf_efficientnetv2_m.in21k_ft_in1k)
"""

import torch
import torch.nn as nn
import timm


class ShipPaintClassifier(nn.Module):
    """Deep Learning Classifier for Ship Paint Defects using timm backbones."""

    def __init__(
        self,
        model_name: str = "convnext_small.fb_in22k_ft_in1k_384",
        num_classes: int = 5,
        pretrained: bool = True,
        drop_rate: float = 0.3,
    ):
        super().__init__()
        self.model_name = model_name
        self.num_classes = num_classes
        
        # Create backbone with timm
        self.backbone = timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=num_classes,
            drop_rate=drop_rate,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def get_parameter_groups(self, lr_backbone: float = 5e-5, lr_head: float = 5e-4, weight_decay: float = 1e-2):
        """Separate backbone and head parameters for differential learning rates."""
        head_names = ["head", "fc", "classifier", "num_classes"]
        head_params = []
        backbone_params = []

        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if any(h in name for h in head_names):
                head_params.append(param)
            else:
                backbone_params.append(param)

        return [
            {"params": backbone_params, "lr": lr_backbone, "weight_decay": weight_decay},
            {"params": head_params, "lr": lr_head, "weight_decay": weight_decay},
        ]

