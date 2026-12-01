from typing import Tuple

import torch
import torch.nn as nn
import timm


def create_efficientnet_b4_backbone(
    pretrained: bool = True, in_chans: int = 3
) -> Tuple[nn.Module, int]:
    """
    Create an EfficientNet-B4 backbone that outputs a feature vector.

    Returns:
        model: nn.Module that maps (B, C, H, W) -> (B, feat_dim)
        feat_dim: int, dimensionality of the output features
    """
    model = timm.create_model(
        "efficientnet_b4",
        pretrained=pretrained,
        in_chans=in_chans,
        num_classes=0,  # no final classifier, global pooled features
        global_pool="avg",
    )
    feat_dim = model.num_features
    return model, feat_dim

