from typing import Tuple

import torch
import torch.nn as nn

from .cnn_backbone import create_efficientnet_b4_backbone
from ..preprocessing.dct_features import get_dct_channel_count


class DualStreamImageModel(nn.Module):
    """
    Image deepfake detection model with:
        - Spatial stream: RGB face image.
        - Frequency stream: DCT-based frequency maps (converted to 3-channel).

    Fusion is done by concatenating spatial and frequency features and passing
    them through a small MLP with sigmoid output.
    """

    def __init__(self, freq_in_channels: int | None = None, pretrained: bool = True):
        super().__init__()
        if freq_in_channels is None:
            freq_in_channels = get_dct_channel_count()
        # Spatial stream (RGB)
        self.spatial_backbone, spatial_dim = create_efficientnet_b4_backbone(
            pretrained=pretrained, in_chans=3
        )

        # Frequency stream – we map frequency maps to 3 channels via a 1x1 conv
        self.freq_proj = nn.Conv2d(freq_in_channels, 3, kernel_size=1)
        self.freq_backbone, freq_dim = create_efficientnet_b4_backbone(
            pretrained=pretrained, in_chans=3
        )

        fusion_dim = spatial_dim + freq_dim
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(fusion_dim // 2, 1),
            nn.Sigmoid(),
        )

    def forward(
        self, spatial: torch.Tensor, freq: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            spatial: (B, 3, H, W) RGB images.
            freq: (B, C_freq, H, W) DCT-based frequency maps.

        Returns:
            probs: (B, 1) fake probability.
        """
        spatial_feat = self.spatial_backbone(spatial)

        freq_3ch = self.freq_proj(freq)
        freq_feat = self.freq_backbone(freq_3ch)

        fused = torch.cat([spatial_feat, freq_feat], dim=1)
        out = self.classifier(fused)
        return out

