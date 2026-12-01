from typing import Tuple

import torch
import torch.nn as nn

from .cnn_backbone import create_efficientnet_b4_backbone


class VideoDualStreamBiLSTMModel(nn.Module):
    """
    Video deepfake detection with CNN + BiLSTM temporal modeling.

    Pipeline:
        rgb_frames (B, T, 3, H, W), fft_frames (B, T, 1, H, W)
        -> per-frame CNN encoders (spatial + spectral)
        -> fused sequence of embeddings (B, T, D_fused)
        -> BiLSTM
        -> final hidden states pooled and fed to classifier (sigmoid).
    """

    def __init__(
        self,
        hidden_size: int = 512,
        num_layers: int = 1,
        bidirectional: bool = True,
        pretrained_backbone: bool = True,
    ):
        super().__init__()
        self.rgb_backbone, rgb_feat_dim = create_efficientnet_b4_backbone(
            pretrained=pretrained_backbone, in_chans=3
        )
        self.fft_proj = nn.Conv2d(1, 3, kernel_size=1)
        self.fft_backbone, fft_feat_dim = create_efficientnet_b4_backbone(
            pretrained=pretrained_backbone, in_chans=3
        )
        fused_feat_dim = rgb_feat_dim + fft_feat_dim

        self.lstm = nn.LSTM(
            input_size=fused_feat_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
        )

        lstm_out_dim = hidden_size * (2 if bidirectional else 1)
        self.classifier = nn.Sequential(
            nn.Linear(lstm_out_dim, lstm_out_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(lstm_out_dim // 2, 1),
            nn.Sigmoid(),
        )

    def forward(self, rgb_frames: torch.Tensor, fft_frames: torch.Tensor) -> torch.Tensor:
        """
        Args:
            rgb_frames: (B, T, 3, H, W)
            fft_frames: (B, T, 1, H, W)

        Returns:
            probs: (B, 1) fake probability.
        """
        b, t, c, h, w = rgb_frames.shape

        rgb = rgb_frames.view(b * t, c, h, w)
        rgb_feats = self.rgb_backbone(rgb)  # (B*T, D_rgb)

        fft = fft_frames.view(b * t, 1, h, w)
        fft = self.fft_proj(fft)
        fft_feats = self.fft_backbone(fft)  # (B*T, D_fft)

        fused_feats = torch.cat([rgb_feats, fft_feats], dim=1)
        d = fused_feats.shape[1]
        fused_feats = fused_feats.view(b, t, d)

        _, (h_n, _) = self.lstm(fused_feats)
        # Use last hidden state from both directions
        if self.lstm.bidirectional:
            last_forward = h_n[-2, :, :]
            last_backward = h_n[-1, :, :]
            video_feat = torch.cat([last_forward, last_backward], dim=1)
        else:
            video_feat = h_n[-1, :, :]

        out = self.classifier(video_feat)
        return out


VideoBiLSTMModel = VideoDualStreamBiLSTMModel

