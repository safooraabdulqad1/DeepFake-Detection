import torch
import torch.nn as nn
import torchaudio
from transformers import Wav2Vec2Model

from ..utils.config import audio_cfg


class AudioDanetAtpModel(nn.Module):
    """
    DANet-ATP style approximation:
      - XLS-R frontend (wav2vec2-xls-r)
      - Conformer temporal encoder
      - Attention temporal pooling (ATP)
      - Auxiliary codec discriminator head
    """

    def __init__(self, freeze_xlsr: bool = False):
        super().__init__()
        self.xlsr = Wav2Vec2Model.from_pretrained(audio_cfg.xlsr_model_name)
        if freeze_xlsr:
            for p in self.xlsr.parameters():
                p.requires_grad = False

        xlsr_dim = self.xlsr.config.hidden_size
        self.proj = nn.Linear(xlsr_dim, audio_cfg.conformer_dim)
        self.conformer = torchaudio.models.Conformer(
            input_dim=audio_cfg.conformer_dim,
            num_heads=audio_cfg.conformer_heads,
            ffn_dim=audio_cfg.conformer_dim * 4,
            num_layers=audio_cfg.conformer_layers,
            depthwise_conv_kernel_size=31,
        )

        self.atp_score = nn.Linear(audio_cfg.conformer_dim, 1)
        self.classifier = nn.Sequential(
            nn.Linear(audio_cfg.conformer_dim, audio_cfg.conformer_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(audio_cfg.conformer_dim // 2, 1),
            nn.Sigmoid(),
        )
        self.codec_discriminator = nn.Sequential(
            nn.Linear(audio_cfg.conformer_dim, audio_cfg.conformer_dim // 2),
            nn.ReLU(inplace=True),
            nn.Linear(audio_cfg.conformer_dim // 2, 2),
        )

    def forward(self, wav: torch.Tensor):
        """
        Args:
            wav: (B, T) float audio waveform.
        Returns:
            prob_fake: (B, 1)
            codec_logits: (B, 2)
        """
        x = self.xlsr(input_values=wav).last_hidden_state  # (B, T', H)
        x = self.proj(x)  # (B, T', D)

        lengths = torch.full(
            (x.size(0),),
            x.size(1),
            dtype=torch.long,
            device=x.device,
        )
        x, _ = self.conformer(x, lengths)  # (B, T', D)

        attn = torch.softmax(self.atp_score(x).squeeze(-1), dim=1)  # (B, T')
        pooled = torch.sum(x * attn.unsqueeze(-1), dim=1)  # (B, D)

        prob_fake = self.classifier(pooled)
        codec_logits = self.codec_discriminator(pooled)
        return prob_fake, codec_logits
