from pathlib import Path
from typing import List, Tuple

import pandas as pd
import torch
import torchaudio.functional as AF
from torch.utils.data import Dataset

from ..utils.audio_io import load_audio_file
from ..utils.config import audio_cfg, paths


class AudioDeepfakeDataset(Dataset):
    """
    CSV format:
      path,label
    where label is 0/1 or REAL/FAKE.
    """

    def __init__(
        self,
        root: Path | None = None,
        metadata_csv: Path | None = None,
        sample_rate: int | None = None,
        clip_seconds: float | None = None,
        codec_aug_prob: float | None = None,
    ):
        super().__init__()
        self.root = root or paths.audio_root
        self.sample_rate = sample_rate or audio_cfg.sample_rate
        self.clip_seconds = clip_seconds or audio_cfg.clip_seconds
        self.codec_aug_prob = codec_aug_prob if codec_aug_prob is not None else audio_cfg.codec_aug_prob
        self.clip_num_samples = int(self.sample_rate * self.clip_seconds)

        metadata_csv = metadata_csv or paths.audio_metadata_csv
        if not metadata_csv.exists():
            raise FileNotFoundError(
                f"Audio metadata CSV not found at {metadata_csv}. "
                "Expected columns: path,label."
            )

        df = pd.read_csv(metadata_csv)
        if "path" not in df.columns or "label" not in df.columns:
            raise ValueError("Audio metadata CSV must contain 'path' and 'label' columns.")

        self.samples: List[Tuple[Path, int]] = []
        for _, row in df.iterrows():
            label = self._normalize_label(row["label"])
            wav_path = self.root / str(row["path"])
            if wav_path.exists():
                self.samples.append((wav_path, label))

    def _normalize_label(self, label) -> int:
        if isinstance(label, str):
            l = label.strip().lower()
            if l == "real":
                return 0
            if l == "fake":
                return 1
        return int(label)

    def __len__(self) -> int:
        return len(self.samples)

    def _match_length(self, wav: torch.Tensor) -> torch.Tensor:
        if wav.shape[-1] >= self.clip_num_samples:
            return wav[..., : self.clip_num_samples]
        pad = self.clip_num_samples - wav.shape[-1]
        return torch.nn.functional.pad(wav, (0, pad))

    def _codec_augment(self, wav: torch.Tensor) -> torch.Tensor:
        if torch.rand(1).item() > self.codec_aug_prob:
            return wav
        # Lightweight codec-robust surrogate: companding + low-pass.
        wav = AF.mu_law_encoding(wav.clamp(-1.0, 1.0), quantization_channels=256).float()
        wav = AF.mu_law_decoding(wav.long(), quantization_channels=256)
        wav = AF.lowpass_biquad(wav, self.sample_rate, cutoff_freq=3400.0)
        return wav

    def __getitem__(self, idx: int):
        wav_path, label = self.samples[idx]
        wav, sr = load_audio_file(wav_path)
        wav = wav.mean(dim=0, keepdim=True)
        if sr != self.sample_rate:
            wav = AF.resample(wav, sr, self.sample_rate)
        wav = self._match_length(wav)
        wav = self._codec_augment(wav)
        label_tensor = torch.tensor(label, dtype=torch.float32)
        return wav.squeeze(0), label_tensor
