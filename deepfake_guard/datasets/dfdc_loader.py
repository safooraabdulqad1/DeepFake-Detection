from pathlib import Path
from typing import List, Tuple

import pandas as pd
import torch
from torch.utils.data import Dataset

from ..preprocessing.video_preprocessor import load_video_face_sequence
from ..utils.config import paths, video_cfg


class DFDCVideoDataset(Dataset):
    """
    Video dataset for the DFDC train_sample_videos split.

    Expects a metadata CSV with columns:
        filename, label
    where label in {FAKE, REAL} or {0, 1}. This can be adapted to the
    official DFDC metadata if needed.
    """

    def __init__(
        self,
        root: Path | None = None,
        metadata_csv: Path | None = None,
        sequence_length: int | None = None,
        fps: int | None = None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        super().__init__()
        self.root = root or paths.dfdc_root / "train_sample_videos"
        self.sequence_length = sequence_length or video_cfg.sequence_length
        self.fps = fps or video_cfg.fps
        self.device = device

        metadata_csv = metadata_csv or paths.dfdc_metadata_csv
        if not metadata_csv.exists():
            raise FileNotFoundError(
                f"DFDC metadata CSV not found at {metadata_csv}. "
                "Update paths.dfdc_metadata_csv in config.py."
            )

        df = pd.read_csv(metadata_csv)
        # Try to normalize labels
        def to_label(val):
            if isinstance(val, str):
                val_lower = val.lower()
                if val_lower == "real":
                    return 0
                if val_lower == "fake":
                    return 1
            return int(val)

        df["label"] = df["label"].apply(to_label)

        self.samples: List[Tuple[Path, int]] = []
        for _, row in df.iterrows():
            filename = row["filename"]
            label = int(row["label"])
            video_path = self.root / filename
            if video_path.exists():
                self.samples.append((video_path, label))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        video_path, label = self.samples[idx]
        rgb_frames, fft_frames, _ = load_video_face_sequence(
            str(video_path),
            sequence_length=self.sequence_length,
            fps=self.fps,
            device=self.device,
        )
        rgb_frames = (rgb_frames - 0.5) / 0.5
        label_tensor = torch.tensor(label, dtype=torch.float32)
        return rgb_frames, fft_frames, label_tensor

