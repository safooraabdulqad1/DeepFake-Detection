from pathlib import Path
from typing import List, Tuple

import torch
from torch.utils.data import Dataset

from ..preprocessing.video_preprocessor import load_video_face_sequence
from ..utils.config import paths, video_cfg


CELEB_LABELS = {
    "Celeb-real": 0,  # REAL
    "Youtube-real": 0,
    "Celeb-synthesis": 1,  # FAKE
}


class CelebVideoDataset(Dataset):
    """
    Video dataset for the Celeb deepfake corpus.

    Expects the following directory structure:
        celeb_root/
            Celeb-real/
            Celeb-synthesis/
            Youtube-real/

    Each subdirectory contains video files (e.g. .mp4).
    """

    def __init__(
        self,
        root: Path | None = None,
        sequence_length: int | None = None,
        fps: int | None = None,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        super().__init__()
        self.root = root or paths.celeb_root
        self.sequence_length = sequence_length or video_cfg.sequence_length
        self.fps = fps or video_cfg.fps
        self.device = device

        self.samples: List[Tuple[Path, int]] = []
        for subdir_name, label in CELEB_LABELS.items():
            subdir = self.root / subdir_name
            if not subdir.exists():
                continue
            for video_path in sorted(subdir.glob("*.mp4")):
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
        # normalize to [-1, 1] to match typical EfficientNet preprocessing
        rgb_frames = (rgb_frames - 0.5) / 0.5
        label_tensor = torch.tensor(label, dtype=torch.float32)
        return rgb_frames, fft_frames, label_tensor

