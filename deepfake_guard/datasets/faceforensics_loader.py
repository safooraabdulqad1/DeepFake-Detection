from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
import albumentations as A
from albumentations.pytorch import ToTensorV2

from ..preprocessing.face_detector import FaceDetector
from ..preprocessing.dct_features import compute_dct_map
from ..utils.config import paths, train_cfg


LABEL_MAPPING = {
    "original": 0,  # REAL
    "Deepfakes": 1,  # FAKE
    "Face2Face": 1,
    "FaceSwap": 1,
    "NeuralTextures": 1,
    "FaceShifter": 1,
}


def _default_augmentations(image_size: int) -> A.Compose:
    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.ImageCompression(quality_lower=50, quality_upper=100, p=0.5),
            A.RandomBrightnessContrast(p=0.5),
            A.Resize(image_size, image_size),
            A.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
            ToTensorV2(),
        ]
    )


class FaceForensicsImageDataset(Dataset):
    """
    Dataset for image deepfake detection using FaceForensics++ C23 videos.

    For each video, a few frames are sampled on the fly, faces are detected and
    cropped, and DCT frequency maps are computed.

    Returns:
        spatial: (3, H, W) tensor
        freq: (C_freq, H, W) tensor
        label: scalar {0,1}
    """

    def __init__(
        self,
        root: Path | None = None,
        split_subdirs: List[str] | None = None,
        frames_per_video: int = 4,
        image_size: int | None = None,
        augment: bool = True,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        super().__init__()
        self.root = root or paths.faceforensics_root
        self.frames_per_video = frames_per_video
        self.image_size = image_size or train_cfg.image_size
        self.face_detector = FaceDetector(image_size=self.image_size, device=device)
        self.augment = augment
        self.transform = _default_augmentations(self.image_size)

        if split_subdirs is None:
            split_subdirs = list(LABEL_MAPPING.keys())

        self.samples: List[Tuple[Path, int]] = []
        for sub in split_subdirs:
            subdir = self.root / sub
            if not subdir.exists():
                continue
            label = LABEL_MAPPING[sub]
            for video_path in sorted(subdir.glob("*.mp4")):
                self.samples.append((video_path, label))

    def __len__(self) -> int:
        return len(self.samples)

    def _sample_frame(self, video_path: Path) -> Image.Image | None:
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            return None
        length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if length == 0:
            cap.release()
            return None

        # sample a middle frame
        frame_idx = length // 2
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        cap.release()
        if not ret:
            return None
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        return img

    def __getitem__(self, idx: int):
        video_path, label = self.samples[idx]
        img = self._sample_frame(video_path)
        if img is None:
            # fallback: black image
            img = Image.new("RGB", (self.image_size, self.image_size))

        face = self.face_detector.detect_single_face(img)
        if face is None:
            face = img.resize((self.image_size, self.image_size))

        # spatial tensor
        face_np = np.asarray(face)
        augmented = self.transform(image=face_np)
        spatial = augmented["image"]  # (3, H, W)

        # frequency tensor (no heavy augmentations, only resize/normalize)
        freq_map = compute_dct_map(face)
        # resize to (image_size, image_size) using cv2
        h, w, c = freq_map.shape
        freq_resized = np.zeros((self.image_size, self.image_size, c), dtype=np.float32)
        for ch in range(c):
            freq_resized[..., ch] = cv2.resize(
                freq_map[..., ch],
                (self.image_size, self.image_size),
                interpolation=cv2.INTER_LINEAR,
            )
        freq_resized = np.transpose(freq_resized, (2, 0, 1))
        freq = torch.from_numpy(freq_resized.astype(np.float32))

        label_tensor = torch.tensor(label, dtype=torch.float32)
        return spatial, freq, label_tensor

