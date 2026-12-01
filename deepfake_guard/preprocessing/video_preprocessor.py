from typing import Tuple

import numpy as np
import torch
from PIL import Image

from .frame_extractor import extract_frames
from .face_detector import FaceDetector
from .fft_features import compute_fft_magnitude_map
from ..utils.config import video_cfg


def load_video_face_sequence(
    video_path: str,
    sequence_length: int | None = None,
    fps: int | None = None,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """
    High-level preprocessing for video deepfake detection.

    Steps:
        - Extract frames at given fps.
        - Detect and align faces for each frame (first face only).
        - Resize to 224x224.
        - Pack into a tensor of shape (T, C, H, W).
        - If more than sequence_length frames, subsample uniformly.
        - If fewer, pad by repeating last frame.

    Returns:
        rgb_tensor: (T, 3, 224, 224)
        fft_tensor: (T, 1, 224, 224)
        valid_length: number of valid frames before padding
    """
    if sequence_length is None:
        sequence_length = video_cfg.sequence_length
    if fps is None:
        fps = video_cfg.fps

    frame_paths = extract_frames(video_path, output_dir=None, fps=fps)

    # When output_dir=None, extract_frames just returns an empty list by design.
    # Instead, we'll read frames directly using PIL's VideoCapture template.
    # For robustness, fall back to a simple OpenCV loop here.
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    orig_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_interval = max(int(round(orig_fps / fps)), 1)

    detector = FaceDetector(image_size=224, device=device)
    faces = []
    idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % frame_interval == 0:
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            face = detector.detect_single_face(img)
            if face is not None:
                faces.append(face)
        idx += 1

    cap.release()

    if not faces:
        # If no face detected, fallback to center-cropped resized frames.
        cap = cv2.VideoCapture(str(video_path))
        idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if idx % frame_interval == 0:
                img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                img = img.resize((224, 224), Image.BILINEAR)
                faces.append(img)
            idx += 1
        cap.release()

    valid_length = min(len(faces), sequence_length)

    # Convert PIL images to tensors (T, C, H, W), normalized to [0,1]
    rgb_arrays = []
    fft_arrays = []
    for face in faces[:sequence_length]:
        rgb_arr = np.asarray(face).astype(np.float32) / 255.0
        rgb_arr = np.transpose(rgb_arr, (2, 0, 1))  # HWC -> CHW
        rgb_arrays.append(rgb_arr)

        fft_map = compute_fft_magnitude_map(face)
        fft_arr = np.transpose(fft_map, (2, 0, 1))  # HWC -> CHW
        fft_arrays.append(fft_arr)

    if not rgb_arrays:
        # degenerate fallback: single black frame
        rgb_arrays.append(np.zeros((3, 224, 224), dtype=np.float32))
        fft_arrays.append(np.zeros((1, 224, 224), dtype=np.float32))
        valid_length = 1

    # pad if necessary
    while len(rgb_arrays) < sequence_length:
        rgb_arrays.append(rgb_arrays[-1].copy())
        fft_arrays.append(fft_arrays[-1].copy())

    rgb_np = np.stack(rgb_arrays, axis=0)
    fft_np = np.stack(fft_arrays, axis=0)
    rgb_tensor = torch.from_numpy(rgb_np)
    fft_tensor = torch.from_numpy(fft_np)
    return rgb_tensor, fft_tensor, valid_length

