from typing import Tuple

import cv2
import numpy as np
from PIL import Image


DCT_MULTI_SCALE: Tuple[int, ...] = (8, 16)


def get_dct_channel_count(multi_scale: Tuple[int, ...] = DCT_MULTI_SCALE) -> int:
    return len(multi_scale)


def compute_dct_map(
    image: Image.Image,
    block_size: int = 8,
    multi_scale: Tuple[int, ...] = DCT_MULTI_SCALE,
) -> np.ndarray:
    """
    Compute a tensor-based DCT representation of a face image.

    Steps:
      - Convert to YCbCr and take Y (luminance) channel.
      - For each scale in multi_scale, compute block-wise DCT and keep low-frequency
        coefficients.
      - Concatenate along the channel dimension to form a multi-scale frequency map.

    Returns:
        freq_map: np.ndarray shaped (H, W, C_freq)
    """
    img = image.convert("YCbCr")
    y, _, _ = img.split()
    y = np.asarray(y).astype(np.float32) / 255.0

    h, w = y.shape
    freq_maps = []

    for bs in multi_scale:
        # ensure divisible by block size
        h_trim = h - (h % bs)
        w_trim = w - (w % bs)
        y_trim = y[:h_trim, :w_trim]

        freq = np.zeros_like(y_trim, dtype=np.float32)
        for i in range(0, h_trim, bs):
            for j in range(0, w_trim, bs):
                block = y_trim[i : i + bs, j : j + bs]
                dct_block = cv2.dct(block)
                # keep low-freq coefficients (top-left 4x4)
                keep = dct_block[:4, :4]
                # broadcast back into block-shaped region
                freq[i : i + 4, j : j + 4] = keep

        # pad back to original size if needed
        if h_trim != h or w_trim != w:
            padded = np.zeros_like(y, dtype=np.float32)
            padded[:h_trim, :w_trim] = freq
            freq = padded

        freq_maps.append(freq[..., None])

    freq_map = np.concatenate(freq_maps, axis=-1)
    # normalize to zero mean, unit variance to stabilize training
    mean = freq_map.mean()
    std = freq_map.std() + 1e-6
    freq_map = (freq_map - mean) / std
    return freq_map

