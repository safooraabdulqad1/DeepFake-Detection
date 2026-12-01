import numpy as np
from PIL import Image


def compute_fft_magnitude_map(image: Image.Image) -> np.ndarray:
    """
    Compute a normalized log-magnitude FFT map from an RGB image.

    Returns:
        np.ndarray: (H, W, 1) float32 tensor-like map.
    """
    gray = image.convert("L")
    arr = np.asarray(gray).astype(np.float32) / 255.0

    fft2 = np.fft.fft2(arr)
    fft_shift = np.fft.fftshift(fft2)
    magnitude = np.abs(fft_shift)
    log_magnitude = np.log1p(magnitude)

    mean = float(log_magnitude.mean())
    std = float(log_magnitude.std()) + 1e-6
    norm = (log_magnitude - mean) / std
    return norm[..., None].astype(np.float32)
