"""
Load WAV/FLAC without TorchCodec.

TorchAudio 2.9+ uses TorchCodec inside ``torchaudio.load``, which often breaks on
Windows without FFmpeg/torchcodec DLLs. We use SoundFile (libsndfile) instead.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple, Union

import torch


def load_audio_file(uri: Union[str, Path]) -> Tuple[torch.Tensor, int]:
    """
    Load audio as float32 tensor shaped (num_channels, num_samples) and sample rate.

    Tries SoundFile first, then librosa as fallback.
    """
    path = Path(uri)
    try:
        import soundfile as sf

        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        # data: (samples, channels)
        wav = torch.from_numpy(data.T.copy())
        return wav, int(sr)
    except Exception:
        pass

    import librosa
    import numpy as np

    y, sr = librosa.load(str(path), sr=None, mono=False)
    if y.ndim == 1:
        wav = torch.from_numpy(y.astype(np.float32, copy=False)).unsqueeze(0)
    else:
        # librosa: (n_channels, n_samples)
        wav = torch.from_numpy(y.astype(np.float32, copy=False))
    return wav, int(sr)
