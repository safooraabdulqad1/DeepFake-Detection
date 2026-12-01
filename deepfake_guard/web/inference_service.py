"""
Programmatic inference for the Flask UI (with optional in-memory model cache).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch

from ..inference.predict_audio import _load_audio_clip
from ..inference.predict_image import load_image_and_preprocess
from ..models.audio_model import AudioDanetAtpModel
from ..models.image_model import DualStreamImageModel
from ..models.video_model import VideoDualStreamBiLSTMModel
from ..preprocessing.video_preprocessor import load_video_face_sequence
from ..utils.metrics import aggregate_video_predictions

_cache: Dict[Tuple[str, str], Any] = {}


def _torch_load_checkpoint(path: Path, device: torch.device) -> Dict[str, Any]:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _default_ckpt(name: str) -> Path:
    root = Path(os.environ.get("DEEPFAKE_CHECKPOINT_DIR", "checkpoints"))
    return root / name


def _resolve_ckpt(explicit: Optional[str], env_key: str, default_name: str) -> Path:
    if explicit and str(explicit).strip():
        return Path(str(explicit).strip()).expanduser()
    env = os.environ.get(env_key, "").strip()
    if env:
        return Path(env).expanduser()
    return _default_ckpt(default_name)


def run_image_inference(image_path: str, checkpoint_path: Optional[str] = None) -> Dict[str, Any]:
    ckpt = _resolve_ckpt(checkpoint_path, "DEEPFAKE_IMAGE_CKPT", "image_model_best.pth")
    if not ckpt.is_file():
        return {"ok": False, "error": "Image detection is not available."}

    device = _device()
    cache_key = ("image", str(ckpt.resolve()))
    if cache_key not in _cache:
        model = DualStreamImageModel()
        ckpt_data = _torch_load_checkpoint(ckpt, device)
        ver = ckpt_data.get("model_version")
        if ver not in (None, "image_dct_dualstream_v1"):
            return {"ok": False, "error": "Image detection model is not compatible with this app."}
        model.load_state_dict(ckpt_data["model_state"])
        model.to(device)
        model.eval()
        _cache[cache_key] = model
    model = _cache[cache_key]

    spatial, freq = load_image_and_preprocess(image_path)
    spatial = spatial.to(device)
    freq = freq.to(device)
    with torch.no_grad():
        prob = float(model(spatial, freq).item())
    label = "FAKE" if prob >= 0.5 else "REAL"
    return {"ok": True, "modality": "image", "prob_fake": prob, "label": label}


def run_video_inference(video_path: str, checkpoint_path: Optional[str] = None) -> Dict[str, Any]:
    ckpt = _resolve_ckpt(checkpoint_path, "DEEPFAKE_VIDEO_CKPT", "video_model_best.pth")
    if not ckpt.is_file():
        return {"ok": False, "error": "Video detection is not available."}

    device = _device()
    cache_key = ("video", str(ckpt.resolve()))
    if cache_key not in _cache:
        model = VideoDualStreamBiLSTMModel()
        ckpt_data = _torch_load_checkpoint(ckpt, device)
        vver = ckpt_data.get("model_version")
        if vver not in (None, "video_dualstream_fft_v1"):
            return {"ok": False, "error": "Video detection model is not compatible with this app."}
        model.load_state_dict(ckpt_data["model_state"])
        model.to(device)
        model.eval()
        _cache[cache_key] = model
    model = _cache[cache_key]

    rgb_frames, fft_frames, valid_length = load_video_face_sequence(video_path)
    rgb_frames = (rgb_frames - 0.5) / 0.5
    rgb_frames = rgb_frames.unsqueeze(0).to(device)
    fft_frames = fft_frames.unsqueeze(0).to(device)
    with torch.no_grad():
        prob = float(model(rgb_frames, fft_frames).item())
    frame_probs = np.full((valid_length,), prob, dtype=np.float32)
    mean_prob, max_prob = aggregate_video_predictions(frame_probs)
    label = "FAKE" if mean_prob >= 0.5 else "REAL"
    return {
        "ok": True,
        "modality": "video",
        "prob_fake": prob,
        "mean_prob_fake": float(mean_prob),
        "max_prob_fake": float(max_prob),
        "label": label,
    }


def run_audio_inference(audio_path: str, checkpoint_path: Optional[str] = None) -> Dict[str, Any]:
    ckpt = _resolve_ckpt(checkpoint_path, "DEEPFAKE_AUDIO_CKPT", "audio_model_best.pth")
    if not ckpt.is_file():
        return {"ok": False, "error": "Audio detection is not available."}

    device = _device()
    cache_key = ("audio", str(ckpt.resolve()))
    if cache_key not in _cache:
        model = AudioDanetAtpModel().to(device)
        ckpt_data = _torch_load_checkpoint(ckpt, device)
        aver = ckpt_data.get("model_version")
        if aver not in (None, "audio_danet_atp_xlsr_conformer_v1"):
            return {"ok": False, "error": "Audio detection model is not compatible with this app."}
        model.load_state_dict(ckpt_data["model_state"])
        model.eval()
        _cache[cache_key] = model
    model = _cache[cache_key]

    wav = _load_audio_clip(audio_path).unsqueeze(0).to(device)
    with torch.no_grad():
        prob_fake, _ = model(wav)
        prob = float(prob_fake.item())
    label = "FAKE" if prob >= 0.5 else "REAL"
    return {"ok": True, "modality": "audio", "prob_fake": prob, "label": label}
