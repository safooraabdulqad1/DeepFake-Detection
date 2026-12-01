from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch
import torchaudio.functional as AF
from PIL import Image

from deepfake_guard.models.audio_model import AudioDanetAtpModel
from deepfake_guard.models.image_model import DualStreamImageModel
from deepfake_guard.models.video_model import VideoDualStreamBiLSTMModel
from deepfake_guard.preprocessing.dct_features import compute_dct_map
from deepfake_guard.preprocessing.face_detector import FaceDetector
from deepfake_guard.preprocessing.video_preprocessor import load_video_face_sequence
from deepfake_guard.utils.audio_io import load_audio_file
from deepfake_guard.utils.config import audio_cfg


def _clear_dir_files(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for p in path.glob("*"):
        if p.is_file():
            p.unlink()


def _copy_selected(files: list[Path], dst_dir: Path) -> int:
    dst_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for i, src in enumerate(files, start=1):
        out_name = f"{i:02d}_{src.name}"
        shutil.copy2(src, dst_dir / out_name)
        copied += 1
    return copied


def _load_audio_clip(audio_path: Path) -> torch.Tensor:
    wav, sr = load_audio_file(str(audio_path))
    wav = wav.mean(dim=0, keepdim=True)
    if sr != audio_cfg.sample_rate:
        wav = AF.resample(wav, sr, audio_cfg.sample_rate)
    target_samples = int(audio_cfg.sample_rate * audio_cfg.clip_seconds)
    if wav.shape[-1] >= target_samples:
        wav = wav[..., :target_samples]
    else:
        wav = torch.nn.functional.pad(wav, (0, target_samples - wav.shape[-1]))
    return wav.squeeze(0)


def _extract_middle_frame(video_path: Path) -> Image.Image | None:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if frame_count <= 0:
        cap.release()
        return None
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_count // 2)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        return None
    return Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))


def _preprocess_image(video_path: Path, detector: FaceDetector, image_size: int = 224) -> tuple[torch.Tensor, torch.Tensor] | None:
    img = _extract_middle_frame(video_path)
    if img is None:
        return None
    face = detector.detect_single_face(img)
    if face is None:
        face = img.resize((image_size, image_size))

    spatial_np = np.asarray(face).astype(np.float32) / 255.0
    spatial_np = (spatial_np - 0.5) / 0.5
    spatial_np = np.transpose(spatial_np, (2, 0, 1))
    spatial = torch.from_numpy(spatial_np).unsqueeze(0)

    freq_map = compute_dct_map(face)
    _, _, c = freq_map.shape
    freq_resized = np.zeros((image_size, image_size, c), dtype=np.float32)
    for ch in range(c):
        freq_resized[..., ch] = cv2.resize(
            freq_map[..., ch],
            (image_size, image_size),
            interpolation=cv2.INTER_LINEAR,
        )
    freq_resized = np.transpose(freq_resized, (2, 0, 1))
    freq = torch.from_numpy(freq_resized).unsqueeze(0)
    return spatial, freq


def _pick_by_prediction(
    candidates: list[Path],
    n: int,
    predict_prob_fake,
    rng: random.Random,
) -> tuple[list[Path], list[Path]]:
    shuffled = list(candidates)
    rng.shuffle(shuffled)
    picked_real: list[Path] = []
    picked_fake: list[Path] = []

    for path in shuffled:
        if len(picked_real) >= n and len(picked_fake) >= n:
            break
        try:
            prob_fake = float(predict_prob_fake(path))
        except Exception:
            continue
        if prob_fake >= 0.5 and len(picked_fake) < n:
            picked_fake.append(path)
        elif prob_fake < 0.5 and len(picked_real) < n:
            picked_real.append(path)
    return picked_real, picked_fake


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Use checkpoints to collect balanced predicted REAL/FAKE samples."
    )
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--n", type=int, default=5, help="Wanted samples per predicted class.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--image-ckpt", type=Path, default=None)
    parser.add_argument("--video-ckpt", type=Path, default=None)
    parser.add_argument("--audio-ckpt", type=Path, default=None)
    args = parser.parse_args()

    root = args.project_root
    datasets = root / "datasets"
    samples_root = root / "samples"
    rng = random.Random(args.seed)
    device = torch.device(args.device)

    image_ckpt = args.image_ckpt or (root / "image_model_best.pth")
    video_ckpt = args.video_ckpt or (root / "video_model_best.pth")
    audio_ckpt = args.audio_ckpt or (root / "audio_model_best.pth")

    if not image_ckpt.is_file() or not video_ckpt.is_file() or not audio_ckpt.is_file():
        raise FileNotFoundError("One or more checkpoints were not found.")

    print(f"Using device: {device}")

    # Load models once.
    image_model = DualStreamImageModel().to(device)
    image_model.load_state_dict(torch.load(image_ckpt, map_location=device)["model_state"])
    image_model.eval()
    image_detector = FaceDetector(image_size=224, device=str(device))

    video_model = VideoDualStreamBiLSTMModel().to(device)
    video_model.load_state_dict(torch.load(video_ckpt, map_location=device)["model_state"])
    video_model.eval()

    audio_model = AudioDanetAtpModel().to(device)
    audio_model.load_state_dict(torch.load(audio_ckpt, map_location=device)["model_state"])
    audio_model.eval()

    # Candidate pools
    audio_candidates = list((datasets / "ASVspoof" / "LA" / "LA").rglob("*.flac"))
    image_candidates = []
    ff_root = datasets / "FaceForensics" / "FaceForensics++_C23"
    for sub in ("original", "Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures", "FaceShifter"):
        image_candidates.extend((ff_root / sub).glob("*.mp4"))
    video_candidates = []
    celeb_root = datasets / "Celeb"
    for sub in ("Celeb-real", "YouTube-real", "Celeb-synthesis"):
        video_candidates.extend((celeb_root / sub).glob("*.mp4"))

    def predict_audio_prob(path: Path) -> float:
        with torch.no_grad():
            wav = _load_audio_clip(path).unsqueeze(0).to(device)
            prob_fake, _ = audio_model(wav)
        return float(prob_fake.item())

    def predict_image_prob(path: Path) -> float:
        pre = _preprocess_image(path, image_detector, image_size=224)
        if pre is None:
            raise RuntimeError("Could not preprocess image candidate.")
        spatial, freq = pre
        with torch.no_grad():
            prob_fake = image_model(spatial.to(device), freq.to(device)).item()
        return float(prob_fake)

    def predict_video_prob(path: Path) -> float:
        rgb_frames, fft_frames, _ = load_video_face_sequence(str(path), device=str(device))
        rgb_frames = (rgb_frames - 0.5) / 0.5
        with torch.no_grad():
            prob_fake = video_model(
                rgb_frames.unsqueeze(0).to(device),
                fft_frames.unsqueeze(0).to(device),
            ).item()
        return float(prob_fake)

    results = {
        "audio": _pick_by_prediction(audio_candidates, args.n, predict_audio_prob, rng),
        "image": _pick_by_prediction(image_candidates, args.n, predict_image_prob, rng),
        "video": _pick_by_prediction(video_candidates, args.n, predict_video_prob, rng),
    }

    for model_name, (pred_real, pred_fake) in results.items():
        out_real = samples_root / model_name / "real"
        out_fake = samples_root / model_name / "fake"
        _clear_dir_files(out_real)
        _clear_dir_files(out_fake)
        copied_real = _copy_selected(pred_real, out_real)
        copied_fake = _copy_selected(pred_fake, out_fake)
        print(
            f"[{model_name}] candidates={len(pred_real) + len(pred_fake)} "
            f"-> copied predicted real={copied_real}/{args.n}, fake={copied_fake}/{args.n}"
        )


if __name__ == "__main__":
    main()
