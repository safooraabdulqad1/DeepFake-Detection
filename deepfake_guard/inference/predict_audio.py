import argparse
from pathlib import Path

import torch
import torchaudio.functional as AF

from ..models.audio_model import AudioDanetAtpModel
from ..utils.audio_io import load_audio_file
from ..utils.config import audio_cfg


def _load_audio_clip(audio_path: str) -> torch.Tensor:
    wav, sr = load_audio_file(audio_path)
    wav = wav.mean(dim=0, keepdim=True)
    if sr != audio_cfg.sample_rate:
        wav = AF.resample(wav, sr, audio_cfg.sample_rate)
    target_samples = int(audio_cfg.sample_rate * audio_cfg.clip_seconds)
    if wav.shape[-1] >= target_samples:
        wav = wav[..., :target_samples]
    else:
        wav = torch.nn.functional.pad(wav, (0, target_samples - wav.shape[-1]))
    return wav.squeeze(0)


def predict_audio(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wav = _load_audio_clip(args.audio_path).unsqueeze(0).to(device)

    model = AudioDanetAtpModel().to(device)
    checkpoint_path = Path(args.checkpoint)
    if checkpoint_path.is_file():
        ckpt = torch.load(checkpoint_path, map_location=device)
        if ckpt.get("model_version") != "audio_danet_atp_xlsr_conformer_v1":
            raise RuntimeError(
                "Checkpoint is not compatible with AudioDanetAtpModel "
                "(expected model_version='audio_danet_atp_xlsr_conformer_v1')."
            )
        model.load_state_dict(ckpt["model_state"])

    model.eval()
    with torch.no_grad():
        prob_fake, _ = model(wav)
        prob_fake = float(prob_fake.item())

    print(f"Audio: {args.audio_path}")
    print(f"Probability FAKE: {prob_fake:.4f}")
    print(f"Predicted label: {'FAKE' if prob_fake >= 0.5 else 'REAL'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inference for audio deepfake detection.")
    parser.add_argument("--audio_path", type=str, required=True, help="Path to audio clip.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to trained audio checkpoint (.pth).")
    return parser.parse_args()


if __name__ == "__main__":
    predict_audio(parse_args())
