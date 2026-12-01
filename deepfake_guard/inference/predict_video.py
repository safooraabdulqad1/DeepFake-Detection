import argparse
from pathlib import Path

import numpy as np
import torch

from ..models.video_model import VideoDualStreamBiLSTMModel
from ..preprocessing.video_preprocessor import load_video_face_sequence
from ..utils.metrics import aggregate_video_predictions


def predict_video(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rgb_frames, fft_frames, valid_length = load_video_face_sequence(args.video_path)
    rgb_frames = (rgb_frames - 0.5) / 0.5
    rgb_frames = rgb_frames.unsqueeze(0).to(device)  # (1, T, C, H, W)
    fft_frames = fft_frames.unsqueeze(0).to(device)  # (1, T, 1, H, W)

    model = VideoDualStreamBiLSTMModel()
    checkpoint_path = Path(args.checkpoint)
    if checkpoint_path.is_file():
        ckpt = torch.load(checkpoint_path, map_location=device)
        ckpt_version = ckpt.get("model_version")
        if ckpt_version != "video_dualstream_fft_v1":
            raise RuntimeError(
                "Checkpoint is not compatible with dual-stream FFT video model. "
                "Expected model_version='video_dualstream_fft_v1'."
            )
        model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()

    with torch.no_grad():
        prob_fake = model(rgb_frames, fft_frames).item()

    # For compatibility with "average fake probability across frames",
    # we treat the single video-level probability as the mean over frames.
    frame_probs = np.full((valid_length,), prob_fake, dtype=np.float32)
    mean_prob, max_prob = aggregate_video_predictions(frame_probs)

    print(f"Video: {args.video_path}")
    print(f"Mean probability FAKE: {mean_prob:.4f}")
    print(f"Max probability FAKE: {max_prob:.4f}")
    print(f"Predicted label: {'FAKE' if mean_prob >= 0.5 else 'REAL'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inference for video deepfake detection.")
    parser.add_argument("--video_path", type=str, required=True, help="Path to video.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to trained video model checkpoint (.pth).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    predict_video(args)

