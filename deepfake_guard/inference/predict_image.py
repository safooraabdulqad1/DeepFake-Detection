import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ..models.image_model import DualStreamImageModel
from ..preprocessing.dct_features import compute_dct_map
from ..preprocessing.face_detector import FaceDetector


def load_image_and_preprocess(image_path: str, image_size: int = 224):
    img = Image.open(image_path).convert("RGB")
    detector = FaceDetector(image_size=image_size)
    face = detector.detect_single_face(img)
    if face is None:
        face = img.resize((image_size, image_size))

    # spatial tensor
    spatial_np = np.asarray(face).astype(np.float32) / 255.0
    spatial_np = (spatial_np - 0.5) / 0.5
    spatial_np = np.transpose(spatial_np, (2, 0, 1))
    spatial = torch.from_numpy(spatial_np).unsqueeze(0)

    # frequency tensor
    freq_map = compute_dct_map(face)
    h, w, c = freq_map.shape
    import cv2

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


def predict_image(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    spatial, freq = load_image_and_preprocess(args.image_path)
    spatial = spatial.to(device)
    freq = freq.to(device)

    model = DualStreamImageModel()
    checkpoint_path = Path(args.checkpoint)
    if checkpoint_path.is_file():
        ckpt = torch.load(checkpoint_path, map_location=device)
        ckpt_version = ckpt.get("model_version")
        if ckpt_version is not None and ckpt_version != "image_dct_dualstream_v1":
            raise RuntimeError(
                "Checkpoint is not compatible with current image model "
                "(expected model_version='image_dct_dualstream_v1')."
            )
        model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()

    with torch.no_grad():
        prob_fake = model(spatial, freq).item()

    print(f"Image: {args.image_path}")
    print(f"Probability FAKE: {prob_fake:.4f}")
    print(f"Predicted label: {'FAKE' if prob_fake >= 0.5 else 'REAL'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inference for image deepfake detection.")
    parser.add_argument("--image_path", type=str, required=True, help="Path to image.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to trained image model checkpoint (.pth).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    predict_image(args)

