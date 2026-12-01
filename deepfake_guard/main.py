import argparse

from .inference.predict_audio import predict_audio
from .inference.predict_image import predict_image
from .inference.predict_video import predict_video


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DeepFake Guard – multimodal deepfake detection.")
    subparsers = parser.add_subparsers(dest="mode", required=True)

    img_parser = subparsers.add_parser("image", help="Run image deepfake detection.")
    img_parser.add_argument("--image_path", type=str, required=True, help="Path to image.")
    img_parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to trained image model checkpoint (.pth).",
    )

    vid_parser = subparsers.add_parser("video", help="Run video deepfake detection.")
    vid_parser.add_argument("--video_path", type=str, required=True, help="Path to video.")
    vid_parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to trained video model checkpoint (.pth).",
    )

    aud_parser = subparsers.add_parser("audio", help="Run audio deepfake detection.")
    aud_parser.add_argument("--audio_path", type=str, required=True, help="Path to audio.")
    aud_parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to trained audio model checkpoint (.pth).",
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "image":
        predict_image(args)
    elif args.mode == "video":
        predict_video(args)
    elif args.mode == "audio":
        predict_audio(args)
    else:
        raise ValueError(f"Unknown mode: {args.mode}")


if __name__ == "__main__":
    main()

