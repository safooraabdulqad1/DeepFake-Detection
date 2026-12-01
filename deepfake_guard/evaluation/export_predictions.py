import argparse
from pathlib import Path
from typing import List, Tuple

import pandas as pd
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset
from tqdm import tqdm

from ..datasets.asvspoof_la_loader import ASVspoofLADataset
from ..datasets.audio_loader import AudioDeepfakeDataset
from ..datasets.celeb_loader import CelebVideoDataset
from ..datasets.dfdc_loader import DFDCVideoDataset
from ..datasets.faceforensics_loader import FaceForensicsImageDataset
from ..models.audio_model import AudioDanetAtpModel
from ..models.image_model import DualStreamImageModel
from ..models.video_model import VideoDualStreamBiLSTMModel
from ..utils.config import paths, train_cfg


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Export model predictions to CSV for evaluation plotting."
    )
    parser.add_argument(
        "--modality",
        type=str,
        required=True,
        choices=("image", "video", "audio"),
        help="Modality to evaluate.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to trained model checkpoint (.pth).",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default="evaluation_results/predictions.csv",
        help="Path to save predictions CSV.",
    )
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--num_workers", type=int, default=train_cfg.num_workers)
    parser.add_argument(
        "--max_samples",
        type=int,
        default=0,
        help="Limit number of samples. 0 means all.",
    )
    parser.add_argument(
        "--random_subset",
        action="store_true",
        help="Sample random subset when max_samples is set.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for subset sampling.",
    )
    parser.add_argument(
        "--include_dfdc",
        action="store_true",
        help="For video modality: include DFDC dataset if metadata is available.",
    )
    parser.add_argument(
        "--audio_dataset",
        type=str,
        default="auto",
        choices=("auto", "csv", "asvspoof_la"),
        help="For audio modality: choose data source.",
    )
    parser.add_argument(
        "--asvspoof_la_root",
        type=str,
        default="",
        help="Override config path to ASVspoof LA root.",
    )
    parser.add_argument(
        "--asvspoof_splits",
        type=str,
        default="train,dev",
        help="Comma-separated ASVspoof LA splits.",
    )
    return parser.parse_args()


def _build_image_dataset() -> Dataset:
    return FaceForensicsImageDataset(augment=False)


def _build_video_dataset(include_dfdc: bool) -> Dataset:
    celeb_ds = CelebVideoDataset()
    if not include_dfdc:
        return celeb_ds
    try:
        dfdc_ds = DFDCVideoDataset()
        return ConcatDataset([celeb_ds, dfdc_ds])
    except FileNotFoundError as exc:
        print(f"[Warning] DFDC dataset unavailable, using Celeb only.\n{exc}")
        return celeb_ds


def _build_audio_dataset(args: argparse.Namespace) -> Dataset:
    mode = args.audio_dataset
    if mode == "csv":
        return AudioDeepfakeDataset(codec_aug_prob=0.0)
    if mode == "asvspoof_la":
        root = Path(args.asvspoof_la_root) if args.asvspoof_la_root else paths.asvspoof_la_root
        split_list = [s.strip() for s in args.asvspoof_splits.split(",") if s.strip()]
        return ASVspoofLADataset(la_root=root, splits=tuple(split_list), codec_aug_prob=0.0)

    # auto mode
    if paths.audio_metadata_csv.is_file():
        return AudioDeepfakeDataset(codec_aug_prob=0.0)
    root = Path(args.asvspoof_la_root) if args.asvspoof_la_root else paths.asvspoof_la_root
    cm = root / "ASVspoof2019_LA_cm_protocols"
    if cm.is_dir():
        split_list = [s.strip() for s in args.asvspoof_splits.split(",") if s.strip()]
        return ASVspoofLADataset(la_root=root, splits=tuple(split_list), codec_aug_prob=0.0)
    raise FileNotFoundError(
        "No audio dataset found. Provide CSV metadata or ASVspoof LA root."
    )


def _sample_name_from_dataset(dataset: Dataset, idx: int) -> str:
    if isinstance(dataset, Subset):
        inner_idx = dataset.indices[idx]
        return _sample_name_from_dataset(dataset.dataset, int(inner_idx))

    if isinstance(dataset, ConcatDataset):
        running = idx
        for child in dataset.datasets:
            child_len = len(child)
            if running < child_len:
                return _sample_name_from_dataset(child, running)
            running -= child_len
        return f"sample_{idx}"

    samples = getattr(dataset, "samples", None)
    if isinstance(samples, list) and idx < len(samples):
        item = samples[idx]
        if isinstance(item, tuple) and len(item) >= 1:
            sample_path = item[0]
            return Path(sample_path).name
    return f"sample_{idx}"


def _limit_dataset(
    dataset: Dataset, max_samples: int, random_subset: bool, seed: int
) -> Dataset:
    if max_samples <= 0 or max_samples >= len(dataset):
        return dataset
    if random_subset:
        g = torch.Generator()
        g.manual_seed(seed)
        indices = torch.randperm(len(dataset), generator=g)[:max_samples].tolist()
    else:
        indices = list(range(max_samples))
    return Subset(dataset, indices)


def _load_model(modality: str, checkpoint: Path, device: torch.device):
    if modality == "image":
        model = DualStreamImageModel().to(device)
        expected_version = "image_dct_dualstream_v1"
    elif modality == "video":
        model = VideoDualStreamBiLSTMModel().to(device)
        expected_version = "video_dualstream_fft_v1"
    else:
        model = AudioDanetAtpModel().to(device)
        expected_version = "audio_danet_atp_xlsr_conformer_v1"

    ckpt = torch.load(checkpoint, map_location=device)
    ckpt_version = ckpt.get("model_version")
    if ckpt_version is not None and ckpt_version != expected_version:
        raise RuntimeError(
            f"Incompatible checkpoint version. Expected {expected_version}, got {ckpt_version}."
        )
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def export_predictions(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")

    if args.modality == "image":
        dataset = _build_image_dataset()
    elif args.modality == "video":
        dataset = _build_video_dataset(include_dfdc=args.include_dfdc)
    else:
        dataset = _build_audio_dataset(args)

    dataset = _limit_dataset(
        dataset, args.max_samples, args.random_subset, args.seed
    )
    if len(dataset) == 0:
        raise RuntimeError("Dataset is empty. Check dataset paths in config.")

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    model = _load_model(args.modality, checkpoint, device)

    rows: List[dict] = []
    global_idx = 0
    with torch.no_grad():
        for batch in tqdm(loader, desc=f"Exporting {args.modality} predictions"):
            if args.modality == "image":
                spatial, freq, labels = batch
                probs = model(spatial.to(device), freq.to(device)).view(-1).cpu().numpy()
            elif args.modality == "video":
                rgb, fft, labels = batch
                probs = model(rgb.to(device), fft.to(device)).view(-1).cpu().numpy()
            else:
                wav, labels = batch
                probs, _ = model(wav.to(device))
                probs = probs.view(-1).cpu().numpy()

            labels_np = labels.view(-1).cpu().numpy()
            for label, score in zip(labels_np.tolist(), probs.tolist()):
                rows.append(
                    {
                        "sample_id": _sample_name_from_dataset(dataset, global_idx),
                        "y_true": int(round(float(label))),
                        "score": float(score),
                    }
                )
                global_idx += 1

    out_path = Path(args.output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"Saved {len(rows)} predictions to: {out_path}")


def main() -> None:
    args = parse_args()
    export_predictions(args)


if __name__ == "__main__":
    main()
