import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset, random_split
from tqdm import tqdm

from ..datasets.asvspoof_la_loader import ASVspoofLADataset
from ..datasets.audio_loader import AudioDeepfakeDataset
from ..models.audio_model import AudioDanetAtpModel
from ..utils.config import paths, train_cfg
from ..utils.metrics import compute_classification_metrics


def _build_audio_dataset(args: argparse.Namespace):
    mode = args.audio_dataset
    if mode == "csv":
        return AudioDeepfakeDataset()
    if mode == "asvspoof_la":
        root = Path(args.asvspoof_la_root) if args.asvspoof_la_root else paths.asvspoof_la_root
        split_list = [s.strip() for s in args.asvspoof_splits.split(",") if s.strip()]
        return ASVspoofLADataset(la_root=root, splits=tuple(split_list))
    # auto
    if paths.audio_metadata_csv.is_file():
        return AudioDeepfakeDataset()
    root = Path(args.asvspoof_la_root) if args.asvspoof_la_root else paths.asvspoof_la_root
    cm = root / "ASVspoof2019_LA_cm_protocols"
    if cm.is_dir():
        split_list = [s.strip() for s in args.asvspoof_splits.split(",") if s.strip()]
        return ASVspoofLADataset(la_root=root, splits=tuple(split_list))
    raise FileNotFoundError(
        "No audio dataset found. Either create metadata CSV at "
        f"{paths.audio_metadata_csv} (columns path,label), or set "
        f"--audio_dataset asvspoof_la and point --asvspoof_la_root to a folder "
        f"containing ASVspoof2019_LA_cm_protocols and LA train/dev audio (see README). "
        f"Tried ASVspoof root: {root}"
    )


def train_audio_model(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = _build_audio_dataset(args)
    if args.sample_fraction < 1.0:
        total_len = len(dataset)
        sample_len = max(1, int(total_len * args.sample_fraction))
        indices = torch.randperm(total_len)[:sample_len]
        dataset = Subset(dataset, indices.tolist())

    val_size = int(0.1 * len(dataset))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=train_cfg.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=train_cfg.num_workers,
        pin_memory=True,
    )

    model = AudioDanetAtpModel(freeze_xlsr=args.freeze_xlsr).to(device)
    bce = nn.BCELoss()
    ce = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=train_cfg.weight_decay)

    best_val_auc = 0.0
    save_path = Path(args.checkpoint_dir) / "audio_model_best.pth"
    save_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0
        for wav, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs} [train-audio]"):
            wav = wav.to(device)
            labels = labels.to(device).unsqueeze(1)

            optimizer.zero_grad()
            probs, codec_logits = model(wav)
            task_loss = bce(probs, labels)

            codec_targets = (torch.rand(wav.size(0), device=device) > 0.5).long()
            codec_loss = ce(codec_logits, codec_targets)
            loss = task_loss + 0.1 * codec_loss

            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * wav.size(0)

        epoch_loss /= len(train_loader.dataset)

        model.eval()
        all_labels = []
        all_probs = []
        with torch.no_grad():
            for wav, labels in tqdm(val_loader, desc=f"Epoch {epoch+1}/{args.epochs} [val-audio]"):
                wav = wav.to(device)
                labels = labels.to(device).unsqueeze(1)
                probs, _ = model(wav)
                all_probs.extend(probs.view(-1).cpu().numpy().tolist())
                all_labels.extend(labels.view(-1).cpu().numpy().tolist())

        metrics = compute_classification_metrics(np.array(all_labels), np.array(all_probs))
        val_auc = metrics["roc_auc"]
        print(
            f"Epoch {epoch+1}: loss={epoch_loss:.4f} "
            f"acc={metrics['accuracy']:.4f} f1={metrics['f1']:.4f} auc={val_auc:.4f}"
        )

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "metrics": metrics,
                    "model_version": "audio_danet_atp_xlsr_conformer_v1",
                },
                save_path,
            )
            print(f"Saved new best model to {save_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train audio deepfake detection model.")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--sample_fraction", type=float, default=1.0)
    parser.add_argument("--freeze_xlsr", action="store_true")
    parser.add_argument(
        "--audio_dataset",
        type=str,
        default="auto",
        choices=("auto", "csv", "asvspoof_la"),
        help="auto: use CSV if present, else ASVspoof LA if cm_protocols exists.",
    )
    parser.add_argument(
        "--asvspoof_la_root",
        type=str,
        default="",
        help="Override config paths.asvspoof_la_root (folder with LA cm_protocols + train/dev).",
    )
    parser.add_argument(
        "--asvspoof_splits",
        type=str,
        default="train,dev",
        help="Comma-separated ASVspoof LA splits to load: train, dev (eval labels often absent).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    train_audio_model(parse_args())
