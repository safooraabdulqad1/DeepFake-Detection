import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader, Subset, random_split
from tqdm import tqdm

from ..datasets.celeb_loader import CelebVideoDataset
from ..datasets.dfdc_loader import DFDCVideoDataset
from ..models.video_model import VideoDualStreamBiLSTMModel
from ..utils.config import train_cfg
from ..utils.metrics import compute_classification_metrics


def train_video_model(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    celeb_ds = CelebVideoDataset()

    # Try to include DFDC if metadata is available; otherwise fall back to Celeb-only.
    try:
        dfdc_ds = DFDCVideoDataset()
        full_ds = ConcatDataset([celeb_ds, dfdc_ds])
    except FileNotFoundError as e:
        print(
            f"[Warning] DFDC metadata not found or incomplete, "
            f"training video model on Celeb dataset only.\n{e}"
        )
        full_ds = celeb_ds

    # Optionally subsample combined dataset for quick experiments
    if args.sample_fraction < 1.0:
        total_len = len(full_ds)
        sample_len = max(1, int(total_len * args.sample_fraction))
        indices = torch.randperm(total_len)[:sample_len]
        full_ds = Subset(full_ds, indices.tolist())

    val_size = int(0.1 * len(full_ds))
    train_size = len(full_ds) - val_size
    train_ds, val_ds = random_split(full_ds, [train_size, val_size])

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

    model = VideoDualStreamBiLSTMModel()
    model.to(device)

    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.learning_rate, weight_decay=train_cfg.weight_decay
    )

    best_val_auc = 0.0
    save_path = Path(args.checkpoint_dir) / "video_model_best.pth"
    save_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0
        for rgb_frames, fft_frames, labels in tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs} [train]"):
            rgb_frames = rgb_frames.to(device)
            fft_frames = fft_frames.to(device)
            labels = labels.to(device).unsqueeze(1)

            optimizer.zero_grad()
            outputs = model(rgb_frames, fft_frames)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * rgb_frames.size(0)

        epoch_loss /= len(train_loader.dataset)

        # Validation
        model.eval()
        all_labels = []
        all_probs = []
        with torch.no_grad():
            for rgb_frames, fft_frames, labels in tqdm(val_loader, desc=f"Epoch {epoch+1}/{args.epochs} [val]"):
                rgb_frames = rgb_frames.to(device)
                fft_frames = fft_frames.to(device)
                labels = labels.to(device).unsqueeze(1)
                outputs = model(rgb_frames, fft_frames)
                probs = outputs.view(-1).cpu().numpy()
                all_probs.extend(probs.tolist())
                all_labels.extend(labels.view(-1).cpu().numpy().tolist())

        import numpy as np

        metrics = compute_classification_metrics(
            np.array(all_labels), np.array(all_probs)
        )
        val_auc = metrics["roc_auc"]

        print(
            f"Epoch {epoch+1}: loss={epoch_loss:.4f} "
            f"acc={metrics['accuracy']:.4f} "
            f"f1={metrics['f1']:.4f} "
            f"auc={val_auc:.4f}"
        )

        if val_auc > best_val_auc:
            best_val_auc = val_auc
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "metrics": metrics,
                    "model_version": "video_dualstream_fft_v1",
                },
                save_path,
            )
            print(f"Saved new best model to {save_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train video deepfake detection model.")
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default="checkpoints",
        help="Directory to save model checkpoints.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=4,
        help="Batch size for video training (memory intensive).",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-4,
        help="Learning rate for optimizer.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--sample_fraction",
        type=float,
        default=1.0,
        help="Fraction of the combined video dataset to use (0 < f <= 1).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_video_model(args)

