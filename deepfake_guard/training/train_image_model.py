import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split, Subset
from tqdm import tqdm

from ..datasets.faceforensics_loader import FaceForensicsImageDataset
from ..models.image_model import DualStreamImageModel
from ..utils.config import train_cfg
from ..utils.metrics import compute_classification_metrics


def train_image_model(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = FaceForensicsImageDataset()

    # Optionally subsample dataset for quick experiments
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
        batch_size=train_cfg.batch_size,
        shuffle=True,
        num_workers=train_cfg.num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=train_cfg.batch_size,
        shuffle=False,
        num_workers=train_cfg.num_workers,
        pin_memory=True,
    )

    model = DualStreamImageModel()
    model.to(device)

    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=train_cfg.learning_rate, weight_decay=train_cfg.weight_decay
    )

    best_val_auc = 0.0
    save_path = Path(args.checkpoint_dir) / "image_model_best.pth"
    save_path.parent.mkdir(parents=True, exist_ok=True)

    num_epochs = getattr(args, "epochs", train_cfg.max_epochs)
    for epoch in range(num_epochs):
        model.train()
        epoch_loss = 0.0
        for spatial, freq, labels in tqdm(
            train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [train]"
        ):
            spatial = spatial.to(device)
            freq = freq.to(device)
            labels = labels.to(device).unsqueeze(1)

            optimizer.zero_grad()
            outputs = model(spatial, freq)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item() * spatial.size(0)

        epoch_loss /= len(train_loader.dataset)

        # Validation
        model.eval()
        all_labels = []
        all_probs = []
        with torch.no_grad():
            for spatial, freq, labels in tqdm(val_loader, desc=f"Epoch {epoch+1}/{num_epochs} [val]"):
                spatial = spatial.to(device)
                freq = freq.to(device)
                labels = labels.to(device).unsqueeze(1)
                outputs = model(spatial, freq)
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
                    "model_version": "image_dct_dualstream_v1",
                },
                save_path,
            )
            print(f"Saved new best model to {save_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train image deepfake detection model.")
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default="checkpoints",
        help="Directory to save model checkpoints.",
    )
    parser.add_argument(
        "--sample_fraction",
        type=float,
        default=1.0,
        help="Fraction of the dataset to use for training/validation (0 < f <= 1).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=train_cfg.max_epochs,
        help="Number of training epochs.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train_image_model(args)

