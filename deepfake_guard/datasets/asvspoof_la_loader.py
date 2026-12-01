"""
ASVspoof 2019 Logical Access (LA) dataset for countermeasure (bonafide vs spoof).

Expected layout (common official unpack):

    asvspoof_la_root/
        ASVspoof2019_LA_cm_protocols/
            ASVspoof2019.LA.cm.train.trn.txt
            ASVspoof2019.LA.cm.dev.trl.txt
        ASVspoof2019_LA_train/
            ... *.flac
        ASVspoof2019_LA_dev/
            ... *.flac

Protocol lines are whitespace-separated; column 1 is speaker id, column 2 is
utterance id (e.g. LA_E_xxxx); the last token is ``bonafide`` or ``spoof``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torchaudio.functional as AF
from torch.utils.data import Dataset

from ..utils.audio_io import load_audio_file
from ..utils.config import audio_cfg


def _parse_cm_label(parts: List[str]) -> Optional[int]:
    """Return 0 bonafide, 1 spoof, or None if not a labeled CM line."""
    if not parts:
        return None
    key = parts[-1].strip().lower()
    if key == "bonafide":
        return 0
    if key == "spoof":
        return 1
    return None


def _find_protocol_files(protocol_dir: Path) -> List[Path]:
    if not protocol_dir.is_dir():
        return []
    # Official names vary slightly; match CM protocol train/dev text files.
    files: List[Path] = []
    for pattern in ("*cm*train*.txt", "*cm*dev*.txt"):
        files.extend(sorted(protocol_dir.glob(pattern)))
    # De-dup preserve order
    seen = set()
    out: List[Path] = []
    for p in files:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def _split_dir_for_protocol(proto_path: Path, la_root: Path) -> Optional[Path]:
    name = proto_path.name.lower()
    if "train" in name:
        for d in la_root.glob("ASVspoof2019_LA_train*"):
            if d.is_dir():
                return d
    if "dev" in name:
        for d in la_root.glob("ASVspoof2019_LA_dev*"):
            if d.is_dir():
                return d
    return None


def _resolve_flac(split_dir: Path, speaker: str, utterance: str) -> Optional[Path]:
    candidates = [
        split_dir / "LA" / f"{utterance}.flac",
        split_dir / f"{utterance}.flac",
        split_dir / "flac" / f"{utterance}.flac",
        split_dir / "LA" / speaker / f"{utterance}.flac",
    ]
    for c in candidates:
        if c.is_file():
            return c
    return None


def _build_flac_index(split_dir: Path) -> Dict[str, Path]:
    """Map utterance id (stem) -> path for uncommon folder layouts."""
    index: Dict[str, Path] = {}
    for p in split_dir.rglob("*.flac"):
        index[p.stem] = p
    return index


class ASVspoofLADataset(Dataset):
    """
    Loads (wav, label) from ASVspoof 2019 LA CM protocols.

    Args:
        la_root: Directory that contains ``ASVspoof2019_LA_cm_protocols`` and
            train/dev audio folders.
        protocol_paths: Optional explicit list of protocol files; if None,
            auto-discovers train+dev CM protocols under la_root.
        splits: Ignored if protocol_paths is set. Otherwise subset of
            {"train", "dev"} to include (default both).
    """

    def __init__(
        self,
        la_root: Path,
        protocol_paths: Optional[Sequence[Path]] = None,
        splits: Sequence[str] = ("train", "dev"),
        sample_rate: Optional[int] = None,
        clip_seconds: Optional[float] = None,
        codec_aug_prob: Optional[float] = None,
    ):
        super().__init__()
        self.la_root = Path(la_root)
        self.sample_rate = sample_rate or audio_cfg.sample_rate
        self.clip_seconds = clip_seconds or audio_cfg.clip_seconds
        self.codec_aug_prob = (
            codec_aug_prob if codec_aug_prob is not None else audio_cfg.codec_aug_prob
        )
        self.clip_num_samples = int(self.sample_rate * self.clip_seconds)

        cm_dir = self.la_root / "ASVspoof2019_LA_cm_protocols"
        if protocol_paths is not None:
            protos = [Path(p) for p in protocol_paths]
        else:
            protos = []
            for split in splits:
                if split == "train":
                    for p in sorted(cm_dir.glob("*cm*train*.txt")):
                        protos.append(p)
                elif split == "dev":
                    for p in sorted(cm_dir.glob("*cm*dev*.txt")):
                        protos.append(p)
            if not protos:
                protos = _find_protocol_files(cm_dir)

        if not protos:
            raise FileNotFoundError(
                f"No ASVspoof LA CM protocol files found under {cm_dir}. "
                "Expected e.g. ASVspoof2019.LA.cm.train.trn.txt and "
                "ASVspoof2019.LA.cm.dev.trl.txt"
            )

        seen_proto: set = set()
        unique_protos: List[Path] = []
        for p in protos:
            key = str(Path(p).resolve())
            if key not in seen_proto:
                seen_proto.add(key)
                unique_protos.append(Path(p))
        protos = unique_protos

        self.samples: List[Tuple[Path, int]] = []
        self._flac_cache: Dict[Path, Dict[str, Path]] = {}

        for proto in protos:
            if not proto.is_file():
                continue
            split_dir = _split_dir_for_protocol(proto, self.la_root)
            if split_dir is None or not split_dir.is_dir():
                continue
            with open(proto, encoding="utf-8", errors="replace") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    parts = line.split()
                    if len(parts) < 3:
                        continue
                    speaker, utterance = parts[0], parts[1]
                    label = _parse_cm_label(parts)
                    if label is None:
                        continue
                    path = _resolve_flac(split_dir, speaker, utterance)
                    if path is None:
                        if split_dir not in self._flac_cache:
                            self._flac_cache[split_dir] = _build_flac_index(split_dir)
                        path = self._flac_cache[split_dir].get(utterance)
                    if path is not None and path.is_file():
                        self.samples.append((path, label))

        if not self.samples:
            raise RuntimeError(
                f"No audio samples resolved under {self.la_root}. "
                "Check la_root, protocol files, and that train/dev FLAC folders are present."
            )

    def __len__(self) -> int:
        return len(self.samples)

    def _match_length(self, wav: torch.Tensor) -> torch.Tensor:
        if wav.shape[-1] >= self.clip_num_samples:
            return wav[..., : self.clip_num_samples]
        pad = self.clip_num_samples - wav.shape[-1]
        return torch.nn.functional.pad(wav, (0, pad))

    def _codec_augment(self, wav: torch.Tensor) -> torch.Tensor:
        if torch.rand(1).item() > self.codec_aug_prob:
            return wav
        wav = AF.mu_law_encoding(wav.clamp(-1.0, 1.0), quantization_channels=256).float()
        wav = AF.mu_law_decoding(wav.long(), quantization_channels=256)
        wav = AF.lowpass_biquad(wav, self.sample_rate, cutoff_freq=3400.0)
        return wav

    def __getitem__(self, idx: int):
        wav_path, label = self.samples[idx]
        wav, sr = load_audio_file(wav_path)
        wav = wav.mean(dim=0, keepdim=True)
        if sr != self.sample_rate:
            wav = AF.resample(wav, sr, self.sample_rate)
        wav = self._match_length(wav)
        wav = self._codec_augment(wav)
        label_tensor = torch.tensor(label, dtype=torch.float32)
        return wav.squeeze(0), label_tensor
