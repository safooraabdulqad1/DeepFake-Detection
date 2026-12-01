from dataclasses import dataclass
from pathlib import Path


@dataclass
class DatasetPaths:
    # Root directories – update these to match your local layout
    faceforensics_root: Path = Path(
        r"C:\Users\MSI\Desktop\projects\deepfake new\datasets\FaceForensics\FaceForensics++_C23"
    )
    celeb_root: Path = Path(
        r"C:\Users\MSI\Desktop\projects\deepfake new\datasets\Celeb"
    )
    dfdc_root: Path = Path(
        r"C:\Users\MSI\Desktop\projects\deepfake new\datasets\deepfake-detection-challenge"
    )

    # DFDC metadata: use the provided sample_submission.csv
    # which has filename,label and lives next to train_sample_videos/
    dfdc_metadata_csv: Path = Path(
        r"C:\Users\MSI\Desktop\projects\deepfake new\datasets\deepfake-detection-challenge\sample_submission.csv"
    )
    audio_root: Path = Path(
        r"C:\Users\MSI\Desktop\projects\deepfake new\datasets\AudioDeepfake"
    )
    audio_metadata_csv: Path = Path(
        r"C:\Users\MSI\Desktop\projects\deepfake new\datasets\AudioDeepfake\metadata.csv"
    )
    # ASVspoof 2019 LA: folder containing ASVspoof2019_LA_cm_protocols, *_LA_train, *_LA_dev
    asvspoof_la_root: Path = Path(
        r"C:\Users\MSI\Desktop\projects\deepfake new\datasets\ASVspoof\LA\LA"
    )


@dataclass
class TrainingConfig:
    image_size: int = 224
    batch_size: int = 32
    num_workers: int = 4
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    max_epochs: int = 20


@dataclass
class VideoConfig:
    fps: int = 5
    sequence_length: int = 16


@dataclass
class AudioConfig:
    sample_rate: int = 16000
    clip_seconds: float = 6.0
    xlsr_model_name: str = "facebook/wav2vec2-xls-r-300m"
    conformer_dim: int = 256
    conformer_heads: int = 4
    conformer_layers: int = 2
    codec_aug_prob: float = 0.6


paths = DatasetPaths()
train_cfg = TrainingConfig()
video_cfg = VideoConfig()
audio_cfg = AudioConfig()

