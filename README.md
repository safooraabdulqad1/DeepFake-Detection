DeepFake Guard – Multimodal Deepfake Detection
==============================================

This project implements the **DeepFake Guard – Proposed System** with three detection pipelines:

- **Image deepfake detection** using tensor-based DCT features and dual-stream CNN analysis.
- **Video deepfake detection** using dual-stream spatial + Fourier features with temporal modeling (CNN + BiLSTM).
- **Audio deepfake detection** using an XLS-R frontend, Conformer encoder, ATP-style temporal pooling, and codec-robust training signals.

Project structure
-----------------

deepfake_guard/

- datasets/
  - faceforensics_loader.py
  - celeb_loader.py
  - dfdc_loader.py
  - audio_loader.py
- preprocessing/
  - frame_extractor.py
  - face_detector.py
  - dct_features.py
  - fft_features.py
  - video_preprocessor.py
- models/
  - cnn_backbone.py
  - image_model.py
  - video_model.py
  - audio_model.py
- training/
  - train_image_model.py
  - train_video_model.py
  - train_audio_model.py
- inference/
  - predict_image.py
  - predict_video.py
  - predict_audio.py
- utils/
  - config.py
  - metrics.py
- web/
  - app.py (Flask UI)
  - inference_service.py
  - templates/, static/
- main.py

Key design choices
------------------

- **Backbone CNN**: `EfficientNet-B4` (via `timm`) for both image and video pipelines.
- **Image model**:
  - Dual-stream architecture with:
    - Spatial texture stream (RGB image).
    - Frequency stream (DCT-based features).
  - Feature fusion via concatenation and final fully connected classifier with sigmoid output.
- **Video model**:
  - Frame extraction at **5 fps**.
  - Face detection and alignment using MTCNN (from `facenet-pytorch`).
  - Per-frame dual features:
    - Spatial stream: RGB frame features with EfficientNet-B4.
    - Spectral stream: log FFT magnitude features with EfficientNet-B4.
  - Feature fusion per frame and temporal modeling via **BiLSTM**.
- **Audio model**:
  - XLS-R (`facebook/wav2vec2-xls-r-300m`) frontend for frame-level audio embeddings.
  - Conformer-based temporal encoder.
  - ATP-style attention pooling over time.
  - Auxiliary codec discriminator head and codec-robust waveform augmentations.

Proposed-system alignment checklist
-----------------------------------

- **Image (tensor DCT + multi-scale + dual-stream CNN): Implemented.**
- **Video (inverse-ISP/Fourier intent): Partially implemented as FFT-on-decoded-video dual stream.**
  - Note: True inverse-ISP requires RAW Bayer sensor data, which Celeb/DFDC MP4 sets do not provide.
- **Audio (DANet-ATP style with XLSR + Conformer + temporal pooling + codec-aware robustness): Implemented.**
- **Performance claims from proposal table** (e.g., 94% AUC/EER benchmarks): not guaranteed by architecture alone; they depend on data, training budget, and hyperparameter tuning.

Datasets
--------

This code assumes the following datasets are already downloaded locally and referenced in `deepfake_guard/utils/config.py`:

- **Image model** (FaceForensics++ C23):
  - `original` → REAL
  - `Deepfakes`, `Face2Face`, `FaceSwap`, `NeuralTextures`, `FaceShifter` → FAKE
- **Video model**:
  - Celeb dataset:
    - `Celeb-real`, `Youtube-real` → REAL
    - `Celeb-synthesis` → FAKE
  - DFDC (deepfake-detection-challenge):
    - `train_sample_videos` with metadata for labels.
- **Audio model** (choose one):
  - **CSV layout**: `audio_root` with WAV/FLAC files and `audio_metadata_csv` (`path,label` relative to `audio_root`; `REAL`/`FAKE` or `0`/`1`).
  - **ASVspoof 2019 LA**: set `paths.asvspoof_la_root` to the folder that contains `ASVspoof2019_LA_cm_protocols`, `ASVspoof2019_LA_train`, and `ASVspoof2019_LA_dev` (typical layout: `ASVspoof/LA/LA/...`). Training uses CM protocol files and resolves `.flac` paths automatically. Run with `--audio_dataset asvspoof_la` or leave `--audio_dataset auto` (uses CSV if the CSV exists, otherwise ASVspoof LA if `cm_protocols` is present).

Installation
------------

1. Create a virtual environment (recommended).
2. Install dependencies:

```bash
pip install -r requirements.txt
```

Configuration
-------------

Edit `deepfake_guard/utils/config.py` to point to your local dataset roots:

- FaceForensics++ C23 root
- Celeb dataset root
- DFDC dataset root and metadata CSV/JSON paths
- Audio: `audio_root` / `audio_metadata_csv` **or** `asvspoof_la_root` for ASVspoof 2019 LA

Training
--------

- **Image model**:

```bash
python -m deepfake_guard.training.train_image_model
```

- **Video model**:

```bash
python -m deepfake_guard.training.train_video_model
```

- **Audio model**:

```bash
python -m deepfake_guard.training.train_audio_model
```

ASVspoof LA example (override root if yours differs):

```bash
python -m deepfake_guard.training.train_audio_model --audio_dataset asvspoof_la --asvspoof_la_root "C:/path/to/ASVspoof/LA/LA" --asvspoof_splits train,dev
```

Inference
---------

- **Single image**:

```bash
python -m deepfake_guard.inference.predict_image --image_path /path/to/image.jpg --checkpoint /path/to/image_model.pth
```

- **Single video**:

```bash
python -m deepfake_guard.inference.predict_video --video_path /path/to/video.mp4 --checkpoint /path/to/video_model.pth
```

- **Single audio**:

```bash
python -m deepfake_guard.inference.predict_audio --audio_path /path/to/audio.wav --checkpoint /path/to/audio_model.pth
```

The main entry point `main.py` provides a simple CLI wrapper that routes to the appropriate predictor.

Web UI (Flask)
--------------

Landing page and a detector page that call the image, video, and audio models via HTTP. **Default port is 3000** (not 5000).

From the **project root**:

```bash
pip install -r requirements.txt
python -m deepfake_guard.web.app
```

Open `http://127.0.0.1:3000/` for the landing page and `http://127.0.0.1:3000/app` for uploads.

Optional environment variables:

- `PORT` — listen port (default `3000`)
- `FLASK_HOST` — default `127.0.0.1`
- `MAX_UPLOAD_MB` — max upload size (default `500`)

Notes
-----

- Code is written in **PyTorch**.
- Evaluation metrics include: Accuracy, Precision, Recall, F1-score, and ROC AUC.
- The implementation is modular so you can swap backbone networks, change sequence lengths, or add new modalities (e.g., audio) later.
