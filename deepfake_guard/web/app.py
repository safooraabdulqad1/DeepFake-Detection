"""
Flask application: landing page + multimodal detection UI.

Run from project root:

    python -m deepfake_guard.web.app

Default port 3000 (override with PORT=...).
"""

from __future__ import annotations

import os
import tempfile
import uuid
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from werkzeug.utils import secure_filename

from .inference_service import run_audio_inference, run_image_inference, run_video_inference

ALLOWED = {
    "image": {".png", ".jpg", ".jpeg", ".webp", ".bmp"},
    "video": {".mp4", ".avi", ".mov", ".mkv", ".webm"},
    "audio": {".wav", ".flac", ".mp3", ".ogg", ".m4a"},
}


def create_app() -> Flask:
    web_dir = Path(__file__).resolve().parent
    app = Flask(
        __name__,
        template_folder=str(web_dir / "templates"),
        static_folder=str(web_dir / "static"),
    )
    app.config["SECRET_KEY"] = os.environ.get("FLASK_SECRET_KEY", "dev-deepfake-guard-change-me")
    app.config["MAX_CONTENT_LENGTH"] = int(os.environ.get("MAX_UPLOAD_MB", "500")) * 1024 * 1024

    upload_env = os.environ.get("DEEPFAKE_UPLOAD_DIR", "").strip()
    if upload_env:
        upload_root = Path(upload_env)
    else:
        upload_root = Path(tempfile.gettempdir()) / "deepfake_guard_uploads"
    upload_root.mkdir(parents=True, exist_ok=True)
    app.config["UPLOAD_FOLDER"] = str(upload_root)

    @app.get("/")
    def landing():
        return render_template("landing.html")

    @app.get("/app")
    def app_page():
        return render_template("app.html")

    @app.post("/api/predict/<modality>")
    def api_predict(modality: str):
        modality = modality.lower()
        if modality not in ALLOWED:
            return jsonify(ok=False, error="Unknown modality."), 400

        f = request.files.get("file")
        if f is None or not f.filename:
            return jsonify(ok=False, error="No file uploaded."), 400

        raw_name = secure_filename(f.filename)
        suffix = Path(raw_name).suffix.lower()
        if suffix not in ALLOWED[modality]:
            return jsonify(
                ok=False,
                error=f"Invalid extension for {modality}. Allowed: {', '.join(sorted(ALLOWED[modality]))}",
            ), 400

        save_path = Path(app.config["UPLOAD_FOLDER"]) / f"{uuid.uuid4().hex}{suffix}"

        try:
            f.save(str(save_path))
            if modality == "image":
                out = run_image_inference(str(save_path))
            elif modality == "video":
                out = run_video_inference(str(save_path))
            else:
                out = run_audio_inference(str(save_path))
        except Exception as e:
            out = {"ok": False, "error": str(e)}
        finally:
            save_path.unlink(missing_ok=True)

        status = 200 if out.get("ok") else 400
        return jsonify(out), status

    return app


app = create_app()


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "3000"))
    app.run(host=os.environ.get("FLASK_HOST", "127.0.0.1"), port=port, debug=os.environ.get("FLASK_DEBUG") == "1")
