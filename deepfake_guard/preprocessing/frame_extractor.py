from pathlib import Path
from typing import List, Optional

import cv2


def extract_frames(
    video_path: str,
    output_dir: Optional[str] = None,
    fps: int = 5,
) -> List[str]:
    """
    Extract frames from a video at a fixed FPS.

    If output_dir is provided, frames are written to disk and the list of file
    paths is returned. Otherwise, an empty list is returned and this function
    just serves as a template for reading frames with OpenCV.
    """
    video_path = str(video_path)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    orig_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_interval = max(int(round(orig_fps / fps)), 1)

    frame_paths: List[str] = []
    frame_idx = 0
    saved_idx = 0

    if output_dir is not None:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        out_dir = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_interval == 0:
            if out_dir is not None:
                out_path = out_dir / f"frame_{saved_idx:06d}.jpg"
                cv2.imwrite(str(out_path), frame)
                frame_paths.append(str(out_path))
            saved_idx += 1
        frame_idx += 1

    cap.release()
    return frame_paths

