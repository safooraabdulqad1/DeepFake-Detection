from typing import List, Tuple

import torch
from facenet_pytorch import MTCNN
from PIL import Image


class FaceDetector:
    """
    Wrapper around MTCNN for face detection and alignment.
    """

    def __init__(self, image_size: int = 224, device: str = "cuda" if torch.cuda.is_available() else "cpu"):
        self.image_size = image_size
        self.device = device
        self.mtcnn = MTCNN(image_size=image_size, margin=20, post_process=True, device=device)

    def detect_and_crop(self, image: Image.Image) -> List[Image.Image]:
        """
        Detect and align faces in a PIL image.

        Returns a list of cropped face images (PIL).
        """
        boxes, _ = self.mtcnn.detect(image)
        if boxes is None:
            return []

        faces: List[Image.Image] = []
        for box in boxes:
            x1, y1, x2, y2 = [int(v) for v in box]
            x1 = max(x1, 0)
            y1 = max(y1, 0)
            x2 = min(x2, image.width)
            y2 = min(y2, image.height)
            if x2 <= x1 or y2 <= y1:
                continue
            crop = image.crop((x1, y1, x2, y2))
            crop = crop.resize((self.image_size, self.image_size), Image.BILINEAR)
            faces.append(crop)
        return faces

    def detect_single_face(self, image: Image.Image) -> Image.Image | None:
        """
        Convenience method to return the first detected face, or None.
        """
        faces = self.detect_and_crop(image)
        return faces[0] if faces else None

