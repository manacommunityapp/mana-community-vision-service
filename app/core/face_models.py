"""
Face detection and recognition models.

Detection: YuNet (OpenCV Zoo, MIT licence). Recognition: SFace (OpenCV Zoo, Apache 2.0),
a 128-dimension face embedding trained for identity. Both run through OpenCV's own
FaceDetectorYN / FaceRecognizerSF, so no other inference runtime is needed.

The model files are fetched at image build time by scripts/fetch_models.py and checked
against the SHA-256 values below before they are loaded. If they are missing or altered,
face endpoints answer 503 rather than fall back to anything weaker.
"""
import hashlib
import logging
import os
import threading
from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np

from app.config import settings

logger = logging.getLogger(__name__)

# Pinned to opencv/opencv_zoo commit 48b10fa505aeb51fbd127fc60a5c660040e823b7 (Git LFS object ids).
MODEL_FILES = {
    "detector": {
        "name": "face_detection_yunet_2023mar.onnx",
        "repo_path": "models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
        "sha256": "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        "size": 232589,
    },
    "recognizer": {
        "name": "face_recognition_sface_2021dec.onnx",
        "repo_path": "models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
        "sha256": "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
        "size": 38696353,
    },
}
EMBEDDING_MODEL = "sface_2021dec"
EMBEDDING_DIM = 128


class FaceModelsUnavailable(RuntimeError):
    """The face models are not installed or failed their checksum."""


@dataclass
class Detection:
    x: int
    y: int
    w: int
    h: int
    score: float
    raw: np.ndarray  # YuNet row: box, 5 landmarks, score (15 floats); used to align the crop

    @property
    def area(self) -> int:
        return self.w * self.h


def sha256_of(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def model_path(kind: str) -> str:
    return os.path.join(settings.face_model_dir, MODEL_FILES[kind]["name"])


class OpenCVFaceModels:
    """YuNet + SFace. Loaded once, on first use, after the checksums pass."""

    def __init__(self):
        self._lock = threading.Lock()
        self._detector = None
        self._recognizer = None
        self._error: Optional[str] = None

    def _load(self) -> None:
        if self._recognizer is not None:
            return
        with self._lock:
            if self._recognizer is not None:
                return
            for kind, spec in MODEL_FILES.items():
                path = model_path(kind)
                if not os.path.isfile(path):
                    self._error = f"{spec['name']} is not installed (run scripts/fetch_models.py)"
                    raise FaceModelsUnavailable(self._error)
                if sha256_of(path) != spec["sha256"]:
                    self._error = f"{spec['name']} does not match its pinned checksum"
                    raise FaceModelsUnavailable(self._error)
            self._detector = cv2.FaceDetectorYN.create(
                model_path("detector"), "", (320, 320),
                settings.face_detect_score_threshold, 0.3, 5000,
            )
            self._recognizer = cv2.FaceRecognizerSF.create(model_path("recognizer"), "")
            self._error = None
            logger.info("Face models loaded: YuNet 2023mar + SFace 2021dec")

    def status(self) -> str:
        try:
            self._load()
            return "ready"
        except FaceModelsUnavailable as exc:
            return f"unavailable: {exc}"

    def detect(self, bgr: np.ndarray) -> List[Detection]:
        self._load()
        h, w = bgr.shape[:2]
        with self._lock:  # setInputSize mutates the detector
            self._detector.setInputSize((w, h))
            _, faces = self._detector.detect(bgr)
        if faces is None:
            return []
        found = []
        for row in faces:
            x, y, bw, bh = (int(round(v)) for v in row[:4])
            x, y = max(0, x), max(0, y)
            bw, bh = min(bw, w - x), min(bh, h - y)
            if bw > 0 and bh > 0:
                found.append(Detection(x, y, bw, bh, float(row[14]), row.copy()))
        return sorted(found, key=lambda d: d.area, reverse=True)

    def embed(self, bgr: np.ndarray, face: Detection) -> np.ndarray:
        self._load()
        with self._lock:
            aligned = self._recognizer.alignCrop(bgr, face.raw)
            feature = self._recognizer.feature(aligned)
        vec = np.asarray(feature, dtype=np.float32).flatten()
        norm = float(np.linalg.norm(vec))
        return vec / norm if norm > 1e-8 else vec
