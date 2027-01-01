"""
The real YuNet + SFace models on real photos. Skipped unless the models are installed
(python scripts/fetch_models.py). The photo checks also need FACE_TEST_PHOTOS: a folder with
one sub-folder per person, each holding two or more photos of that person:

    FACE_TEST_PHOTOS/
        person_a/1.jpg, 2.jpg
        person_b/1.jpg, 2.jpg

Use photos you have consent to use (for example of the team, or a public research set such
as LFW). Keep them out of the repository.
"""
import base64
import itertools
import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.config import settings
from app.core.face_engine import FaceRecognitionEngine
from app.core.face_models import OpenCVFaceModels

models = OpenCVFaceModels()
pytestmark = pytest.mark.skipif(models.status() != "ready", reason="face models not installed")

PHOTOS = os.environ.get("FACE_TEST_PHOTOS")
needs_photos = pytest.mark.skipif(not PHOTOS or not Path(PHOTOS).is_dir(), reason="FACE_TEST_PHOTOS not set")


def b64(img):
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return base64.b64encode(buf.tobytes()).decode("ascii")


def test_a_drawn_cartoon_face_is_not_a_face():
    """The old engine accepted a skin-coloured oval with two dots as a face."""
    img = np.full((240, 240, 3), (210, 210, 210), dtype=np.uint8)
    cv2.ellipse(img, (120, 120), (68, 86), 0, 0, 360, (135, 170, 212), -1)
    cv2.circle(img, (93, 108), 5, (30, 25, 25), -1)
    cv2.circle(img, (147, 108), 5, (30, 25, 25), -1)
    cv2.ellipse(img, (120, 158), (18, 6), 0, 0, 180, (80, 75, 150), 3)
    data = FaceRecognitionEngine(models=models).extract_embedding(b64(img))
    assert data["face_detected"] is False


def _people():
    people = {}
    for d in sorted(Path(PHOTOS).iterdir()):
        files = sorted(p for p in d.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}) if d.is_dir() else []
        if len(files) >= 2:
            people[d.name] = files
    return people


def _embeddings():
    out = {}
    for name, files in _people().items():
        vecs = []
        for f in files:
            img = cv2.imread(str(f))
            faces = models.detect(img) if img is not None else []
            if faces:
                vecs.append(models.embed(img, faces[0]))
        if len(vecs) >= 2:
            out[name] = vecs
    return out


@needs_photos
def test_same_person_scores_above_threshold_and_different_people_below():
    emb = _embeddings()
    assert len(emb) >= 2, "need at least two people with two usable photos each"
    same = [float(np.dot(a, b)) for vecs in emb.values() for a, b in itertools.combinations(vecs, 2)]
    diff = [float(np.dot(a, b)) for (_, va), (_, vb) in itertools.combinations(emb.items(), 2)
            for a in va for b in vb]
    print(f"\nsame person: min {min(same):.3f} mean {np.mean(same):.3f} | "
          f"different: max {max(diff):.3f} mean {np.mean(diff):.3f} | threshold {settings.face_match_threshold}")
    assert min(same) >= settings.face_match_threshold
    assert max(diff) < settings.face_match_threshold
