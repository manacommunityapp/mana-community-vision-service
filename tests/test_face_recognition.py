"""
Face enrolment and matching rules, with the models replaced by a stand-in so each rule can be
checked exactly. tests/test_face_models_real.py runs the real models on real photos.
"""
import base64

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.api import turnstile_router
from app.config import settings
from app.core.face_engine import FaceRecognitionEngine
from app.core.face_models import EMBEDDING_DIM, Detection, OpenCVFaceModels
from app.main import app

client = TestClient(app)
EXTRACT = "/api/v1/vision/turnstile/extract"
MATCH = "/api/v1/vision/turnstile/match"


def unit(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v)


def person(seed):
    return unit(np.random.default_rng(seed).normal(size=EMBEDDING_DIM))


def near(vec, cos, seed=0):
    """A unit vector with cosine similarity `cos` to `vec`."""
    other = np.random.default_rng(1000 + seed).normal(size=EMBEDDING_DIM)
    other = unit(other - np.dot(other, vec) * vec)
    return unit(cos * vec + np.sqrt(1 - cos * cos) * other)


def textured_image(flat=False, size=240):
    """A photo-like frame: skin-toned region with fine texture (or a flat grey card)."""
    rng = np.random.default_rng(7)
    img = np.full((size, size, 3), (120, 120, 120), dtype=np.uint8)
    if not flat:
        cv2.ellipse(img, (size // 2, size // 2), (70, 90), 0, 0, 360, (135, 170, 212), -1)
        noise = rng.integers(-40, 41, size=img.shape, dtype=np.int16)
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return base64.b64encode(buf.tobytes()).decode("ascii")


class FakeModels:
    def __init__(self, faces=None, probe=None):
        self.faces = faces if faces is not None else [Detection(40, 20, 160, 200, 0.98, np.zeros(15))]
        self.probe = probe if probe is not None else person(1)

    def detect(self, bgr):
        return list(self.faces)

    def embed(self, bgr, face):
        return self.probe

    def status(self):
        return "ready"


@pytest.fixture
def models(monkeypatch):
    fake = FakeModels()
    monkeypatch.setattr(turnstile_router, "face_engine", FaceRecognitionEngine(models=fake))
    return fake


def candidate(user_id, vec, name=None):
    return {"user_id": user_id, "person_name": name or f"Person {user_id}", "embedding": [float(x) for x in vec]}


def match(cands, **extra):
    resp = client.post(MATCH, json={"face_image_base64": textured_image(), "turnstile_id": "TST-1",
                                    "candidates": cands, **extra})
    assert resp.status_code == 200, resp.text
    return resp.json()


# ── Enrolment ──────────────────────────────────────────────────────────────────

def test_enrolment_returns_a_normalised_sface_embedding(models):
    data = client.post(EXTRACT, json={"face_image_base64": textured_image()}).json()
    assert data["success"] is True, data["message"]
    assert data["embedding_model"] == "sface_2021dec"
    assert len(data["embedding"]) == EMBEDDING_DIM
    assert abs(np.linalg.norm(data["embedding"]) - 1.0) < 1e-3
    assert data["embedding_hash"]


def test_enrolment_refuses_two_faces(models):
    models.faces = [Detection(10, 10, 120, 140, 0.97, np.zeros(15)), Detection(130, 20, 100, 120, 0.96, np.zeros(15))]
    data = client.post(EXTRACT, json={"face_image_base64": textured_image()}).json()
    assert data["success"] is False and "More than one face" in data["message"]


def test_enrolment_refuses_a_small_face(models):
    models.faces = [Detection(100, 100, 40, 48, 0.95, np.zeros(15))]
    data = client.post(EXTRACT, json={"face_image_base64": textured_image()}).json()
    assert data["success"] is False and "too small" in data["message"]


def test_enrolment_refuses_no_face(models):
    models.faces = []
    data = client.post(EXTRACT, json={"face_image_base64": textured_image()}).json()
    assert data["success"] is False and data["face_detected"] is False


def test_enrolment_refuses_a_flat_card(models):
    data = client.post(EXTRACT, json={"face_image_base64": textured_image(flat=True)}).json()
    assert data["success"] is False and data["spoof_detected"] is True


def test_undecodable_image(models):
    data = client.post(EXTRACT, json={"face_image_base64": "not-an-image"}).json()
    assert data["success"] is False and data["face_detected"] is False


# ── Matching ───────────────────────────────────────────────────────────────────

def test_same_person_is_verified(models):
    alice = person(1)
    models.probe = near(alice, 0.70)
    data = match([candidate(11, alice, "Alice"), candidate(12, person(2), "Bob")])
    assert data["verified"] is True and data["gate_action"] == "UNLOCK"
    assert data["user_id"] == 11 and data["user_name"] == "Alice"
    assert data["confidence"] == pytest.approx(0.70, abs=0.01)


def test_different_person_is_denied_without_naming_anyone(models):
    models.probe = person(99)  # a stranger: near-zero similarity to everyone
    data = match([candidate(11, person(1), "Alice"), candidate(12, person(2), "Bob")])
    assert data["verified"] is False and data["gate_action"] == "DENY"
    assert data["user_id"] is None and data["user_name"] is None


def test_just_below_threshold_is_denied(models):
    alice = person(1)
    models.probe = near(alice, settings.face_match_threshold - 0.02)
    assert match([candidate(11, alice)])["verified"] is False


def test_two_similar_people_are_both_denied(models):
    alice = person(1)
    twin = near(alice, 0.60, seed=5)
    models.probe = unit(alice + twin)  # equally like both (about 0.89 each)
    sims = [float(np.dot(models.probe, alice)), float(np.dot(models.probe, twin))]
    assert abs(sims[0] - sims[1]) < settings.face_match_margin  # precondition of this test
    data = match([candidate(11, alice), candidate(12, twin)])
    assert data["verified"] is False and "more than one enrolled person" in data["message"]


def test_several_enrolments_of_one_person_do_not_count_as_a_rival(models):
    alice = person(1)
    models.probe = near(alice, 0.75)
    data = match([candidate(11, alice), candidate(11, near(alice, 0.97, seed=3)), candidate(12, person(2))])
    assert data["verified"] is True and data["user_id"] == 11


def test_a_caller_cannot_loosen_the_threshold(models):
    alice = person(1)
    models.probe = near(alice, 0.30)
    assert match([candidate(11, alice)], min_confidence=0.05)["verified"] is False


def test_a_caller_can_tighten_the_threshold(models):
    alice = person(1)
    models.probe = near(alice, 0.60)
    assert match([candidate(11, alice)], min_confidence=0.80)["verified"] is False


def test_old_hand_made_embeddings_ask_for_re_enrolment(models):
    legacy = [0.0625] * 256  # the previous 256-number fingerprint
    data = match([candidate(11, legacy)])
    assert data["verified"] is False and "Register the face again" in data["message"]


def test_flat_card_is_denied_as_spoof(models):
    resp = client.post(MATCH, json={"face_image_base64": textured_image(flat=True), "turnstile_id": "TST-1",
                                    "candidates": [candidate(11, person(1))]})
    data = resp.json()
    assert data["verified"] is False and data["spoof_detected"] is True


def test_simulated_spoof_always_denies(models):
    resp = client.post("/api/v1/vision/turnstile/verify?simulate_spoof=true",
                       json={"face_image_base64": textured_image(), "turnstile_id": "TST-1"})
    assert resp.json()["verified"] is False and resp.json()["spoof_detected"] is True


# ── Failing closed ─────────────────────────────────────────────────────────────

def test_missing_models_answer_503(monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "face_model_dir", str(tmp_path))
    monkeypatch.setattr(turnstile_router, "face_engine", FaceRecognitionEngine(models=OpenCVFaceModels()))
    resp = client.post(EXTRACT, json={"face_image_base64": textured_image()})
    assert resp.status_code == 503
    assert "not installed" in resp.json()["detail"]
    assert client.get("/health").json()["face_models"].startswith("unavailable")


def test_altered_model_file_answers_503(monkeypatch, tmp_path):
    from app.core.face_models import MODEL_FILES

    for spec in MODEL_FILES.values():
        (tmp_path / spec["name"]).write_bytes(b"not the model")
    monkeypatch.setattr(settings, "face_model_dir", str(tmp_path))
    monkeypatch.setattr(turnstile_router, "face_engine", FaceRecognitionEngine(models=OpenCVFaceModels()))
    resp = client.post(EXTRACT, json={"face_image_base64": textured_image()})
    assert resp.status_code == 503 and "checksum" in resp.json()["detail"]


def test_production_without_a_service_key_refuses_face_requests(models, monkeypatch):
    monkeypatch.setattr(settings, "environment", "production")
    monkeypatch.setattr(settings, "vision_service_key", "")
    assert client.post(EXTRACT, json={"face_image_base64": textured_image()}).status_code == 503


def test_wrong_service_key_is_rejected(models, monkeypatch):
    monkeypatch.setattr(settings, "vision_service_key", "s3cret")
    resp = client.post(EXTRACT, json={"face_image_base64": textured_image()},
                       headers={"X-Vision-Service-Key": "wrong"})
    assert resp.status_code == 401
    ok = client.post(EXTRACT, json={"face_image_base64": textured_image()},
                     headers={"X-Vision-Service-Key": "s3cret"})
    assert ok.status_code == 200
