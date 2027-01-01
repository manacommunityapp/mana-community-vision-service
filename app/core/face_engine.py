import base64
import hashlib
import logging
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from app.config import settings
from app.core.face_models import (
    EMBEDDING_DIM,
    EMBEDDING_MODEL,
    Detection,
    FaceModelsUnavailable,
    OpenCVFaceModels,
)

logger = logging.getLogger(__name__)

__all__ = ["FaceRecognitionEngine", "FaceModelsUnavailable"]


class FaceRecognitionEngine:
    """
    Face enrolment and matching for turnstiles, kiosks and attendance selfies.

    Identity comes from SFace embeddings (see face_models.py). Liveness is a passive image
    heuristic (sharpness, texture, skin tone, glare): it catches flat, blurry or washed-out
    pictures, not a good photo or video of the person. Treat it as a screen, not proof of
    presence; see docs/FACE_RECOGNITION.md.
    """

    def __init__(self, models=None):
        self.models = models if models is not None else OpenCVFaceModels()

    # ── Image helpers ──────────────────────────────────────────────────────────

    @staticmethod
    def _decode_image(image_b64: str) -> Optional[np.ndarray]:
        if not image_b64 or not isinstance(image_b64, str):
            return None
        payload = image_b64.strip()
        if "," in payload and payload.lower().startswith("data:"):
            payload = payload.split(",", 1)[1]
        try:
            raw = base64.b64decode(payload, validate=True)
        except Exception:
            try:
                raw = base64.b64decode(payload)
            except Exception:
                return None
        if not raw or len(raw) < 32:
            return None
        img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return None
        # Very large frames slow detection without helping it.
        longest = max(img.shape[:2])
        if longest > 1280:
            scale = 1280.0 / longest
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        return img

    @staticmethod
    def _estimate_liveness(bgr_roi: np.ndarray) -> Tuple[float, bool]:
        """Passive screen: sharpness, texture, skin tone in the upper face, screen glare."""
        gray_roi = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2GRAY)
        resized_gray = cv2.resize(gray_roi, (96, 96))
        resized_bgr = cv2.resize(bgr_roi, (96, 96))

        lap_var = float(cv2.Laplacian(resized_gray, cv2.CV_64F).var())
        sharpness_score = min(1.0, lap_var / 140.0)
        std_dev = float(np.std(resized_gray))
        texture_score = min(1.0, std_dev / 38.0)

        ycrcb = cv2.cvtColor(resized_bgr[:56, :], cv2.COLOR_BGR2YCrCb)
        skin_mask = cv2.inRange(
            ycrcb, np.array([0, 130, 75], dtype=np.uint8), np.array([255, 180, 135], dtype=np.uint8)
        )
        skin_ratio = float(np.count_nonzero(skin_mask)) / float(skin_mask.size)
        skin_score = min(1.0, skin_ratio / 0.25) if skin_ratio > 0.03 else 0.25

        hsv = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2HSV)
        glare_ratio = float(np.count_nonzero((hsv[:, :, 2] > 248) & (hsv[:, :, 1] < 18))) / float(
            resized_gray.size
        )
        glare_penalty = max(0.0, (glare_ratio - 0.18) * 1.8)

        score = (0.35 * sharpness_score) + (0.35 * texture_score) + (0.30 * skin_score) - glare_penalty
        score = float(max(0.0, min(0.99, round(score, 4))))
        passes_floor = lap_var >= 12.0 and std_dev >= 8.0
        return score, passes_floor

    @staticmethod
    def _detect_mask(bgr_roi: np.ndarray) -> bool:
        resized = cv2.resize(bgr_roi, (96, 96))
        ycrcb = cv2.cvtColor(resized, cv2.COLOR_BGR2YCrCb)
        skin_mask = cv2.inRange(
            ycrcb, np.array([0, 128, 72], dtype=np.uint8), np.array([255, 185, 138], dtype=np.uint8)
        )
        upper_center = skin_mask[16:44, 22:74]
        lower_center = skin_mask[58:90, 24:72]
        upper_skin = float(np.count_nonzero(upper_center)) / float(upper_center.size)
        lower_skin = float(np.count_nonzero(lower_center)) / float(lower_center.size)
        return upper_skin > 0.25 and lower_skin < (upper_skin * 0.45)

    @staticmethod
    def cosine_similarity(a, b) -> float:
        """Raw cosine similarity in [-1, 1]; 0.0 when the vectors cannot be compared."""
        if a is None or b is None or len(a) == 0 or len(a) != len(b):
            return 0.0
        va = np.asarray(a, dtype=np.float32)
        vb = np.asarray(b, dtype=np.float32)
        denom = float(np.linalg.norm(va) * np.linalg.norm(vb))
        if denom < 1e-8:
            return 0.0
        return float(np.dot(va, vb) / denom)

    @staticmethod
    def hash_embedding(embedding: List[float]) -> str:
        serialized = ",".join(f"{x:.4f}" for x in embedding)
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def _primary_face(self, img: np.ndarray) -> Tuple[Optional[Detection], List[Detection]]:
        faces = self.models.detect(img)
        return (faces[0] if faces else None), faces

    # ── Enrolment ──────────────────────────────────────────────────────────────

    def extract_embedding(self, face_image_base64: str) -> Dict[str, Any]:
        def fail(message, face_detected=False, liveness=0.0, spoof=False, mask=False):
            return {
                "success": False, "face_detected": face_detected, "is_live": False,
                "liveness_score": liveness, "spoof_detected": spoof, "mask_detected": mask,
                "embedding": [], "embedding_hash": None, "embedding_model": None, "message": message,
            }

        img = self._decode_image(face_image_base64)
        if img is None:
            return fail("Invalid or undecodable image payload.")

        face, faces = self._primary_face(img)
        if face is None:
            return fail("No face found. Face the camera in good light.")
        # An enrolment photo must show one person, so no one can enrol a second face by accident.
        if len(faces) > 1 and faces[1].area >= 0.35 * face.area:
            return fail("More than one face in the photo. Only the person enrolling should be visible.", True)
        if min(face.w, face.h) < settings.face_min_size_px:
            return fail("Face is too small. Move closer to the camera.", True)

        roi = img[face.y : face.y + face.h, face.x : face.x + face.w]
        liveness, floor_ok = self._estimate_liveness(roi)
        mask = self._detect_mask(roi)
        if mask:
            return fail("Remove the mask: enrolment needs the whole face.", True, liveness, False, True)
        if not floor_ok or liveness < settings.min_liveness_score:
            return fail(f"Photo looks flat or blurred (score {liveness}). Retake it in good light.",
                        True, liveness, True, mask)

        vec = self.models.embed(img, face)
        embedding = [round(float(x), 6) for x in vec.tolist()]
        return {
            "success": True, "face_detected": True, "is_live": True, "liveness_score": liveness,
            "spoof_detected": False, "mask_detected": False, "embedding": embedding,
            "embedding_hash": self.hash_embedding(embedding), "embedding_model": EMBEDDING_MODEL,
            "message": "Face enrolled.",
        }

    # ── Matching ───────────────────────────────────────────────────────────────

    def match_face(
        self,
        face_image_base64: str,
        turnstile_id: str,
        candidates: List[Dict[str, Any]],
        min_confidence: Optional[float] = None,
        min_liveness: Optional[float] = None,
        simulate_spoof: bool = False,
    ) -> Dict[str, Any]:
        # A caller may ask for stricter thresholds, never looser ones.
        threshold = max(settings.face_match_threshold, min_confidence or 0.0)
        live_cutoff = max(settings.min_liveness_score, min_liveness or 0.0)

        def deny(message, face_detected=True, confidence=0.0, live=False, liveness=0.0, spoof=False, mask=False):
            return {
                "verified": False, "face_detected": face_detected, "candidate_id": None, "user_id": None,
                "user_name": None, "user_type": "UNKNOWN", "unit_number": None,
                "confidence": round(max(0.0, confidence), 4), "is_live": live, "liveness_score": liveness,
                "spoof_detected": spoof, "mask_detected": mask, "gate_action": "DENY", "message": message,
            }

        if simulate_spoof:
            return deny("Simulated spoof: access denied.", spoof=True, liveness=0.22)

        img = self._decode_image(face_image_base64)
        if img is None:
            return deny("Invalid image payload.", face_detected=False)

        face, _ = self._primary_face(img)
        if face is None:
            return deny("No face found in frame.", face_detected=False)
        if min(face.w, face.h) < settings.face_min_size_px:
            return deny("Face is too small. Move closer to the camera.")

        roi = img[face.y : face.y + face.h, face.x : face.x + face.w]
        liveness, floor_ok = self._estimate_liveness(roi)
        mask = self._detect_mask(roi)
        if not floor_ok or liveness < live_cutoff:
            return deny(f"Image looks like a photo or screen (liveness {liveness} below {live_cutoff}).",
                        liveness=liveness, spoof=True, mask=mask)

        compatible = [c for c in candidates if len(c.get("embedding") or []) == EMBEDDING_DIM]
        if not compatible:
            message = ("This face was registered with an older version of face matching. "
                       "Register the face again.") if candidates else "No enrolled faces to compare against."
            return deny(message, live=True, liveness=liveness, mask=mask)

        probe = self.models.embed(img, face)

        # Best score per person: one person may have more than one enrolment.
        best_per_user: Dict[Any, Tuple[float, Dict[str, Any]]] = {}
        for cand in compatible:
            score = self.cosine_similarity(probe, cand["embedding"])
            key = cand.get("user_id")
            if key not in best_per_user or score > best_per_user[key][0]:
                best_per_user[key] = (score, cand)
        ranked = sorted(best_per_user.values(), key=lambda t: t[0], reverse=True)
        best_score, best = ranked[0]
        runner_up = ranked[1][0] if len(ranked) > 1 else None

        if best_score < threshold:
            return deny("Face not recognised.", confidence=best_score, live=True, liveness=liveness, mask=mask)
        if runner_up is not None and best_score - runner_up < settings.face_match_margin:
            # Two people look about equally alike: let no one in rather than the wrong one.
            return deny("Face is too close to more than one enrolled person. Try again or check in another way.",
                        confidence=best_score, live=True, liveness=liveness, mask=mask)

        return {
            "verified": True, "face_detected": True, "candidate_id": best.get("candidate_id"),
            "user_id": best["user_id"], "user_name": best["person_name"],
            "user_type": best.get("person_type", "RESIDENT"), "unit_number": best.get("unit_number"),
            "confidence": round(best_score, 4), "is_live": True, "liveness_score": liveness,
            "spoof_detected": False, "mask_detected": mask, "gate_action": "UNLOCK",
            "message": f"Verified {best['person_name']} at {turnstile_id}",
        }
