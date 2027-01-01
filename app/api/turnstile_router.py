from hmac import compare_digest
from typing import Optional
from fastapi import APIRouter, Header, HTTPException, Query

from app.config import settings
from app.schemas.turnstile_schema import (
    ExtractEmbeddingRequest,
    ExtractEmbeddingResponse,
    FaceVerificationRequest,
    FaceVerificationResponse,
    MatchFaceRequest,
)
from app.core.face_engine import FaceModelsUnavailable, FaceRecognitionEngine

router = APIRouter(prefix="/api/v1/vision/turnstile", tags=["Turnstile"])
face_engine = FaceRecognitionEngine()


def _check_service_key(provided: Optional[str]) -> None:
    expected = (settings.vision_service_key or "").strip()
    if not expected:
        # Face data must never be served to anyone who can reach the port.
        if settings.environment.lower() in {"prod", "production", "staging"}:
            raise HTTPException(status_code=503, detail="VISION_SERVICE_KEY is not configured")
        return
    if not provided or not compare_digest(provided.strip(), expected):
        raise HTTPException(status_code=401, detail="Invalid vision service key")


def _run(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except FaceModelsUnavailable as exc:
        raise HTTPException(status_code=503, detail=f"Face models unavailable: {exc}")


@router.post("/extract", response_model=ExtractEmbeddingResponse)
def extract_embedding(
    req: ExtractEmbeddingRequest,
    x_vision_service_key: Optional[str] = Header(default=None),
):
    _check_service_key(x_vision_service_key)
    return ExtractEmbeddingResponse(**_run(face_engine.extract_embedding, req.face_image_base64))


@router.post("/match", response_model=FaceVerificationResponse)
def match_face(
    req: MatchFaceRequest,
    x_vision_service_key: Optional[str] = Header(default=None),
):
    _check_service_key(x_vision_service_key)
    result = _run(
        face_engine.match_face,
        face_image_base64=req.face_image_base64,
        turnstile_id=req.turnstile_id,
        candidates=[c.model_dump() for c in req.candidates],
        min_confidence=req.min_confidence,
        min_liveness=req.min_liveness,
    )
    return FaceVerificationResponse(**result)


@router.post("/verify", response_model=FaceVerificationResponse)
def verify_face(
    req: FaceVerificationRequest,
    simulate_spoof: bool = Query(False, description="Always deny, as if a spoof were detected (for testing)"),
    x_vision_service_key: Optional[str] = Header(default=None),
):
    _check_service_key(x_vision_service_key)
    result = _run(
        face_engine.match_face,
        face_image_base64=req.face_image_base64,
        turnstile_id=req.turnstile_id,
        candidates=[c.model_dump() for c in req.candidates],
        simulate_spoof=simulate_spoof,
    )
    return FaceVerificationResponse(**result)
