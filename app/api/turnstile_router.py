from fastapi import APIRouter, Depends, HTTPException, Query, status
from app.schemas.turnstile_schema import FaceVerificationRequest, FaceVerificationResponse
from app.core.face_engine import FaceRecognitionEngine
from app.config import settings
from app.security import require_vision_auth

router = APIRouter(
    prefix="/api/v1/vision/turnstile",
    tags=["Turnstile"],
    dependencies=[Depends(require_vision_auth)],
)
face_engine = FaceRecognitionEngine()

@router.post("/verify", response_model=FaceVerificationResponse)
def verify_face(
    req: FaceVerificationRequest,
    token_hint: str = Query(None, description="Optional user token hint for testing matching")
):
    if token_hint and settings.environment.lower() in {"prod", "production", "staging"}:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="token_hint override is disabled in production environments.",
        )
    result = face_engine.verify_face(turnstile_id=req.turnstile_id, token_hint=token_hint)
    return FaceVerificationResponse(**result)
