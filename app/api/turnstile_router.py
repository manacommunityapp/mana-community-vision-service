from fastapi import APIRouter, Query
from app.schemas.turnstile_schema import FaceVerificationRequest, FaceVerificationResponse
from app.core.face_engine import FaceRecognitionEngine

router = APIRouter(prefix="/api/v1/vision/turnstile", tags=["Turnstile"])
face_engine = FaceRecognitionEngine()

@router.post("/verify", response_model=FaceVerificationResponse)
def verify_face(
    req: FaceVerificationRequest,
    token_hint: str = Query(None, description="Optional user token hint for testing matching")
):
    result = face_engine.verify_face(turnstile_id=req.turnstile_id, token_hint=token_hint)
    return FaceVerificationResponse(**result)
