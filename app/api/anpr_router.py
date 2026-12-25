from fastapi import APIRouter, Depends, HTTPException, Query, status
from app.schemas.anpr_schema import PlateRecognitionRequest, PlateRecognitionResponse
from app.core.plate_ocr import PlateOcrEngine
from app.config import settings
from app.security import require_vision_auth
from datetime import datetime, timezone

router = APIRouter(
    prefix="/api/v1/vision/anpr",
    tags=["ANPR"],
    dependencies=[Depends(require_vision_auth)],
)
ocr_engine = PlateOcrEngine()

@router.post("/recognize", response_model=PlateRecognitionResponse)
def recognize_plate(
    req: PlateRecognitionRequest,
    plate_text_override: str = Query(None, description="Optional raw plate text for testing OCR parser")
):
    if plate_text_override and settings.environment.lower() in {"prod", "production", "staging"}:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="plate_text_override is disabled in production environments.",
        )
    result = ocr_engine.process_plate_image(raw_plate_text=plate_text_override)
    return PlateRecognitionResponse(
        plate_number=result["plate_number"],
        normalized_plate=result["normalized_plate"],
        confidence=result["confidence"],
        is_valid_format=result["is_valid_format"],
        plate_format=result["plate_format"],
        state_code=result["state_code"],
        bbox=result["bbox"],
        action_decision=result["action_decision"],
        recognised_at=datetime.now(timezone.utc).isoformat(),
        processing_time_ms=result["processing_time_ms"]
    )
