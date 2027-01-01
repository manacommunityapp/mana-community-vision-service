from fastapi import APIRouter
from app.config import settings

router = APIRouter(tags=["Health"])

@router.get("/health")
def health_check():
    from app.api.turnstile_router import face_engine

    return {
        "status": "UP",
        "service": settings.app_name,
        "environment": settings.environment,
        "face_models": face_engine.models.status(),
    }
