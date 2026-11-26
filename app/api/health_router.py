from fastapi import APIRouter
from app.config import settings

router = APIRouter(tags=["Health"])

@router.get("/health")
def health_check():
    return {
        "status": "UP",
        "service": settings.app_name,
        "environment": settings.environment
    }
