from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.config import settings
from app.api.health_router import router as health_router
from app.api.anpr_router import router as anpr_router
from app.api.turnstile_router import router as turnstile_router

app = FastAPI(
    title="Mana Community Edge Vision Microservice",
    description="High-performance ANPR for Indian Number Plates and Pedestrian Turnstile Biometric Face Recognition",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health_router)
app.include_router(anpr_router)
app.include_router(turnstile_router)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host=settings.host, port=settings.port, reload=True)
