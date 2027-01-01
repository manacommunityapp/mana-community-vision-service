from pydantic import ConfigDict
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    model_config = ConfigDict(env_file=".env", extra="ignore")

    app_name: str = "mana-community-vision-service"
    environment: str = "development"
    debug: bool = False
    port: int = 8089
    host: str = "0.0.0.0"

    backend_base_url: str = "http://localhost:8080"
    anpr_webhook_path: str = "api/parking/anpr/webhook"
    anpr_api_key: str = ""
    allowed_origins: str = "http://localhost:3000,http://localhost:5173"

    cooldown_seconds: int = 10
    min_confidence_threshold: float = 0.70
    min_liveness_score: float = 0.60
    # Required on every face request. In production, face endpoints refuse to run without it.
    vision_service_key: str = ""

    # Face models (scripts/fetch_models.py installs them here).
    face_model_dir: str = "models"
    face_detect_score_threshold: float = 0.85
    face_min_size_px: int = 80
    # SFace cosine similarity. The model authors' same-person cut-off is 0.363; gate and
    # attendance use start stricter. Calibrate on your own enrolment photos before changing.
    face_match_threshold: float = 0.42
    # The best person must beat the next person by this much, or nobody is matched.
    face_match_margin: float = 0.06

    @property
    def allowed_origins_list(self) -> list[str]:
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]

settings = Settings()
