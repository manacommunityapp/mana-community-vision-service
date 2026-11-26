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
    anpr_api_key: str = "mana_anpr_secret_key_2026"

    cooldown_seconds: int = 10
    min_confidence_threshold: float = 0.70

settings = Settings()
