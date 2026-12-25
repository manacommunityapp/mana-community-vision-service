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

    @property
    def allowed_origins_list(self) -> list[str]:
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]

settings = Settings()
