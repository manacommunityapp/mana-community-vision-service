import httpx
import logging
from app.config import settings

logger = logging.getLogger(__name__)

class WebhookDispatcher:
    @staticmethod
    async def dispatch_anpr_event(community_id: int, payload: dict) -> dict:
        url = f"{settings.backend_base_url.rstrip('/')}/{settings.anpr_webhook_path.lstrip('/')}"
        headers = {
            "X-Community-Id": str(community_id),
            "X-ANPR-API-Key": settings.anpr_api_key,
            "Content-Type": "application/json"
        }
        try:
            async with httpx.AsyncClient(timeout=3.0) as client:
                response = await client.post(url, json=payload, headers=headers)
                return {
                    "status_code": response.status_code,
                    "response": response.json() if response.status_code == 200 else response.text
                }
        except Exception as e:
            logger.warning(f"Webhook dispatch failed to {url}: {e}")
            return {"status": "FAILED", "error": str(e)}
