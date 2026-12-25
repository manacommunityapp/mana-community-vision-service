from hmac import compare_digest
from fastapi import Header, HTTPException, status
from app.config import settings


def require_vision_auth(
    authorization: str | None = Header(default=None),
    x_api_key: str | None = Header(default=None),
) -> None:
    """Enforces API key or bearer auth on gate/turnstile vision endpoints."""
    configured = (settings.anpr_api_key or "").strip()
    is_prod = settings.environment.lower() in {"prod", "production", "staging"}

    if is_prod and not configured:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Vision service API key is not configured.",
        )

    if not configured:
        return

    token = ""
    if x_api_key:
        token = x_api_key.strip()
    elif authorization and authorization.lower().startswith("bearer "):
        token = authorization[7:].strip()

    if not token or not compare_digest(token, configured):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing vision service credentials.",
        )
