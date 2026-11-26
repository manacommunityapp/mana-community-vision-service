from pydantic import BaseModel, Field
from typing import Optional, List

class FaceVerificationRequest(BaseModel):
    face_image_base64: str
    turnstile_id: str = Field(..., description="Unique turnstile identifier, e.g. TST-BLOCK-A")
    community_id: int = Field(default=1)
    direction: str = Field(default="IN", description="IN or OUT")

class FaceVerificationResponse(BaseModel):
    verified: bool
    user_id: Optional[int] = None
    user_name: Optional[str] = None
    user_type: Optional[str] = None  # RESIDENT, DOMESTIC_STAFF, VISITOR, UNKNOWN
    confidence: float
    gate_action: str  # UNLOCK, DENY, REQUIRE_PIN
    message: str
