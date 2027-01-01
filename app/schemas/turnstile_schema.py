from pydantic import BaseModel, Field
from typing import Optional, List


class EnrolledCandidate(BaseModel):
    candidate_id: Optional[str] = None
    user_id: int
    person_name: str
    person_type: str = "RESIDENT"
    unit_number: Optional[str] = None
    embedding: List[float]


class ExtractEmbeddingRequest(BaseModel):
    face_image_base64: str


class ExtractEmbeddingResponse(BaseModel):
    success: bool
    face_detected: bool
    is_live: bool
    liveness_score: float
    spoof_detected: bool
    mask_detected: bool
    embedding: List[float] = Field(default_factory=list)
    embedding_hash: Optional[str] = None
    embedding_model: Optional[str] = None
    message: str


class MatchFaceRequest(BaseModel):
    face_image_base64: str
    turnstile_id: str = Field(..., description="Unique turnstile identifier, e.g. TST-BLOCK-A")
    community_id: int = Field(default=1)
    # Leave unset to use the service's calibrated face_match_threshold / min_liveness_score.
    min_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    min_liveness: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    candidates: List[EnrolledCandidate] = Field(default_factory=list)


class FaceVerificationRequest(BaseModel):
    face_image_base64: str
    turnstile_id: str = Field(..., description="Unique turnstile identifier, e.g. TST-BLOCK-A")
    community_id: int = Field(default=1)
    direction: str = Field(default="IN", description="IN or OUT")
    candidates: List[EnrolledCandidate] = Field(default_factory=list)


class FaceVerificationResponse(BaseModel):
    verified: bool
    face_detected: bool = True
    candidate_id: Optional[str] = None
    user_id: Optional[int] = None
    user_name: Optional[str] = None
    user_type: Optional[str] = None
    unit_number: Optional[str] = None
    confidence: float
    is_live: bool = True
    liveness_score: float = 0.0
    spoof_detected: bool = False
    mask_detected: bool = False
    gate_action: str  # UNLOCK, DENY, REQUIRE_PIN
    message: str
