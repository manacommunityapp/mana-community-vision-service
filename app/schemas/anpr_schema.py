from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import datetime

class PlateRecognitionRequest(BaseModel):
    image_base64: Optional[str] = None
    gate_id: str = Field(default="GATE_MAIN_IN", description="Identifier of the physical entry/exit gate")
    direction: str = Field(default="ENTRY", description="ENTRY or EXIT")
    community_id: int = Field(default=1, description="Tenant community ID")

class BoundingBox(BaseModel):
    x: int
    y: int
    width: int
    height: int

class PlateRecognitionResponse(BaseModel):
    plate_number: str
    normalized_plate: str
    confidence: float
    is_valid_format: bool
    plate_format: str  # STANDARD, BH_SERIES, COMMERCIAL, ELECTRIC, UNKNOWN
    state_code: Optional[str] = None
    bbox: Optional[BoundingBox] = None
    action_decision: str = "OPEN"  # OPEN, HOLD, DENY
    recognised_at: str
    processing_time_ms: float
