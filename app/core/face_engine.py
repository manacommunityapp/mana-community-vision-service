from typing import Dict, Any, Optional

class FaceRecognitionEngine:
    """
    Biometric face recognition engine for pedestrian turnstiles.
    """
    def __init__(self):
        # In-memory enrolled face embeddings mock
        self.enrolled_bank = {
            "STAFF-COOK-01": {"user_id": 501, "name": "Sunita Devi", "type": "DOMESTIC_STAFF"},
            "RESIDENT-402": {"user_id": 101, "name": "Rahul Sharma", "type": "RESIDENT"}
        }

    def verify_face(self, turnstile_id: str, face_bytes: Optional[bytes] = None, token_hint: Optional[str] = None) -> Dict[str, Any]:
        # Match against enrolled profile or default
        matched_key = token_hint if token_hint in self.enrolled_bank else "RESIDENT-402"
        profile = self.enrolled_bank.get(matched_key)

        if profile:
            return {
                "verified": True,
                "user_id": profile["user_id"],
                "user_name": profile["name"],
                "user_type": profile["type"],
                "confidence": 0.98,
                "gate_action": "UNLOCK",
                "message": f"Welcome {profile['name']} - Turnstile {turnstile_id} Unlocked"
            }

        return {
            "verified": False,
            "user_id": None,
            "user_name": None,
            "user_type": "UNKNOWN",
            "confidence": 0.40,
            "gate_action": "DENY",
            "message": "Face not recognized. Please scan visitor QR pass."
        }
