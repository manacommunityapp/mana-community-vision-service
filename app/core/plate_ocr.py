import time
from typing import Dict, Any, Optional
from app.core.plate_normalizer import IndianPlateNormalizer
from app.core.plate_detector import PlateDetector

class PlateOcrEngine:
    def __init__(self):
        self.normalizer = IndianPlateNormalizer()
        self.detector = PlateDetector()

    def process_plate_image(self, raw_plate_text: Optional[str] = None, image_bytes: Optional[bytes] = None) -> Dict[str, Any]:
        start_time = time.time()

        extracted_text = (raw_plate_text or "").strip()
        if not extracted_text:
            duration_ms = (time.time() - start_time) * 1000
            return {
                "plate_number": "",
                "normalized_plate": "",
                "confidence": 0.0,
                "is_valid_format": False,
                "plate_format": "UNKNOWN",
                "state_code": None,
                "bbox": None,
                "action_decision": "HOLD",
                "processing_time_ms": round(duration_ms, 2)
            }

        is_valid, normalized, format_type, state_code = self.normalizer.validate_and_classify(extracted_text)
        
        _, bbox = self.detector.detect_plate_bbox(image_bytes)
        
        confidence = 0.96 if is_valid else 0.65
        decision = "OPEN" if is_valid else "HOLD"
        
        duration_ms = (time.time() - start_time) * 1000
        
        return {
            "plate_number": extracted_text,
            "normalized_plate": normalized,
            "confidence": confidence,
            "is_valid_format": is_valid,
            "plate_format": format_type,
            "state_code": state_code,
            "bbox": bbox,
            "action_decision": decision,
            "processing_time_ms": round(duration_ms, 2)
        }
