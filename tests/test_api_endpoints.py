import pytest
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "UP"
    assert data["service"] == "mana-community-vision-service"

def test_anpr_recognize_standard_plate():
    payload = {
        "gate_id": "GATE_MAIN_IN",
        "direction": "ENTRY",
        "community_id": 1
    }
    response = client.post("/api/v1/vision/anpr/recognize?plate_text_override=KA05MH9999", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["normalized_plate"] == "KA05MH9999"
    assert data["is_valid_format"] is True
    assert data["plate_format"] == "STANDARD"
    assert data["action_decision"] == "OPEN"
    assert data["state_code"] == "KA"

def test_anpr_recognize_bh_series():
    payload = {
        "gate_id": "GATE_MAIN_IN",
        "direction": "ENTRY",
        "community_id": 1
    }
    response = client.post("/api/v1/vision/anpr/recognize?plate_text_override=22BH1234ZZ", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["normalized_plate"] == "22BH1234ZZ"
    assert data["is_valid_format"] is True
    assert data["plate_format"] == "BH_SERIES"
    assert data["action_decision"] == "OPEN"

def test_turnstile_face_verification_resident():
    payload = {
        "face_image_base64": "dummy_base64_data",
        "turnstile_id": "TST-BLOCK-A",
        "community_id": 1,
        "direction": "IN"
    }
    response = client.post("/api/v1/vision/turnstile/verify?token_hint=RESIDENT-402", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["verified"] is True
    assert data["user_name"] == "Rahul Sharma"
    assert data["user_type"] == "RESIDENT"
    assert data["gate_action"] == "UNLOCK"
