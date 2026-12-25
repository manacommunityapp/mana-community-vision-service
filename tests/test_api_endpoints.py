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


def test_fail_closed_without_match_or_in_production(monkeypatch):
    from app.config import settings

    resp_unknown = client.post(
        "/api/v1/vision/turnstile/verify",
        json={"face_image_base64": "dummy", "turnstile_id": "TST-BLOCK-A", "community_id": 1, "direction": "IN"},
    )
    assert resp_unknown.status_code == 200
    assert resp_unknown.json()["verified"] is False
    assert resp_unknown.json()["gate_action"] == "DENY"

    resp_empty_plate = client.post(
        "/api/v1/vision/anpr/recognize",
        json={"gate_id": "GATE_MAIN_IN", "direction": "ENTRY", "community_id": 1},
    )
    assert resp_empty_plate.status_code == 200
    assert resp_empty_plate.json()["is_valid_format"] is False
    assert resp_empty_plate.json()["action_decision"] == "HOLD"

    monkeypatch.setattr(settings, "environment", "production")
    monkeypatch.setattr(settings, "anpr_api_key", "prod-secret")
    assert client.post("/api/v1/vision/turnstile/verify", json={"face_image_base64": "d", "turnstile_id": "T1", "community_id": 1, "direction": "IN"}).status_code == 401
    assert client.post(
        "/api/v1/vision/anpr/recognize?plate_text_override=KA01AB1234",
        json={"gate_id": "G1", "direction": "ENTRY", "community_id": 1},
        headers={"X-API-Key": "prod-secret"},
    ).status_code == 403
