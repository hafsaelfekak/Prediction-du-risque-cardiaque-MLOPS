import json

import pytest
from fastapi.testclient import TestClient

from heart.app import app

PATIENT = {
    "age": 63, "sex": 1, "cp": 4, "trestbps": 145, "chol": 233, "fbs": 1, "restecg": 2,
    "thalach": 150, "exang": 0, "oldpeak": 2.3, "slope": 3, "ca": 0, "thal": 6,
}


@pytest.fixture
def client(artifacts, tmp_path, monkeypatch):
    monkeypatch.setenv("AUDIT_LOG", str(tmp_path / "audit.jsonl"))
    monkeypatch.delenv("API_KEY", raising=False)
    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_predict_with_explanation_and_audit(client, tmp_path):
    response = client.post("/predict", json=PATIENT)
    assert response.status_code == 200
    body = response.json()
    assert 0 <= body["probability"] <= 1
    assert len(body["factors"]) == 3
    record = json.loads((tmp_path / "audit.jsonl").read_text().splitlines()[-1])
    assert record["request_id"] == body["request_id"]
    assert "age" not in record


def test_optional_values_may_be_missing(client):
    assert client.post("/predict", json={**PATIENT, "ca": None, "thal": None}).status_code == 200


@pytest.mark.parametrize("change", [{"age": 500}, {"thal": 4}, {"name": "x"}])
def test_invalid_input(client, change):
    assert client.post("/predict", json={**PATIENT, **change}).status_code == 422


def test_api_key(client, monkeypatch):
    monkeypatch.setenv("API_KEY", "secret")
    assert client.post("/predict", json=PATIENT).status_code == 401
    ok = client.post("/predict", json=PATIENT, headers={"X-API-Key": "secret"})
    assert ok.status_code == 200
