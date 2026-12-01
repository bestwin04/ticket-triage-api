from fastapi.testclient import TestClient
from triage.api import create_app


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["model_loaded"] is True

def test_predict_ok(client):
    r = client.post("/predict", json={"text": "I was charged twice, please refund"})
    assert r.status_code == 200
    body = r.json()
    assert body["category"] == "billing" and 0 <= body["confidence"] <= 1

def test_predict_blank_rejected(client):
    assert client.post("/predict", json={"text": "   "}).status_code == 422

def test_predict_missing_field(client):
    assert client.post("/predict", json={}).status_code == 422

def test_predict_too_long(client):
    assert client.post("/predict", json={"text": "a" * 2001}).status_code == 422

def test_predict_wrong_type(client):
    assert client.post("/predict", json={"text": 123}).status_code == 422

def test_batch_ok(client):
    r = client.post("/predict/batch", json={"tickets": [{"text": "refund me"}, {"text": "app crashes"}]})
    assert r.status_code == 200 and len(r.json()["results"]) == 2

def test_batch_empty_rejected(client):
    assert client.post("/predict/batch", json={"tickets": []}).status_code == 422

def test_batch_too_large(client):
    body = {"tickets": [{"text": "hi"}] * 51}
    assert client.post("/predict/batch", json=body).status_code == 422

def test_model_info(client):
    j = client.get("/model/info").json()
    assert "billing" in j["classes"] and j["accuracy"] >= 0.9

def test_missing_model_gives_503(tmp_path):
    c = TestClient(create_app(str(tmp_path)))
    assert c.get("/health").json()["model_loaded"] is False
    assert c.post("/predict", json={"text": "hello"}).status_code == 503

def test_unknown_route(client):
    assert client.get("/nope").status_code == 404
