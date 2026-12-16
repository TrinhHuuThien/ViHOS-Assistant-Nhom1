from fastapi.testclient import TestClient

from app.main import app
from app.schemas import PredictRequest


def test_health_contract():
    response = TestClient(app).get("/api/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert isinstance(payload["available_models"], list)


def test_reject_blank_text():
    response = TestClient(app).post(
        "/api/predict", json={"text": "   ", "model": "crf_bio"}
    )
    assert response.status_code == 422


def test_default_is_final_checkpoint():
    assert PredictRequest(text="Xin chao").model == "visobert_context_final"


def test_reject_too_long_text():
    assert TestClient(app).post("/api/predict", json={"text": "a" * 2001}).status_code == 422


def test_compare_rejects_blank():
    assert TestClient(app).post("/api/compare", json={"text": " \n\t"}).status_code == 422


def test_unknown_model_rejected():
    response = TestClient(app).post("/api/predict", json={"text": "Xin chào", "model": "unknown"})
    assert response.status_code == 400


def test_svc_returns_margin_and_no_spans():
    if "tfidf_combined_linearsvc" not in TestClient(app).get("/api/health").json()["available_models"]:
        import pytest
        pytest.skip("Needs TF-IDF weights")
    response = TestClient(app).post(
        "/api/predict", json={"text": "Xin chào", "model": "tfidf_combined_linearsvc"}
    )
    assert response.status_code == 200
    payload = response.json()
    assert isinstance(payload["decision_score"], float)
    assert "probability" not in payload
    assert payload["spans"] == []


def test_config_only_checkpoint_is_not_advertised(tmp_path):
    from app.model_service import ModelService

    checkpoint = tmp_path / "models/visobert_context_final/best"
    checkpoint.mkdir(parents=True)
    (checkpoint / "config.json").write_text("{}")
    assert "visobert_context_final" not in ModelService(tmp_path).available_models()


def test_batch_rejects_invalid_inputs():
    client = TestClient(app)
    assert client.post("/api/predict-batch", json={"texts": []}).status_code == 422
    assert client.post("/api/predict-batch", json={"texts": ["   "]}).status_code == 422
    assert client.post("/api/predict-batch", json={"texts": ["a" * 2001]}).status_code == 422
    assert client.post("/api/predict-batch", json={"texts": ["a"] * 33}).status_code == 422
    assert (
        client.post(
            "/api/predict-batch", json={"texts": ["Xin chào"], "model": "unknown"}
        ).status_code
        == 400
    )


def test_batch_crf_and_cache():
    client = TestClient(app)
    if "crf_bio" not in client.get("/api/health").json()["available_models"]:
        import pytest
        pytest.skip("Needs CRF weights")
    first = client.post(
        "/api/predict-batch",
        json={"texts": ["Xin chào", "Mày ngu quá", "Xin chào"], "model": "crf_bio"},
    )
    assert first.status_code == 200
    rows = first.json()["results"]
    assert len(rows) == 3
    assert rows[0]["text"] == "Xin chào"
    assert rows[2]["text"] == "Xin chào"
    second = client.post(
        "/api/predict-batch",
        json={"texts": ["Xin chào"], "model": "crf_bio"},
    )
    assert second.status_code == 200
    assert second.json()["results"][0]["cached"] is True

