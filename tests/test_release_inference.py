import os

import pytest
from fastapi.testclient import TestClient

from app.main import app
from src.baselines.tfidf import EXPERIMENT_CONFIGS

pytestmark = pytest.mark.skipif(
    os.environ.get("VIHOS_TEST_WEIGHTS") != "1",
    reason="Set VIHOS_TEST_WEIGHTS=1 to run checkpoint inference.",
)


def test_release_predictions():
    with TestClient(app) as client:
        clean = client.post("/api/predict", json={"text": "Mày có mang tiền không cho tao vay với"})
        assert clean.status_code == 200
        assert clean.json()["sentence_label"] == "CLEAN"
        assert clean.json()["spans"] == []

        text = "😍 Mày đúng là đồ ngu."
        response = client.post("/api/predict", json={"text": text})
        assert response.status_code == 200
        payload = response.json()
        assert payload["sentence_label"] == "HOS"
        assert any("ngu" in span["text"] for span in payload["spans"])
        for span in payload["spans"]:
            assert text[span["start"]:span["end"]] == span["text"]

        compare = client.post("/api/compare", json={"text": text})
        assert compare.status_code == 200
        results = compare.json()["results"]
        assert {row["model"] for row in results} == {
            "crf_bio", "visobert_context_final", *(f"tfidf_{key}" for key in EXPERIMENT_CONFIGS)
        }
        assert all("error" not in row for row in results)

        long_text = "Bài viết này rất hữu ích. " * 65
        result = client.post("/api/predict", json={"text": long_text})
        assert result.status_code == 200
        assert result.json()["truncated"] is True
        assert 0 < result.json()["processed_end"] < len(long_text)

        batch = client.post(
            "/api/predict-batch",
            json={"texts": ["Mày có mang tiền không cho tao vay với", text]},
        )
        assert batch.status_code == 200
        batch_rows = batch.json()["results"]
        assert len(batch_rows) == 2
        assert batch_rows[0]["sentence_label"] == "CLEAN"
        assert batch_rows[1]["sentence_label"] == "HOS"
        assert any("ngu" in span["text"] for span in batch_rows[1]["spans"])
