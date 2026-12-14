import json
import pytest
from fastapi.testclient import TestClient
from app.main import app
from src.data.schema import SpanExample
from src.evaluation.eval_challenge_100 import score, ROOT
from src.evaluation.audit_data import run
from src.evaluation.metrics import error_categories, span_metrics
from scripts.import_final import import_from


def test_empty_agreement_is_not_micro_f1():
    ex = [SpanExample("a", "a", set()), SpanExample("b", "b", {0})]
    m = span_metrics(ex, [set(), set()])
    assert (m["char_f1"], m["mean_sentence_f1"], m["sentence_f1"]) == (0.0, 0.5, 0.0)


def test_boundary_vs_extra():
    ex = [SpanExample("a", "abcd", {1, 2})]
    assert error_categories(ex, [{0, 1, 2}]) == {"partial_extra": 1}
    assert error_categories(ex, [{0, 1}]) == {"boundary_shift": 1}


def test_reject_misaligned_span():
    with pytest.raises(ValueError):
        score([SpanExample("x", "😃a", {1})], lambda t: {"spans": [dict(text="a", start=0, end=1)]})


def test_audit_and_group_examples():
    if not (ROOT / "data/raw/vihos/train.csv").exists():
        pytest.skip("Needs data ZIP")
    result = run()
    assert result["splits"]["challenge_100"]["gold_chars"] == 331
    assert len(result["examples"]) == 10


def test_missing_checkpoint_is_not_advertised_or_silently_replaced(monkeypatch, tmp_path):
    from app import main
    from app.model_service import ModelService

    monkeypatch.setattr(main, "service", ModelService(tmp_path))
    c = TestClient(app)
    assert not c.get("/api/health").json()["ready"]
    assert c.post("/api/predict", json=dict(text="xin chào")).status_code == 503


def test_real_crf_challenge():
    from src.baselines.inference import BaselinePredictor
    from src.data.processing import load_prepared_csv

    base = BaselinePredictor(ROOT / "models/baselines", load_tfidf=False)
    if not base.available:
        pytest.skip("Needs crf.joblib")
    m, _ = score(
        load_prepared_csv(ROOT / "data/hard_negatives/challenge_100.csv"), base.predict_crf
    )
    assert (
        m["false_positive_clean"],
        m["clean_count"],
        m["overlap_chars"],
        m["predicted_chars"],
    ) == (56, 60, 226, 996)


def test_checkpoint_import_preserves_existing(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    for f in ("tokenizer_config.json", "tokenizer.json"):
        (src / f).write_text("{}")
    (src / "config.json").write_text('{"model_type":"xlm-roberta"}')
    (src / "vihos_metadata.json").write_text('{"threshold":0.30,"max_length":96}')
    (src / "model.safetensors").write_bytes(b"x" * 1000001)
    dest = tmp_path / "dest"
    import_from(src, dest)
    import_from(src, dest)
    (src / "tokenizer.json").write_text('{"changed":true}')
    with pytest.raises(FileExistsError):
        import_from(src, dest)
    assert (dest / "tokenizer.json").read_text() == "{}"


def test_comparison_installed_baselines():
    c = TestClient(app)
    names = set(c.get("/api/health").json()["available_models"])
    if "crf_bio" not in names:
        pytest.skip("Needs baseline package")
    if "visobert_context_final" in names:
        pytest.skip("Full comparison covered by release test")
    rows = c.post("/api/compare", json={"text": "😃 Đọc bài giúp mình."}).json()["results"]
    assert {r["model"] for r in rows} == names
    assert all("error" not in row for row in rows)


def test_challenge_100_reference_is_internally_consistent():
    data = json.loads((ROOT / "outputs/report_reference.json").read_text("utf-8"))
    for m in data["challenge_100"].values():
        correct = round(331 * m["char_recall"])
        predicted = round(correct / m["char_precision"])
        assert round(correct / 331, 4) == m["char_recall"]
        assert round(correct / predicted, 4) == m["char_precision"]
        assert round(2 * correct / (331 + predicted), 4) == m["char_f1"]
