from __future__ import annotations

import time
from pathlib import Path

import joblib

from src.baselines.tfidf import EXPERIMENT_CONFIGS
from src.baselines.crf import token_features
from src.data.processing import chars_from_offsets_and_labels, indices_to_spans, tokenize_with_offsets


class BaselinePredictor:
    def __init__(self, model_dir: str | Path, *, load_tfidf=True):
        self.model_dir = Path(model_dir)
        self.tfidf_models = {}
        for kind in (EXPERIMENT_CONFIGS if load_tfidf else ()):
            path = self.model_dir / f"tfidf_{kind}.joblib"
            if path.exists():
                self.tfidf_models[kind] = joblib.load(path)
        crf_path = self.model_dir / "crf.joblib"
        self.crf_bundle = joblib.load(crf_path) if crf_path.exists() else None

    @property
    def available(self) -> bool:
        return bool(self.tfidf_models or self.crf_bundle)

    def predict_tfidf(self, text: str, kind: str = "combined") -> dict[str, object]:
        if kind not in self.tfidf_models:
            raise FileNotFoundError(f"Chua co mo hinh TF-IDF {kind}")
        started = time.perf_counter()
        model = self.tfidf_models[kind]
        sentence_label = "HOS" if int(model.predict([text])[0]) else "CLEAN"
        if hasattr(model, "predict_proba"):
            scores = {"probability": float(model.predict_proba([text])[0, 1])}
        else:
            scores = {"decision_score": float(model.decision_function([text])[0])}
        return {
            "text": text,
            "sentence_label": sentence_label,
            **scores,
            "spans": [],
            "processing_time_ms": round((time.perf_counter() - started) * 1000, 2),
            "model": f"tfidf_{kind}",
            "limitation": "Mo hinh muc cau, khong dinh vi span va khong hieu ngu canh sau.",
        }

    def predict_crf(self, text: str) -> dict[str, object]:
        if self.crf_bundle is None:
            raise FileNotFoundError("Chua co mo hinh CRF")
        started = time.perf_counter()
        tokens, offsets = tokenize_with_offsets(text)
        lexicon = self.crf_bundle["lexicon"]
        features = [[token_features(tokens, lexicon, index) for index in range(len(tokens))]]
        labels = list(self.crf_bundle["model"].predict(features)[0]) if tokens else []
        selected = chars_from_offsets_and_labels(text, offsets, labels)
        return {
            "text": text,
            "sentence_label": "HOS" if selected else "CLEAN",
            "spans": indices_to_spans(text, selected),
            "tokens": [
                {"text": token, "start": start, "end": end, "label": label}
                for token, (start, end), label in zip(tokens, offsets, labels)
            ],
            "processing_time_ms": round((time.perf_counter() - started) * 1000, 2),
            "model": "crf_bio",
        }

    def model_names(self) -> list[str]:
        names = [f"tfidf_{kind}" for kind in self.tfidf_models]
        if self.crf_bundle is not None:
            names.append("crf_bio")
        return names

