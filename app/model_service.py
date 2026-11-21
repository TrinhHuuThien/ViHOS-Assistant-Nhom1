from __future__ import annotations

from pathlib import Path
from threading import Lock

from src.baselines.inference import BaselinePredictor

TRANSFORMERS = ("visobert_base", "visobert_hard_negative", "visobert_context_final")


class ModelService:
    def __init__(self, root: Path):
        self.root = root
        self.baselines = BaselinePredictor(root / "models" / "baselines")
        self._transformers: dict[str, object] = {}
        self._lock = Lock()

    def available_models(self) -> list[str]:
        models = self.baselines.model_names()
        for name in TRANSFORMERS:
            if self.checkpoint_ready(name):
                models.append(name)
        return models

    def checkpoint_ready(self, name: str) -> bool:
        path = self.root / "models" / name / "best"
        return all((path / filename).is_file() and (path / filename).stat().st_size > 0
                   for filename in ("config.json", "tokenizer.json", "model.safetensors"))

    def _get_transformer(self, name: str):
        with self._lock:
            if name not in self._transformers:
                path = self.root / "models" / name / "best"
                if not self.checkpoint_ready(name):
                    raise FileNotFoundError(
                        f"Chua co checkpoint {name}. Hay huan luyen theo README."
                    )
                from src.transformer.inference import ViSoBERTPredictor

                self._transformers[name] = ViSoBERTPredictor(path)
            return self._transformers[name]

    def predict(self, text: str, model_name: str) -> dict[str, object]:
        if model_name.startswith("tfidf_"):
            return self.baselines.predict_tfidf(text, model_name.removeprefix("tfidf_"))
        if model_name == "crf_bio":
            return self.baselines.predict_crf(text)
        if model_name in TRANSFORMERS:
            return self._get_transformer(model_name).predict(text)
        raise ValueError(f"Mo hinh khong hop le: {model_name}")

    def compare(self, text: str) -> list[dict[str, object]]:
        results = []
        for name in self.available_models():
            try:
                results.append(self.predict(text, name))
            except Exception as exc:  # Keep comparison usable when one optional model fails.
                results.append({"model": name, "error": str(exc)})
        return results

