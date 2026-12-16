from __future__ import annotations

from collections import OrderedDict
import os
from pathlib import Path
from threading import Lock

from src.baselines.inference import BaselinePredictor

TRANSFORMERS = ("visobert_base", "visobert_hard_negative", "visobert_context_final")
DEFAULT_CACHE_SIZE = 2048


class ModelService:
    def __init__(self, root: Path, cache_size: int = DEFAULT_CACHE_SIZE):
        self.root = root
        self.baselines = BaselinePredictor(root / "models" / "baselines")
        self._transformers: dict[str, object] = {}
        self._lock = Lock()
        self._cache_lock = Lock()
        self._cache_size = max(0, cache_size)
        self._cache: OrderedDict[tuple[str, str], dict[str, object]] = OrderedDict()

    def available_models(self) -> list[str]:
        models = self.baselines.model_names()
        for name in TRANSFORMERS:
            if self.checkpoint_ready(name):
                models.append(name)
        return models

    def checkpoint_ready(self, name: str) -> bool:
        if os.environ.get("VIHOS_BASELINE_ONLY") == "1":
            return False
        path = self.root / "models" / name / "best"
        return all(
            (path / filename).is_file() and (path / filename).stat().st_size > 0
            for filename in (
                "config.json",
                "tokenizer_config.json",
                "model.safetensors",
                "vihos_metadata.json",
            )
        ) and any(
            (path / f).is_file() and (path / f).stat().st_size > 0
            for f in ("tokenizer.json", "sentencepiece.bpe.model")
        )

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

    def _cache_get(self, model_name: str, text: str) -> dict[str, object] | None:
        if self._cache_size == 0:
            return None
        key = (model_name, text)
        with self._cache_lock:
            hit = self._cache.get(key)
            if hit is None:
                return None
            self._cache.move_to_end(key)
            return dict(hit)

    def _cache_put(self, model_name: str, text: str, result: dict[str, object]) -> None:
        if self._cache_size == 0:
            return
        key = (model_name, text)
        with self._cache_lock:
            self._cache[key] = dict(result)
            self._cache.move_to_end(key)
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)

    def predict(self, text: str, model_name: str) -> dict[str, object]:
        if model_name.startswith("tfidf_"):
            return self.baselines.predict_tfidf(text, model_name.removeprefix("tfidf_"))
        if model_name == "crf_bio":
            return self.baselines.predict_crf(text)
        if model_name in TRANSFORMERS:
            return self._get_transformer(model_name).predict(text)
        raise ValueError(f"Mo hinh khong hop le: {model_name}")

    def predict_batch(self, texts: list[str], model_name: str) -> list[dict[str, object]]:
        if model_name not in TRANSFORMERS and model_name != "crf_bio" and not model_name.startswith("tfidf_"):
            raise ValueError(f"Mo hinh khong hop le: {model_name}")
        results: list[dict[str, object] | None] = [None] * len(texts)
        uncached_texts: list[str] = []
        uncached_indices: dict[str, list[int]] = {}
        for idx, text in enumerate(texts):
            cached = self._cache_get(model_name, text)
            if cached is not None:
                cached["cached"] = True
                results[idx] = cached
            else:
                if text not in uncached_indices:
                    uncached_texts.append(text)
                    uncached_indices[text] = []
                uncached_indices[text].append(idx)
        if uncached_texts:
            if model_name in TRANSFORMERS:
                predictor = self._get_transformer(model_name)
                batch_outputs = predictor.predict_batch(uncached_texts)
            else:
                batch_outputs = [self.predict(text, model_name) for text in uncached_texts]
            for text, output in zip(uncached_texts, batch_outputs):
                self._cache_put(model_name, text, output)
                for idx in uncached_indices[text]:
                    results[idx] = dict(output)
        return [item for item in results if item is not None]

    def compare(self, text: str) -> list[dict[str, object]]:
        results = []
        for name in self.available_models():
            try:
                results.append(self.predict(text, name))
            except Exception as exc:  # Keep comparison usable when one optional model fails.
                results.append({"model": name, "error": str(exc)})
        return results
