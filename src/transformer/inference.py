from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from src.common.constants import ID_TO_LABEL
from src.common.io import load_json
from src.data.processing import chars_from_offsets_and_labels, indices_to_spans


class ViSoBERTPredictor:
    def __init__(self, model_dir: str | Path, device: str | None = None):
        self.model_dir = Path(model_dir)
        metadata_path = self.model_dir / "vihos_metadata.json"
        self.metadata = load_json(metadata_path) if metadata_path.exists() else {}
        self.threshold = float(self.metadata.get("threshold", 0.5))
        self.max_length = int(self.metadata.get("max_length", 128))
        selected = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(selected)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_dir, use_fast=True, local_files_only=True)
        if not self.tokenizer.is_fast:
            raise RuntimeError("Can fast tokenizer de khoi phuc vi tri ky tu.")
        self.model = AutoModelForTokenClassification.from_pretrained(
            self.model_dir, local_files_only=True, use_safetensors=True
        ).to(self.device)
        self.model.eval()

    def _model_name(self) -> str:
        return self.model_dir.parent.name if self.model_dir.name == "best" else self.model_dir.name

    def _decode_item(
        self,
        text: str,
        input_token_count: int,
        input_ids: list[int],
        offsets: list[tuple[int, int]],
        probabilities: np.ndarray,
        processing_time_ms: float,
        attention_mask: list[int] | None = None,
    ) -> dict[str, object]:
        labels: list[str] = []
        char_scores: dict[int, float] = {}
        tokens: list[dict[str, object]] = []
        token_strings = self.tokenizer.convert_ids_to_tokens(input_ids)
        mask_seq = attention_mask if attention_mask is not None else [1] * len(offsets)
        valid_offsets: list[tuple[int, int]] = []
        valid_probs: list[np.ndarray] = []
        for token, (start, end), probability, mask in zip(
            token_strings, offsets, probabilities, mask_seq
        ):
            if mask == 0:
                continue
            valid_offsets.append((start, end))
            valid_probs.append(probability)
            hos_score = 1.0 - float(probability[0])
            if start == end or hos_score < self.threshold:
                label = "O"
            else:
                label = ID_TO_LABEL[1 + int(np.argmax(probability[1:]))]
                for index in range(start, end):
                    char_scores[index] = max(char_scores.get(index, 0.0), hos_score)
            labels.append(label)
            if start != end:
                tokens.append(
                    {
                        "token": token,
                        "text": text[start:end],
                        "start": start,
                        "end": end,
                        "label": label,
                        "hos_score": round(hos_score, 6),
                    }
                )
        selected = chars_from_offsets_and_labels(text, valid_offsets, labels)
        spans = indices_to_spans(text, selected)
        for span in spans:
            scores = [char_scores[index] for index in range(span["start"], span["end"]) if index in char_scores]
            span["confidence"] = round(float(np.mean(scores)), 6) if scores else 0.0
        maximum_hos = max(
            (1.0 - float(row[0]) for row, (a, b) in zip(valid_probs, valid_offsets) if b > a),
            default=0.0,
        )
        return {
            "text": text,
            "truncated": input_token_count > self.max_length,
            "input_token_count": input_token_count,
            "max_length": self.max_length,
            "processed_end": max((end for start, end in valid_offsets if end > start), default=0),
            "sentence_label": "HOS" if spans else "CLEAN",
            "confidence_note": "Diem tin cay mo hinh, khong phai xac suat chan ly.",
            "max_hos_score": round(maximum_hos, 6),
            "threshold": self.threshold,
            "spans": spans,
            "tokens": tokens,
            "processing_time_ms": processing_time_ms,
            "model": self._model_name(),
        }

    @torch.inference_mode()
    def predict(self, text: str) -> dict[str, object]:
        started = time.perf_counter()
        input_token_count = len(self.tokenizer(text, truncation=False)["input_ids"])
        encoding = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
            return_offsets_mapping=True,
        )
        offsets = [tuple(map(int, pair)) for pair in encoding.pop("offset_mapping")[0].tolist()]
        model_inputs = {key: value.to(self.device) for key, value in encoding.items()}
        probabilities = torch.softmax(self.model(**model_inputs).logits[0], dim=-1).cpu().numpy()
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        return self._decode_item(
            text=text,
            input_token_count=input_token_count,
            input_ids=encoding["input_ids"][0].tolist(),
            offsets=offsets,
            probabilities=probabilities,
            processing_time_ms=elapsed_ms,
        )

    @torch.inference_mode()
    def predict_batch(self, texts: list[str]) -> list[dict[str, object]]:
        if not texts:
            return []
        started = time.perf_counter()
        untruncated = self.tokenizer(texts, truncation=False)["input_ids"]
        input_token_counts = [len(ids) for ids in untruncated]
        encoding = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_offsets_mapping=True,
        )
        offset_batch = encoding.pop("offset_mapping").tolist()
        model_inputs = {key: value.to(self.device) for key, value in encoding.items()}
        prob_batch = torch.softmax(self.model(**model_inputs).logits, dim=-1).cpu().numpy()
        elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
        input_id_batch = encoding["input_ids"].tolist()
        mask_batch = encoding["attention_mask"].tolist() if "attention_mask" in encoding else [None] * len(texts)
        return [
            self._decode_item(
                text=text,
                input_token_count=token_count,
                input_ids=input_ids,
                offsets=[tuple(map(int, pair)) for pair in offsets],
                probabilities=probs,
                processing_time_ms=elapsed_ms,
                attention_mask=mask,
            )
            for text, token_count, input_ids, offsets, probs, mask in zip(
                texts, input_token_counts, input_id_batch, offset_batch, prob_batch, mask_batch
            )
        ]

    def info(self) -> dict[str, object]:
        return {
            "model_dir": str(self.model_dir),
            "device": str(self.device),
            "threshold": self.threshold,
            "max_length": self.max_length,
            "metadata": self.metadata,
        }

