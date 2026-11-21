from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from src.common.constants import ID_TO_LABEL
from src.data.processing import chars_from_offsets_and_labels
from src.data.schema import SpanExample
from src.evaluation.metrics import span_metrics


@dataclass(slots=True)
class CollectedPrediction:
    sample_index: int
    offsets: list[tuple[int, int]]
    probabilities: np.ndarray


def _move_model_inputs(batch: dict[str, torch.Tensor], device: torch.device):
    ignored = {"labels", "offsets", "sample_index"}
    return {key: value.to(device) for key, value in batch.items() if key not in ignored}


@torch.inference_mode()
def collect_predictions(model, loader, device: torch.device) -> list[CollectedPrediction]:
    model.eval()
    collected: list[CollectedPrediction] = []
    for batch in loader:
        offsets = batch["offsets"].cpu().numpy()
        sample_indices = batch["sample_index"].cpu().tolist()
        outputs = model(**_move_model_inputs(batch, device))
        probabilities = torch.softmax(outputs.logits, dim=-1).cpu().numpy()
        for row, sample_index in enumerate(sample_indices):
            collected.append(
                CollectedPrediction(
                    sample_index=int(sample_index),
                    offsets=[tuple(map(int, pair)) for pair in offsets[row]],
                    probabilities=probabilities[row],
                )
            )
    return sorted(collected, key=lambda item: item.sample_index)


def decode_collected(
    collected: list[CollectedPrediction],
    examples: list[SpanExample],
    threshold: float,
) -> list[set[int]]:
    predictions: list[set[int]] = []
    for item in collected:
        labels: list[str] = []
        for (start, end), probability in zip(item.offsets, item.probabilities):
            if start == end:
                labels.append("O")
                continue
            hos_score = 1.0 - float(probability[0])
            if hos_score < threshold:
                labels.append("O")
            else:
                hos_id = 1 + int(np.argmax(probability[1:]))
                labels.append(ID_TO_LABEL[hos_id])
        example = examples[item.sample_index]
        predictions.append(chars_from_offsets_and_labels(example.text, item.offsets, labels))
    return predictions


def evaluate_collected(
    collected: list[CollectedPrediction], examples: list[SpanExample], threshold: float
) -> tuple[dict[str, float | int], list[set[int]]]:
    predictions = decode_collected(collected, examples, threshold)
    return span_metrics(examples, predictions), predictions


def train_one_epoch(
    model,
    loader,
    optimizer,
    scheduler,
    device: torch.device,
    gradient_accumulation_steps: int,
    positive_class_weight: float,
    use_fp16: bool,
) -> float:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)
    weights = torch.tensor(
        [1.0, positive_class_weight, positive_class_weight],
        dtype=torch.float32,
        device=device,
    )
    losses: list[float] = []
    for step, batch in enumerate(loader, start=1):
        labels = batch["labels"].to(device)
        with torch.amp.autocast("cuda", enabled=use_fp16):
            outputs = model(**_move_model_inputs(batch, device))
            loss = F.cross_entropy(
                outputs.logits.view(-1, outputs.logits.shape[-1]),
                labels.view(-1),
                weight=weights,
                ignore_index=-100,
            )
            scaled_loss = loss / gradient_accumulation_steps
        scaler.scale(scaled_loss).backward()
        losses.append(float(loss.detach().cpu()))
        if step % gradient_accumulation_steps == 0 or step == len(loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
    return float(np.mean(losses)) if losses else 0.0

