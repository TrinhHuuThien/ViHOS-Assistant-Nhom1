from __future__ import annotations

from collections import Counter

import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from src.data.schema import SpanExample


def sentence_f1(gold: set[int], prediction: set[int]) -> float:
    if not gold and not prediction:
        return 1.0
    if not gold or not prediction:
        return 0.0
    return 2.0 * len(gold & prediction) / (len(gold) + len(prediction))


def span_metrics(
    examples: list[SpanExample], predictions: list[set[int]]
) -> dict[str, float | int]:
    if len(examples) != len(predictions):
        raise ValueError("So du doan khong khop so mau")
    overlap = sum(len(example.gold_chars & pred) for example, pred in zip(examples, predictions))
    predicted_count = sum(len(pred) for pred in predictions)
    gold_count = sum(len(example.gold_chars) for example in examples)
    precision = overlap / predicted_count if predicted_count else 0.0
    recall = overlap / gold_count if gold_count else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    exact = sum(example.gold_chars == pred for example, pred in zip(examples, predictions))
    sentence_scores = [
        sentence_f1(example.gold_chars, pred) for example, pred in zip(examples, predictions)
    ]
    gold_sentence = [int(bool(example.gold_chars)) for example in examples]
    pred_sentence = [int(bool(pred)) for pred in predictions]
    s_precision, s_recall, s_f1, _ = precision_recall_fscore_support(
        gold_sentence, pred_sentence, average="binary", zero_division=0
    )
    clean_positions = [index for index, value in enumerate(gold_sentence) if value == 0]
    false_positives = sum(pred_sentence[index] for index in clean_positions)
    return {
        "samples": len(examples),
        "char_precision": precision,
        "char_recall": recall,
        "char_f1": f1,
        "mean_sentence_f1": float(np.mean(sentence_scores)) if sentence_scores else 0.0,
        "exact_match": exact / len(examples) if examples else 0.0,
        "sentence_accuracy": accuracy_score(gold_sentence, pred_sentence) if examples else 0.0,
        "sentence_precision": float(s_precision),
        "sentence_recall": float(s_recall),
        "sentence_f1": float(s_f1),
        "clean_count": len(clean_positions),
        "false_positive_clean": false_positives,
        "false_positive_rate": false_positives / len(clean_positions) if clean_positions else 0.0,
    }


def error_categories(
    examples: list[SpanExample], predictions: list[set[int]]
) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for example, prediction in zip(examples, predictions):
        gold = example.gold_chars
        if gold == prediction:
            category = "exact"
        elif not gold and prediction:
            category = "false_positive_clean"
        elif gold and not prediction:
            category = "missed_all"
        elif not gold & prediction:
            category = "wrong_location"
        elif prediction < gold:
            category = "partial_missing"
        elif gold < prediction:
            category = "partial_extra"
        else:
            category = "boundary_shift"
        counts[category] += 1
    return dict(counts)

