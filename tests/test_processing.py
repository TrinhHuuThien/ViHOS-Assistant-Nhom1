from __future__ import annotations

from src.data.processing import (
    bio_labels_for_offsets,
    chars_from_offsets_and_labels,
    indices_to_spans,
    marked_text_to_example,
    tokenize_with_offsets,
)
from src.data.schema import SpanExample
from src.evaluation.metrics import span_metrics


def test_marked_text_and_round_trip():
    text, gold = marked_text_to_example("Mày là [[đồ ngu]].")
    assert text == "Mày là đồ ngu."
    assert text[min(gold) : max(gold) + 1] == "đồ ngu"
    tokens, offsets = tokenize_with_offsets(text)
    labels = bio_labels_for_offsets(offsets, gold)
    restored = chars_from_offsets_and_labels(text, offsets, labels)
    assert tokens == ["Mày", "là", "đồ", "ngu", "."]
    assert labels == ["O", "O", "B-HOS", "I-HOS", "O"]
    assert restored == gold


def test_indices_to_spans():
    text = "đồ ngu và xấu"
    indices = set(range(0, 6)) | set(range(10, 13))
    assert indices_to_spans(text, indices) == [
        {"text": "đồ ngu", "start": 0, "end": 6},
        {"text": "xấu", "start": 10, "end": 13},
    ]


def test_challenge_false_positive_rate():
    examples = [
        SpanExample("1", "Mày cho tao vay tiền", set()),
        SpanExample("2", "đồ ngu", set(range(0, 6))),
    ]
    metrics = span_metrics(examples, [set(), set(range(0, 6))])
    assert metrics["false_positive_rate"] == 0.0
    assert metrics["exact_match"] == 1.0

