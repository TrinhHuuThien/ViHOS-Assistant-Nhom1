from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import joblib
import sklearn_crfsuite

from src.common.io import save_json
from src.data.processing import (
    bio_labels_for_offsets,
    chars_from_offsets_and_labels,
    load_vihos_split,
    tokenize_with_offsets,
)
from src.data.schema import SpanExample
from src.evaluation.metrics import error_categories, span_metrics


def dictionary_counts(examples: list[SpanExample]) -> tuple[Counter[str], Counter[str]]:
    total: Counter[str] = Counter()
    positive: Counter[str] = Counter()
    for example in examples:
        tokens, offsets = tokenize_with_offsets(example.text)
        labels = bio_labels_for_offsets(offsets, example.gold_chars)
        for token, label in zip(tokens, labels):
            key = token.lower()
            total[key] += 1
            if label != "O":
                positive[key] += 1
    return total, positive


def build_lexicon(total: Counter[str], positive: Counter[str], min_count=2, ratio=0.7) -> set[str]:
    return {
        token for token, count in total.items() if count >= min_count and positive[token] / count >= ratio
    }


def dictionary_predict(examples: list[SpanExample], lexicon: set[str]) -> list[set[int]]:
    predictions: list[set[int]] = []
    for example in examples:
        tokens, offsets = tokenize_with_offsets(example.text)
        labels = ["B-HOS" if token.lower() in lexicon else "O" for token in tokens]
        predictions.append(chars_from_offsets_and_labels(example.text, offsets, labels))
    return predictions


def token_features(tokens: list[str], lexicon: set[str], index: int) -> dict[str, object]:
    token = tokens[index]
    lower = token.lower()
    result: dict[str, object] = {
        "bias": 1.0,
        "word.lower": lower,
        "word.length": len(token),
        "word.isupper": token.isupper(),
        "word.istitle": token.istitle(),
        "word.isdigit": token.isdigit(),
        "word.in_dictionary": lower in lexicon,
        "prefix2": lower[:2],
        "prefix3": lower[:3],
        "suffix2": lower[-2:],
        "suffix3": lower[-3:],
    }
    for distance in (1, 2):
        for direction, neighbor in (("prev", index - distance), ("next", index + distance)):
            key = f"{direction}{distance}"
            if 0 <= neighbor < len(tokens):
                nearby = tokens[neighbor].lower()
                result[f"{key}.word"] = nearby
                result[f"{key}.in_dictionary"] = nearby in lexicon
            else:
                result[f"{key}.boundary"] = True
    if index > 0:
        result["prev+current"] = tokens[index - 1].lower() + "|" + lower
    if index + 1 < len(tokens):
        result["current+next"] = lower + "|" + tokens[index + 1].lower()
    return result


def transform(examples: list[SpanExample], lexicon: set[str]):
    all_features = []
    all_labels = []
    metadata = []
    for example in examples:
        tokens, offsets = tokenize_with_offsets(example.text)
        all_features.append([token_features(tokens, lexicon, index) for index in range(len(tokens))])
        all_labels.append(bio_labels_for_offsets(offsets, example.gold_chars))
        metadata.append((tokens, offsets))
    return all_features, all_labels, metadata


def predict(model, examples: list[SpanExample], features, metadata) -> list[set[int]]:
    label_sequences = model.predict(features)
    return [
        chars_from_offsets_and_labels(example.text, offsets, labels)
        for example, (_, offsets), labels in zip(examples, metadata, label_sequences)
    ]


def train_crf(data_dir: Path, output_dir: Path) -> dict[str, object]:
    train = load_vihos_split(data_dir / "train.csv", "train")
    dev = load_vihos_split(data_dir / "dev.csv", "dev")
    test = load_vihos_split(data_dir / "test.csv", "test")
    total, positive = dictionary_counts(train)
    dictionary_trials = []
    best_dictionary = None
    for min_count in (1, 2, 3, 5):
        for ratio in (0.3, 0.4, 0.5, 0.6, 0.7):
            candidate = build_lexicon(total, positive, min_count=min_count, ratio=ratio)
            metrics = span_metrics(dev, dictionary_predict(dev, candidate))
            trial = {"min_count": min_count, "ratio": ratio, "size": len(candidate), **metrics}
            dictionary_trials.append(trial)
            if best_dictionary is None or metrics["mean_sentence_f1"] > best_dictionary[0]:
                best_dictionary = (metrics["mean_sentence_f1"], candidate, min_count, ratio)
    assert best_dictionary is not None
    _, lexicon, selected_min_count, selected_ratio = best_dictionary
    x_train, y_train, _ = transform(train, lexicon)
    x_dev, _, dev_meta = transform(dev, lexicon)
    x_test, _, test_meta = transform(test, lexicon)

    best = None
    trials = []
    for c1, c2 in ((0.01, 0.1), (0.1, 0.1), (0.1, 0.01)):
        model = sklearn_crfsuite.CRF(
            algorithm="lbfgs", c1=c1, c2=c2, max_iterations=100, all_possible_transitions=True
        )
        model.fit(x_train, y_train)
        metrics = span_metrics(dev, predict(model, dev, x_dev, dev_meta))
        trial = {"c1": c1, "c2": c2, **metrics}
        trials.append(trial)
        if best is None or metrics["mean_sentence_f1"] > best[0]["mean_sentence_f1"]:
            best = (metrics, model, c1, c2)
    assert best is not None
    _, model, c1, c2 = best
    predictions = predict(model, test, x_test, test_meta)
    test_metrics = span_metrics(test, predictions)
    result = {
        "selected_on_dev": {"c1": c1, "c2": c2},
        "dictionary_selected_on_dev": {
            "min_count": selected_min_count,
            "ratio": selected_ratio,
            "size": len(lexicon),
        },
        "test": test_metrics,
        "test_error_categories": error_categories(test, predictions),
        "dictionary_trials": dictionary_trials,
        "trials": trials,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "lexicon": lexicon}, output_dir / "crf.joblib")
    save_json(output_dir / "crf_results.json", result)
    print(f"CRF test char F1={test_metrics['char_f1']:.4f}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/vihos"))
    parser.add_argument("--output-dir", type=Path, default=Path("models/baselines"))
    args = parser.parse_args()
    train_crf(args.data_dir, args.output_dir)


if __name__ == "__main__":
    main()

