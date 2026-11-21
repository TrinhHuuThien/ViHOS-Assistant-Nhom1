from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForTokenClassification, AutoTokenizer

from src.common.io import save_json
from src.data.processing import load_prepared_csv, load_vihos_split
from src.evaluation.metrics import error_categories
from src.transformer.dataset import EncodedSpanDataset
from src.transformer.engine import collect_predictions, evaluate_collected
from src.transformer.train import tune_threshold


def loader(examples, tokenizer, max_length, batch_size):
    return DataLoader(
        EncodedSpanDataset(examples, tokenizer, max_length=max_length),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate an existing ViSoBERT checkpoint")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/vihos"))
    parser.add_argument("--challenge-dev", type=Path, required=True)
    parser.add_argument("--challenge-test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, use_fast=True)
    model = AutoModelForTokenClassification.from_pretrained(args.checkpoint).to(device)
    datasets = {
        "dev": load_vihos_split(args.data_dir / "dev.csv", "dev"),
        "test": load_vihos_split(args.data_dir / "test.csv", "test"),
        "challenge_dev": load_prepared_csv(args.challenge_dev),
        "challenge_test": load_prepared_csv(args.challenge_test),
    }
    collected = {
        name: collect_predictions(
            model, loader(examples, tokenizer, args.max_length, args.batch_size), device
        )
        for name, examples in datasets.items()
    }
    threshold, dev_metrics, challenge_dev_metrics = tune_threshold(
        collected["dev"],
        datasets["dev"],
        collected["challenge_dev"],
        datasets["challenge_dev"],
    )
    results: dict[str, object] = {
        "checkpoint": str(args.checkpoint),
        "device": str(device),
        "threshold": threshold,
        "selection_policy": "official_dev_char_f1 - 0.10 * challenge_dev_false_positive_rate",
        "evaluation": {
            "dev": dev_metrics,
            "challenge_dev": challenge_dev_metrics,
        },
    }
    for name in ("test", "challenge_test"):
        metrics, predictions = evaluate_collected(
            collected[name], datasets[name], threshold
        )
        results["evaluation"][name] = metrics
        results[f"{name}_error_categories"] = error_categories(datasets[name], predictions)
    save_json(args.output, results)
    save_json(args.checkpoint / "vihos_metadata.json", {
        "model_name": "uitnlp/visobert",
        "threshold": threshold,
        "max_length": args.max_length,
        "evaluation": results["evaluation"],
        "selection_policy": results["selection_policy"],
        "recovered_checkpoint": True,
    })
    print(f"Threshold: {threshold}")
    print(results["evaluation"])


if __name__ == "__main__":
    main()

