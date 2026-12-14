from __future__ import annotations

import argparse
import math
import random
import shutil
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForTokenClassification, AutoTokenizer, get_linear_schedule_with_warmup

from src.common.constants import ID_TO_LABEL, LABEL_TO_ID, SEED
from src.common.io import save_json, set_seed
from src.data.processing import load_prepared_csv, load_vihos_split
from src.evaluation.metrics import error_categories
from src.transformer.dataset import EncodedSpanDataset
from src.transformer.engine import (
    collect_predictions,
    evaluate_collected,
    train_one_epoch,
)


def make_loader(examples, tokenizer, max_length, batch_size, shuffle=False):
    dataset = EncodedSpanDataset(examples, tokenizer, max_length=max_length)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0)


def tune_threshold(
    collected,
    examples,
    challenge_collected=None,
    challenge_examples=None,
) -> tuple[float, dict[str, float | int], dict[str, float | int] | None]:
    best = None
    for threshold in (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70):
        metrics, _ = evaluate_collected(collected, examples, threshold)
        challenge_metrics = None
        score = float(metrics["char_f1"])
        if challenge_collected is not None and challenge_examples:
            challenge_metrics, _ = evaluate_collected(
                challenge_collected, challenge_examples, threshold
            )
            score -= 0.10 * float(challenge_metrics["false_positive_rate"])
        if best is None or score > best[0]:
            best = (score, threshold, metrics, challenge_metrics)
    assert best is not None
    _, threshold, metrics, challenge_metrics = best
    return threshold, metrics, challenge_metrics


def train(args: argparse.Namespace) -> dict[str, object]:
    if (args.output_dir / "best").exists():
        raise FileExistsError("Choose a new output directory to preserve existing checkpoints")
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    use_fp16 = device.type == "cuda" and not args.no_fp16
    print(f"Device: {device}; FP16: {use_fp16}")

    train_examples = load_vihos_split(args.data_dir / "train.csv", "train")
    dev_examples = load_vihos_split(args.data_dir / "dev.csv", "dev")
    test_examples = load_vihos_split(args.data_dir / "test.csv", "test")
    if args.hard_negative_train:
        hard_train = load_prepared_csv(args.hard_negative_train)
        expanded_hard = hard_train * args.hard_negative_repeats
        if args.curriculum:
            positive_pool = [example for example in train_examples if example.sentence_label]
            replay = random.Random(args.seed).sample(
                positive_pool, min(len(positive_pool), len(expanded_hard))
            )
            train_examples = replay + expanded_hard
        else:
            train_examples.extend(expanded_hard)
        print(
            f"Added hard negatives: {len(hard_train)} x {args.hard_negative_repeats} "
            f"= {len(hard_train) * args.hard_negative_repeats}"
        )
    challenge_dev = load_prepared_csv(args.challenge_dev) if args.challenge_dev else []
    challenge_test = load_prepared_csv(args.challenge_test) if args.challenge_test else []
    if args.limit_train:
        train_examples = train_examples[: args.limit_train]
    if args.limit_eval:
        dev_examples = dev_examples[: args.limit_eval]
        test_examples = test_examples[: args.limit_eval]
        challenge_dev = challenge_dev[: args.limit_eval]
        challenge_test = challenge_test[: args.limit_eval]

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    if not tokenizer.is_fast:
        raise RuntimeError("ViSoBERT tokenizer khong cung cap offset_mapping o che do fast.")
    model = AutoModelForTokenClassification.from_pretrained(
        args.model_name,
        num_labels=len(LABEL_TO_ID),
        label2id=LABEL_TO_ID,
        id2label=ID_TO_LABEL,
        ignore_mismatched_sizes=True,
    )
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    model.to(device)

    train_loader = make_loader(
        train_examples, tokenizer, args.max_length, args.batch_size, shuffle=True
    )
    dev_loader = make_loader(dev_examples, tokenizer, args.max_length, args.eval_batch_size)
    challenge_dev_loader = (
        make_loader(challenge_dev, tokenizer, args.max_length, args.eval_batch_size)
        if challenge_dev
        else None
    )
    updates_per_epoch = math.ceil(len(train_loader) / args.gradient_accumulation_steps)
    total_steps = max(1, updates_per_epoch * args.epochs)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * args.warmup_ratio),
        num_training_steps=total_steps,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_dir = args.output_dir / "best"
    history: list[dict[str, object]] = []
    best_score = -1.0
    for epoch in range(1, args.epochs + 1):
        loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            scheduler,
            device,
            args.gradient_accumulation_steps,
            args.positive_class_weight,
            use_fp16,
        )
        dev_collected = collect_predictions(model, dev_loader, device)
        dev_metrics, _ = evaluate_collected(dev_collected, dev_examples, threshold=0.5)
        challenge_metrics = None
        selection_score = float(dev_metrics["char_f1"])
        if challenge_dev_loader is not None:
            challenge_collected = collect_predictions(model, challenge_dev_loader, device)
            challenge_metrics, _ = evaluate_collected(
                challenge_collected, challenge_dev, threshold=0.5
            )
            selection_score -= 0.10 * float(challenge_metrics["false_positive_rate"])
        row = {
            "epoch": epoch,
            "train_loss": loss,
            "dev_at_0_5": dev_metrics,
            "challenge_dev_at_0_5": challenge_metrics,
            "selection_score": selection_score,
        }
        history.append(row)
        print(
            f"Epoch {epoch}: loss={loss:.4f}; dev char F1={dev_metrics['char_f1']:.4f}; "
            f"selection={selection_score:.4f}"
        )
        if selection_score > best_score:
            best_score = selection_score
            if best_dir.exists():
                shutil.rmtree(best_dir)
            model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)

    model = AutoModelForTokenClassification.from_pretrained(best_dir).to(device)
    dev_collected = collect_predictions(model, dev_loader, device)
    challenge_dev_collected = (
        collect_predictions(model, challenge_dev_loader, device)
        if challenge_dev_loader is not None
        else None
    )
    threshold, dev_metrics, challenge_dev_metrics = tune_threshold(
        dev_collected,
        dev_examples,
        challenge_dev_collected,
        challenge_dev,
    )

    evaluations: dict[str, object] = {"dev": dev_metrics}
    if challenge_dev_metrics is not None:
        evaluations["challenge_dev"] = challenge_dev_metrics
    prediction_sets: dict[str, list[set[int]]] = {}
    for name, examples in (
        ("test", test_examples),
        ("challenge_test", challenge_test),
    ):
        if not examples:
            continue
        loader = make_loader(examples, tokenizer, args.max_length, args.eval_batch_size)
        collected = collect_predictions(model, loader, device)
        metrics, predictions = evaluate_collected(collected, examples, threshold)
        evaluations[name] = metrics
        prediction_sets[name] = predictions

    metadata = {
        "model_name": args.model_name,
        "learning_rate": args.learning_rate,
        "batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "effective_batch_size": args.batch_size * args.gradient_accumulation_steps,
        "epochs": args.epochs,
        "updates_per_epoch": updates_per_epoch,
        "planned_updates": total_steps,
        "optimizer_updates": int(optimizer.state[next(iter(optimizer.state))]["step"]) if optimizer.state else 0,
        "parameters": {k: str(v) if isinstance(v, Path) else v for k,v in vars(args).items()},
        "selected_epoch": max(history, key=lambda row: row["selection_score"])["epoch"],
        "threshold": threshold,
        "max_length": args.max_length,
        "seed": args.seed,
        "hard_negative_train": str(args.hard_negative_train) if args.hard_negative_train else None,
        "hard_negative_repeats": args.hard_negative_repeats if args.hard_negative_train else 0,
        "curriculum": args.curriculum,
        "selection_policy": ("official_dev_char_f1 - 0.10 * challenge_dev_false_positive_rate" if challenge_dev else "official_dev_char_f1"),
        "train_samples": len(train_examples),
        "device_used": str(device),
        "history": history,
        "evaluation": evaluations,
    }
    if "test" in prediction_sets:
        metadata["test_error_categories"] = error_categories(test_examples, prediction_sets["test"])
    if "challenge_test" in prediction_sets:
        metadata["challenge_error_categories"] = error_categories(
            challenge_test, prediction_sets["challenge_test"]
        )
    save_json(best_dir / "vihos_metadata.json", metadata)
    save_json(args.output_dir / "training_results.json", metadata)
    print(f"Selected threshold: {threshold:.2f}")
    return metadata


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Fine-tune ViSoBERT for ViHOS BIO tagging")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/vihos"))
    parser.add_argument("--model-name", default="uitnlp/visobert")
    parser.add_argument("--output-dir", type=Path, default=Path("models/visobert_hard_negative"))
    parser.add_argument("--hard-negative-train", type=Path)
    parser.add_argument("--hard-negative-repeats", type=int, default=3)
    parser.add_argument("--curriculum", action="store_true")
    parser.add_argument("--challenge-dev", type=Path)
    parser.add_argument("--challenge-test", type=Path)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--positive-class-weight", type=float, default=3.0)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--no-fp16", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--limit-train", type=int)
    parser.add_argument("--limit-eval", type=int)
    return parser


if __name__ == "__main__":
    train(build_parser().parse_args())

