"""A paired, frozen-encoder ablation. No threshold tuning or model selection on test."""

import argparse
import hashlib
import json
import random
import statistics
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModel, AutoTokenizer
from src.data.processing import (
    load_vihos_split,
    load_prepared_csv,
    bio_labels_for_offsets,
    chars_from_offsets_and_labels,
)
from src.evaluation.metrics import span_metrics
from src.evaluation.eval_challenge_100 import ROOT, atomic, digest
from src.common.constants import LABEL_TO_ID

REVISION = "80164d176be1df83c1c6ded102ae222efa10d6fb"
WEIGHTS = "8ef3c6d188b41f4d39c2eb443e4019927ed861cfa2307557479ccee674dddd6d"
SEEDS = (17, 42, 73)
BATCH = 32
EPOCHS = 3
REPEAT = 4


def encode(base, examples):
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True, use_fast=True)
    model = AutoModel.from_pretrained(base, local_files_only=True, add_pooling_layer=False).eval()
    assert tokenizer.is_fast
    enc = tokenizer(
        [ex.text for ex in examples], return_offsets_mapping=True, truncation=True, max_length=96
    )
    order = sorted(range(len(examples)), key=lambda i: len(enc["input_ids"][i]))
    cache = {}
    with torch.no_grad():
        for start in range(0, len(order), 32):
            ids = order[start : start + 32]
            data = [torch.tensor(enc["input_ids"][i]) for i in ids]
            padded = pad_sequence(data, batch_first=True, padding_value=tokenizer.pad_token_id)
            mask = pad_sequence([torch.ones_like(row) for row in data], batch_first=True)
            hs = model(input_ids=padded, attention_mask=mask).last_hidden_state
            for j, i in enumerate(ids):
                ex = examples[i]
                offsets = enc["offset_mapping"][i]
                keep = [k for k, (a, b) in enumerate(offsets) if b > a]
                labels = bio_labels_for_offsets(offsets, ex.gold_chars)
                cache[ex.id] = (
                    hs[j, keep].clone(),
                    torch.tensor([LABEL_TO_ID[labels[k]] for k in keep]),
                    [offsets[k] for k in keep],
                )
            if start % 640 == 0:
                print("Encoded", start + len(ids), len(order), flush=True)
    return cache


def fit(samples, cache, initial, seed):
    head = torch.nn.Linear(768, 3)
    head.load_state_dict(initial)
    opt = torch.optim.AdamW(head.parameters(), lr=0.001, weight_decay=0.01)
    rng = random.Random(seed)
    steps = 0
    criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor([1.0, 3.0, 3.0]))
    for _ in range(EPOCHS):
        order = list(range(len(samples)))
        rng.shuffle(order)
        for start in range(0, len(order), BATCH):
            batch = [cache[samples[k].id] for k in order[start : start + BATCH]]
            x = torch.cat([r[0] for r in batch])
            y = torch.cat([r[1] for r in batch])
            opt.zero_grad(set_to_none=True)
            loss = criterion(head(x), y)
            loss.backward()
            opt.step()
            steps += 1
    return head.eval(), steps


@torch.no_grad()
def evaluate(head, cache, examples):
    out = []
    for ex in examples:
        x, _, offsets = cache[ex.id]
        prob = head(x).softmax(-1)
        labels = ["B-HOS" if value >= 0.5 else "O" for value in (1 - prob[:, 0]).tolist()]
        out.append(chars_from_offsets_and_labels(ex.text, offsets, labels))
    return span_metrics(examples, out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", type=Path)
    p.add_argument("--out", type=Path, default=ROOT / "outputs/runs/paired_ablation.json")
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    base = args.base
    if not base:
        from huggingface_hub import snapshot_download

        base = Path(
            snapshot_download(
                "uitnlp/visobert",
                revision=REVISION,
                allow_patterns=["config.json", "sentencepiece.bpe.model", "pytorch_model.bin"],
            )
        )
    if (
        digest(base / "config.json")
        != "99f4bc7d491384004a7b9798a7c37a3f8c8c33e566cbb70dd7241acd1211a4fe"
        or digest(base / "sentencepiece.bpe.model")
        != "02aaf05cda4db99e86b7c76eba6258867ce4d043da0fed19c87a7d46c8b53a65"
        or digest(base / "pytorch_model.bin") != WEIGHTS
    ):
        raise ValueError("Unexpected backbone SHA256")
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    train = load_vihos_split(ROOT / "data/raw/vihos/train.csv")
    hard = load_prepared_csv(ROOT / "data/hard_negatives/train.csv")
    tests = {
        "vihos_test": load_vihos_split(ROOT / "data/raw/vihos/test.csv"),
        "challenge_100": load_prepared_csv(ROOT / "data/hard_negatives/challenge_100.csv"),
    }
    assert len(train) == 8844 and len(hard) == 159 and not any(e.gold_chars for e in hard)
    control = random.Random(2026).sample([x for x in train if not x.gold_chars], len(hard))
    all_examples = train + hard + sum(tests.values(), [])
    assert len(set(e.id for e in all_examples)) == len(all_examples)
    cache = encode(base, all_examples)
    torch.set_num_threads(1)
    torch.manual_seed(2026)
    initial = torch.nn.Linear(768, 3).state_dict()
    h = hashlib.sha256()
    for t in initial.values():
        h.update(t.numpy().tobytes())
    result = dict(
        backbone="uitnlp/visobert",
        revision=REVISION,
        weights_sha256=WEIGHTS,
        encoder_frozen=True,
        torch=torch.__version__,
        head_initial_sha256=h.hexdigest(),
        head_seed=2026,
        control_ids=[x.id for x in control],
        seeds=SEEDS,
        epochs=EPOCHS,
        batch=BATCH,
        max_length=96,
        lr=0.001,
        weight_decay=0.01,
        optimizer="AdamW",
        class_weights=[1, 3, 3],
        threshold=0.50,
        extra_repeats=REPEAT,
        train_size=len(train) + REPEAT * len(hard),
        runs=[],
    )
    for seed in SEEDS:
        for name, extra in [("ordinary", control), ("hard", hard)]:
            head, steps = fit(train + extra * REPEAT, cache, initial, seed)
            row = dict(seed=seed, arm=name, steps=steps)
            for key, examples in tests.items():
                row[key] = evaluate(head, cache, examples)
            result["runs"].append(row)
            print(
                seed,
                name,
                steps,
                row["vihos_test"]["char_f1"],
                row["challenge_100"]["false_positive_clean"],
                flush=True,
            )
    result["summary"] = {}
    for key in tests:
        for measure in ("char_f1", "false_positive_rate"):
            for arm in ("ordinary", "hard"):
                vals = [r[key][measure] for r in result["runs"] if r["arm"] == arm]
                result["summary"][f"{key}/{measure}/{arm}"] = {
                    "mean": statistics.mean(vals),
                    "sd": statistics.stdev(vals),
                }
    atomic(args.out, json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
