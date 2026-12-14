"""Re-evaluate the exact installed artifacts. Summaries and predictions share a run ID."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import platform
from importlib.metadata import version
import os
from uuid import uuid4

from src.data.processing import indices_to_spans, load_prepared_csv, load_vihos_split
from src.evaluation.metrics import error_categories, span_metrics
from src.baselines.inference import BaselinePredictor

ROOT = Path(__file__).resolve().parents[2]
DATA = {
    "challenge_100": "data/hard_negatives/challenge_100.csv",
    "challenge_20": "data/hard_negatives/test.csv",
    "vihos_test": "data/raw/vihos/test.csv",
}
FINAL = "visobert_context_final"
BEST = ROOT / "models" / FINAL / "best"


def digest(path):
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic(path, data):
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_name("." + path.name + "." + uuid4().hex)
    try:
        tmp.write_text(data, encoding="utf-8", newline="\n")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def score(examples, predict):
    rows, sets = [], []
    for ex in examples:
        result = predict(ex.text)
        chars = set()
        for span in result["spans"]:
            a, b = span["start"], span["end"]
            if not 0 <= a < b <= len(ex.text) or ex.text[a:b] != span["text"]:
                raise ValueError(f"Bad offset {ex.id}: {a}, {b}")
            chars.update(range(a, b))
        sets.append(chars)
        rows.append(
            dict(
                id=ex.id,
                text=ex.text,
                gold=indices_to_spans(ex.text, ex.gold_chars),
                prediction=indices_to_spans(ex.text, chars),
                category=next(iter(error_categories([ex], [chars]))),
                truncated=result.get("truncated", False),
            )
        )
    metrics = span_metrics(examples, sets)
    metrics.update(
        gold_chars=sum(len(e.gold_chars) for e in examples),
        predicted_chars=sum(map(len, sets)),
        overlap_chars=sum(len(e.gold_chars & y) for e, y in zip(examples, sets)),
        error_categories=error_categories(examples, sets),
        truncated=sum(r["truncated"] for r in rows),
    )
    return metrics, rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sets", nargs="+", choices=DATA, default=["challenge_100", "challenge_20"])
    p.add_argument("--crf-only", action="store_true")
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    p.add_argument("--out", type=Path, default=ROOT / "outputs" / "runs")
    p.add_argument(
        "--check", action="store_true", help="Check rounding against the submitted tables"
    )
    args = p.parse_args()
    base = ROOT / "models" / "baselines"
    crf = BaselinePredictor(base, load_tfidf=False)
    if not crf.crf_bundle:
        p.error("Missing models/baselines/crf.joblib")
    predictors = {"crf_bio": crf.predict_crf}
    files = [base / "crf.joblib"]
    versions = ["scikit-learn", "sklearn-crfsuite", "python-crfsuite", "regex"]
    config = {}
    if not args.crf_only:
        if not (BEST / "model.safetensors").is_file():
            p.error("Missing final weights. Import the checkpoint first or use --crf-only.")
        from src.transformer.inference import ViSoBERTPredictor

        model = ViSoBERTPredictor(BEST, device=args.device)
        files += sorted(f for f in BEST.iterdir() if f.is_file())
        versions += ["torch", "transformers", "tokenizers"]
        predictors[FINAL] = model.predict
        config = dict(
            threshold=model.threshold, max_length=model.max_length, device=str(model.device)
        )
    fingerprint = {f.relative_to(ROOT).as_posix(): digest(f) for f in files}
    run = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:6]
    out = args.out / run
    ref = json.loads((ROOT / "outputs" / "report_reference.json").read_text(encoding="utf-8"))
    diff = []
    for name in args.sets:
        path = ROOT / DATA[name]
        examples = load_vihos_split(path) if name == "vihos_test" else load_prepared_csv(path)
        if not examples or len({e.id for e in examples}) != len(examples):
            raise ValueError(f"Missing or duplicate ID in {path}")
        result = dict(
            run=run,
            dataset=DATA[name],
            data_sha256=digest(path),
            model_files=fingerprint,
            python=platform.python_version(),
            packages={k: version(k) for k in versions},
            config=config,
            models={},
        )
        for model_name, func in predictors.items():
            metrics, rows = score(examples, func)
            result["models"][model_name] = metrics
            raw = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
            atomic(out / f"{name}_{model_name}.jsonl", raw)
            print(name, model_name, metrics, flush=True)
            if args.check and model_name == FINAL and name == "vihos_test":
                supplied = json.loads(
                    (ROOT / "outputs/source_audit.json").read_text(encoding="utf-8")
                )
                actual = {row["id"]: row for row in rows}
                for ex in supplied["examples"]:
                    row = actual[ex["id"]]
                    if (
                        row["prediction"] != ex["reported_prediction"]
                        or row["category"] != ex["category"]
                    ):
                        diff.append(f"Example differs: {ex['id']}")
            if args.check:
                for field, want in ref[name][model_name].items():
                    if abs(metrics[field] - want) > 0.00005:
                        diff.append(f"{name}/{model_name}/{field}: {metrics[field]} vs {want}")
                if model_name == FINAL and (
                    config["threshold"] != 0.3 or config["max_length"] != 96
                ):
                    diff.append(f"Unexpected final configuration {config}")
        atomic(out / f"{name}_results.json", json.dumps(result, ensure_ascii=False, indent=2))
    print(out)
    if diff:
        raise SystemExit("CHECK FAILED\n" + "\n".join(diff))


if __name__ == "__main__":
    main()
