from __future__ import annotations

import argparse
from pathlib import Path

from src.common.io import load_json, save_json


def build_comparison(root: Path) -> dict[str, object]:
    result: dict[str, object] = {}

    tfidf_path = root / "models" / "baselines" / "tfidf_results.json"
    if tfidf_path.exists():
        tfidf = load_json(tfidf_path)
        for kind, payload in tfidf.items():
            entry = {
                "task": "sentence_classification",
                "test": payload["test"],
            }
            if "description" in payload:
                entry["description"] = payload["description"]
            result[f"tfidf_{kind}"] = entry

    crf_path = root / "models" / "baselines" / "crf_results.json"
    if crf_path.exists():
        crf = load_json(crf_path)
        result["crf_bio"] = {"task": "span_detection", "test": crf["test"]}

    for name in ("visobert_base", "visobert_hard_negative", "visobert_context_final"):
        path = root / "models" / name / "training_results.json"
        if path.exists():
            payload = load_json(path)
            result[name] = {
                "task": "contextual_span_detection",
                "test": payload.get("evaluation", {}).get("test"),
                "challenge_test": payload.get("evaluation", {}).get("challenge_test"),
                "threshold": payload.get("threshold"),
            }

    output = root / "outputs" / "runs" / "model_comparison.json"
    save_json(output, result)
    print(f"Saved: {output}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    build_comparison(args.root.resolve())


if __name__ == "__main__":
    main()

