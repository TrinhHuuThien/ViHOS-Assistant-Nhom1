"""Check ten saved classifiers against their stored test scores."""

import json
from src.baselines.tfidf import evaluate
from src.baselines.inference import BaselinePredictor
from src.data.processing import load_vihos_split
from src.evaluation.eval_challenge_100 import ROOT, atomic, digest


def main():
    data = ROOT / "data/raw/vihos/test.csv"
    test = load_vihos_split(data)
    ref = json.loads((ROOT / "outputs/history/tfidf_results.json").read_text("utf-8"))
    directory = ROOT / "models/baselines"
    baseline = BaselinePredictor(directory)
    if set(ref) != set(baseline.tfidf_models):
        raise ValueError("Expected all 10 saved classifiers")
    rows = {}
    for key, model in baseline.tfidf_models.items():
        scores = evaluate(model, test)
        for metric, value in scores.items():
            if abs(value - ref[key]["test"][metric]) > 1e-8:
                raise ValueError(f"Score mismatch {key}/{metric}: {value}")
        rows[key] = dict(test=scores, sha256=digest(directory / f"tfidf_{key}.joblib"))
        print(key, round(scores["f1"], 4))
    atomic(
        ROOT / "outputs/runs/tfidf_test.json",
        json.dumps(dict(data_sha256=digest(data), models=rows), indent=2),
    )


if __name__ == "__main__":
    main()
