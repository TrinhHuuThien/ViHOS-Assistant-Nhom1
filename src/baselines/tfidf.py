from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
from pyvi import ViTokenizer
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, roc_auc_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from src.common.constants import SEED
from src.common.io import save_json
from src.data.processing import load_vihos_split
from src.data.schema import SpanExample


class PyViTransformer(BaseEstimator, TransformerMixin):
    """Tách từ ghép tiếng Việt bằng pyvi trước khi đưa vào TF-IDF."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return [ViTokenizer.tokenize(str(text)) for text in X]


EXPERIMENT_CONFIGS = {
    # 1. Logistic Regression không tách từ
    "word": {
        "kind": "word",
        "classifier": "logreg",
        "use_pyvi": False,
        "desc": "Word n-gram (1,2) + Logistic Regression",
    },
    "char": {
        "kind": "char",
        "classifier": "logreg",
        "use_pyvi": False,
        "desc": "Char_wb n-gram (3,5) + Logistic Regression",
    },
    "combined": {
        "kind": "combined",
        "classifier": "logreg",
        "use_pyvi": False,
        "desc": "Word + Char_wb + Logistic Regression (Gốc)",
    },
    # 2. Mở rộng LinearSVC
    "word_linearsvc": {
        "kind": "word",
        "classifier": "linearsvc",
        "use_pyvi": False,
        "desc": "Word n-gram (1,2) + LinearSVC",
    },
    "char_linearsvc": {
        "kind": "char",
        "classifier": "linearsvc",
        "use_pyvi": False,
        "desc": "Char_wb n-gram (3,5) + LinearSVC",
    },
    "combined_linearsvc": {
        "kind": "combined",
        "classifier": "linearsvc",
        "use_pyvi": False,
        "desc": "Word + Char_wb + LinearSVC",
    },
    # 3. Mở rộng PyVi (Tách từ ghép tiếng Việt)
    "pyvi_word": {
        "kind": "word",
        "classifier": "logreg",
        "use_pyvi": True,
        "desc": "PyVi Word n-gram + Logistic Regression",
    },
    "pyvi_combined": {
        "kind": "combined",
        "classifier": "logreg",
        "use_pyvi": True,
        "desc": "PyVi Word + Char_wb + Logistic Regression",
    },
    # 4. Mở rộng PyVi + LinearSVC (Kết hợp cả hai)
    "pyvi_word_linearsvc": {
        "kind": "word",
        "classifier": "linearsvc",
        "use_pyvi": True,
        "desc": "PyVi Word n-gram + LinearSVC",
    },
    "pyvi_combined_linearsvc": {
        "kind": "combined",
        "classifier": "linearsvc",
        "use_pyvi": True,
        "desc": "PyVi Word + Char_wb + LinearSVC (Đề xuất)",
    },
}


def build_model(
    kind: str,
    c_value: float,
    classifier: str = "logreg",
    use_pyvi: bool = False,
) -> Pipeline:
    word = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=2,
        max_features=30000,
        sublinear_tf=True,
    )
    char = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=2,
        max_features=50000,
        sublinear_tf=True,
    )

    if kind == "word":
        features = word
    elif kind == "char":
        features = char
    elif kind == "combined":
        features = FeatureUnion([("word", word), ("char", char)])
    else:
        raise ValueError(f"Loai TF-IDF khong hop le: {kind}")

    steps = []
    if use_pyvi:
        steps.append(("pyvi", PyViTransformer()))
    steps.append(("features", features))

    if classifier == "linearsvc":
        clf = LinearSVC(
            C=c_value,
            max_iter=2000,
            class_weight="balanced",
            random_state=SEED,
            dual="auto",
        )
    elif classifier == "logreg":
        clf = LogisticRegression(
            C=c_value,
            max_iter=1000,
            class_weight="balanced",
            random_state=SEED,
        )
    else:
        raise ValueError(f"Loai classifier khong hop le: {classifier}")

    steps.append(("classifier", clf))
    return Pipeline(steps)


def evaluate(model: Pipeline, examples: list[SpanExample]) -> dict[str, float]:
    texts = [example.text for example in examples]
    gold = np.asarray([example.sentence_label for example in examples])
    prediction = model.predict(texts)

    if hasattr(model, "predict_proba"):
        score = model.predict_proba(texts)[:, 1]
    else:
        score = model.decision_function(texts)

    precision, recall, f1, _ = precision_recall_fscore_support(
        gold, prediction, average="binary", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(gold, prediction)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc_score(gold, score)),
    }


def train_tfidf(
    data_dir: Path,
    output_dir: Path,
    experiments: list[str] | None = None,
) -> dict[str, object]:
    train = load_vihos_split(data_dir / "train.csv", "train")
    dev = load_vihos_split(data_dir / "dev.csv", "dev")
    test = load_vihos_split(data_dir / "test.csv", "test")
    output_dir.mkdir(parents=True, exist_ok=True)

    target_keys = experiments or list(EXPERIMENT_CONFIGS.keys())
    results: dict[str, object] = {}

    print("=" * 80)
    print(f"BẮT ĐẦU HUẤN LUYỆN {len(target_keys)} MÔ HÌNH TF-IDF BIẾN THỂ")
    print("=" * 80)

    for exp_key in target_keys:
        if exp_key not in EXPERIMENT_CONFIGS:
            raise KeyError(f"Khong tim thay cau hinh thuc nghiem: {exp_key}")
        cfg = EXPERIMENT_CONFIGS[exp_key]
        desc = cfg["desc"]
        print(f"\n>>> Dang huan luyen: [{exp_key}] — {desc}")

        trials: list[dict[str, float]] = []
        best_model = None
        best_trial = None

        for c_value in (0.5, 1.0, 2.0):
            model = build_model(
                kind=cfg["kind"],
                c_value=c_value,
                classifier=cfg["classifier"],
                use_pyvi=cfg["use_pyvi"],
            )
            model.fit(
                [example.text for example in train],
                [example.sentence_label for example in train],
            )
            metrics = evaluate(model, dev)
            trial = {"C": c_value, **metrics}
            trials.append(trial)
            if best_trial is None or metrics["f1"] > best_trial["f1"]:
                best_model = model
                best_trial = trial

        assert best_model is not None and best_trial is not None
        test_metrics = evaluate(best_model, test)
        joblib.dump(best_model, output_dir / f"tfidf_{exp_key}.joblib")
        results[exp_key] = {
            "description": desc,
            "selected_on_dev": best_trial,
            "test": test_metrics,
            "trials": trials,
        }
        print(
            f"    -> Dev best C={best_trial['C']} (F1={best_trial['f1']:.4f}) "
            f"| Test Acc={test_metrics['accuracy']:.4f}, F1={test_metrics['f1']:.4f}, AUC={test_metrics['roc_auc']:.4f}"
        )

    save_json(output_dir / "tfidf_results.json", results)
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/vihos"))
    parser.add_argument("--output-dir", type=Path, default=Path("models/baselines"))
    parser.add_argument(
        "--experiments",
        nargs="*",
        help="Danh sach ma thuc nghiem can chay (mac dinh: chay tat ca 10 cau hinh)",
    )
    args = parser.parse_args()
    from src.baselines.tfidf import train_tfidf as train_serializable
    train_serializable(args.data_dir, args.output_dir, args.experiments)


if __name__ == "__main__":
    main()
