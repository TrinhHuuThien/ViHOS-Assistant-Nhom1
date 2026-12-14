"""Validate split sizes, normalized overlap and supplied examples from section 5.5.2."""

import re, unicodedata, json
from src.evaluation.eval_challenge_100 import ROOT, atomic, digest
from src.data.processing import load_prepared_csv, load_vihos_split, indices_to_spans
from src.evaluation.metrics import error_categories

# These are group-provided predicted intervals. Never substitute them for model inference.
EXAMPLES = {
    2: ("partial_extra", [(25, 28)]),
    13: ("partial_extra", [(0, 7)]),
    60: ("boundary_shift", [(35, 43)]),
    15: ("boundary_shift", [(14, 19), (33, 35)]),
    22: ("false_positive_clean", [(0, 2)]),
    28: ("false_positive_clean", [(0, 1), (8, 10)]),
    5: ("missed_all", []),
    7: ("missed_all", []),
    63: ("partial_missing", [(25, 33)]),
    52: ("partial_missing", [(0, 10)]),
}


def key(t):
    return re.sub(r"[^\w]+", " ", unicodedata.normalize("NFC", t).casefold()).strip()


def run():
    paths = {f"vihos_{s}": ROOT / f"data/raw/vihos/{s}.csv" for s in ("train", "dev", "test")}
    paths.update(
        {
            s: ROOT / f"data/hard_negatives/{s}.csv"
            for s in ("train", "dev", "test", "challenge_100")
        }
    )
    splits = {
        s: (load_vihos_split if s.startswith("vihos_") else load_prepared_csv)(p)
        for s, p in paths.items()
    }
    new = splits["challenge_100"]
    norm = {key(e.text) for e in new}
    counts = [(len(a), sum(not e.gold_chars for e in a)) for a in splits.values()]
    if (
        counts
        != [(8844, 4552), (1106, 569), (1106, 575), (159, 159), (15, 10), (20, 13), (100, 60)]
        or len(norm) != 100
    ):
        raise ValueError(f"Splits differ from release: {counts}")
    data = {}
    for name, examples in splits.items():
        if len({e.id for e in examples}) != len(examples):
            raise ValueError(f"Duplicate ID: {name}")
        data[name] = dict(
            n=len(examples),
            clean=sum(not e.gold_chars for e in examples),
            gold_chars=sum(len(e.gold_chars) for e in examples),
            sha256=digest(paths[name]),
        )
        if name != "challenge_100":
            overlap = len(norm & {key(e.text) for e in examples})
            if overlap:
                raise ValueError(f"{name}: {overlap} overlapping samples")
            data[name]["normalized_overlap_challenge100"] = overlap
    overlaps = {}
    for a, b in [("train", "dev"), ("train", "test"), ("dev", "test")]:
        overlaps[a + "-" + b] = len(
            {e.text for e in splits["vihos_" + a]} & {e.text for e in splits["vihos_" + b]}
        )
    cases = []
    for index, (category, pairs) in EXAMPLES.items():
        e = splits["vihos_test"][index]
        pred = {i for a, b in pairs for i in range(a, b)}
        if any(not 0 <= a < b <= len(e.text) for a, b in pairs) or error_categories(
            [e], [pred]
        ) != {category: 1}:
            raise ValueError(e.id)
        cases.append(
            dict(
                id=e.id,
                category=category,
                text=e.text,
                gold=indices_to_spans(e.text, e.gold_chars),
                reported_prediction=indices_to_spans(e.text, pred),
            )
        )
    result = dict(
        splits=data,
        exact_overlap=overlaps,
        examples_source="Group-supplied predictions, gold and categories checked against the CSV.",
        examples=cases,
    )
    return result


if __name__ == "__main__":
    result = run()
    atomic(ROOT / "outputs/source_audit.json", json.dumps(result, ensure_ascii=False, indent=2))
    print(result["exact_overlap"], len(result["examples"]), "checked")
