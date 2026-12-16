"""Build a local release from known folders. Never include a virtualenv or Git history."""

import argparse
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from datetime import datetime
from import_final import ROOT, LOCATION, validate, ALLOWED


def selected(full=False):
    for directory in ["app", "src", "scripts", "extension", "configs", "tests", "data", "outputs"]:
        for path in sorted((ROOT / directory).rglob("*")):
            rel = path.relative_to(ROOT)
            if (
                "__pycache__" in rel.parts
                or "runs" in rel.parts
                or ".pytest_cache" in rel.parts
                or path.is_symlink()
                or not path.is_file()
                or path.suffix in (".pyc", ".tmp", ".log")
                or path.name.startswith((".env", "~$"))
            ):
                continue
            if path.name != ".gitkeep" and path.suffix not in {
                ".py",
                ".ps1",
                ".json",
                ".jsonl",
                ".css",
                ".html",
                ".js",
                ".cjs",
                ".yaml",
                ".md",
                ".txt",
                ".csv",
                ".gitkeep",
            }:
                continue
            yield path
    for name in [
        ".gitignore",
        ".gitattributes",
        ".dockerignore",
        "Dockerfile",
        "constraints-runtime.txt",
        "requirements.txt",
        "requirements-transformer.txt",
        "README.md",
        "CHAY_DU_AN.md",
        "EXPERIMENT_RESULTS.md",
        "FINAL_HANDOFF.md",
        "filter_comment_yt.md",
        "START.cmd",
        "BASELINES.cmd",
    ]:
        yield ROOT / name
    for optional_doc in ("XLNNTN_Nhom01.docx", "XLNNTN_Nhom01.pdf"):
        doc_path = ROOT / optional_doc
        if doc_path.is_file():
            yield doc_path
    baseline = ROOT / "models/baselines"
    if len(list(baseline.glob("tfidf_*.joblib"))) != 10 or not (baseline / "crf.joblib").exists():
        raise FileNotFoundError("Missing baselines")
    for ext in ("*.joblib", "*_results.json"):
        yield from sorted(baseline.glob(ext))
    hist = ROOT / "models/visobert_context_final/training_results.json"
    if hist.exists():
        yield hist
    if full:
        validate(ROOT / LOCATION)
        for key in ALLOWED:
            f = ROOT / LOCATION / key
            if f.is_file():
                yield f


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--full", action="store_true")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    files = list(selected(args.full))
    for f in files:
        if not f.is_file():
            raise FileNotFoundError(f)
    if not (ROOT / "data/raw/vihos/test.csv").exists():
        raise FileNotFoundError("Missing ViHOS CSV")
    dest = args.out or ROOT / "dist" / datetime.now().strftime("ViHOS_%Y%m%d_%H%M%S.zip")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(dest, "x", ZIP_DEFLATED, compresslevel=6) as z:
        for f in files:
            z.write(f, "ViHOS_Assistant/" + f.relative_to(ROOT).as_posix())
    print(dest)


if __name__ == "__main__":
    main()
