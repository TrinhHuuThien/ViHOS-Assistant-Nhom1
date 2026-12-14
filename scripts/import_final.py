"""Import only the group's own final checkpoint from a separate local project."""

import argparse
import json
from pathlib import Path
import shutil
import tempfile
import hashlib

ROOT = Path(__file__).resolve().parents[1]
LOCATION = Path("models/visobert_context_final/best")
DEFAULT = Path(r"D:\xlnntn_nhom1_final")
REQUIRED = ("model.safetensors", "config.json", "vihos_metadata.json", "tokenizer_config.json")
ALLOWED = REQUIRED + (
    "tokenizer.json",
    "special_tokens_map.json",
    "sentencepiece.bpe.model",
    "added_tokens.json",
)


def validate(folder):
    for name in REQUIRED:
        path = folder / name
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(path)
    if not any(
        (folder / n).is_file() and (folder / n).stat().st_size
        for n in ("tokenizer.json", "sentencepiece.bpe.model")
    ):
        raise FileNotFoundError("Missing tokenizer")
    config = json.loads((folder / "config.json").read_text("utf-8-sig"))
    meta = json.loads((folder / "vihos_metadata.json").read_text("utf-8-sig"))
    if (
        meta.get("threshold") != 0.3
        or meta.get("max_length") != 96
        or config.get("model_type") != "xlm-roberta"
    ):
        raise ValueError("Expected ViSoBERT final: XLM-R, threshold 0.30, max_length 96")
    if (folder / "model.safetensors").stat().st_size < 1_000_000:
        raise ValueError("Invalid weights or Git LFS pointer")


def import_from(source, dest):
    source = source.resolve()
    origin = source / LOCATION if (source / LOCATION).is_dir() else source
    validate(origin)
    if dest.exists():
        validate(dest)
        if origin.resolve() != dest.resolve():
            for filename in ALLOWED:
                a, b = origin / filename, dest / filename
                if a.exists() != b.exists() or (a.exists() and file_hash(a) != file_hash(b)):
                    raise FileExistsError(
                        f"Existing checkpoint differs at {filename}. Use a fresh folder."
                    )
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "best"
        stage.mkdir()
        for filename in ALLOWED:
            if (origin / filename).is_file():
                shutil.copy2(origin / filename, stage / filename)
        validate(stage)
        stage.rename(dest)


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    dest = ROOT / LOCATION
    source = args.source or (ROOT if dest.is_dir() else DEFAULT)
    import_from(source, dest)
    print("Final checkpoint SHA256:", file_hash(dest / "model.safetensors"))
    old = source / "outputs/challenge_100_results.json"
    if old.is_file():
        json.loads(old.read_text("utf-8-sig"))
        archived = (
            ROOT
            / "outputs"
            / "runs"
            / "original"
            / ("challenge_100_" + file_hash(old)[:12] + ".json")
        )
        archived.parent.mkdir(parents=True, exist_ok=True)
        if not archived.exists():
            shutil.copy2(old, archived)
        print("Original JSON:", archived)


if __name__ == "__main__":
    main()
