"""Attach the verified public Git history to an extracted ZIP. No commit or push."""

from pathlib import Path
import os
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
URL = "https://github.com/TrinhHuuThien/ViHOS-Assistant-Nhom1.git"
BASE = "0a597a96f5b4cea9fec0befef6c6a82a87061ed3"


def attach(root, remote, expected):
    if any((p / ".git").exists() for p in (root, *root.parents)):
        raise SystemExit("Existing Git tree found. Use a fresh, separate extraction.")
    with tempfile.TemporaryDirectory(dir=root.parent) as temp:
        subprocess.run(
            ["git", "clone", "--no-checkout", "--single-branch", "--branch", "main", remote, temp],
            check=True,
        )
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=temp, text=True).strip()
        if head != expected:
            raise SystemExit(f"Remote changed to {head}. Review new commits before merging.")
        subprocess.run(["git", "read-tree", "HEAD"], cwd=temp, check=True)
        os.rename(Path(temp) / ".git", root / ".git")
    subprocess.run(["git", "status", "--short"], cwd=root, check=True)


if __name__ == "__main__":
    attach(ROOT, URL, BASE)
