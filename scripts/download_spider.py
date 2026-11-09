"""Download the official Spider release and unpack it into data/spider/.

Usage: python scripts/download_spider.py [--dest data/spider] [--force]
Requires the `download` extra (gdown).
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

# File id of spider_data.zip, linked from https://yale-lily.github.io/spider
GDRIVE_ID = "1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J"
REQUIRED = ["train_spider.json", "train_others.json", "dev.json", "tables.json", "database"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def find_release_root(extracted: Path) -> Path:
    """Return the directory inside the archive that holds the Spider files."""
    for candidate in [extracted, *sorted(p for p in extracted.iterdir() if p.is_dir())]:
        if all((candidate / name).exists() for name in REQUIRED):
            return candidate
    raise SystemExit(f"Archive does not contain the expected files: {REQUIRED}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dest", type=Path, default=Path("data/spider"))
    parser.add_argument("--force", action="store_true", help="replace an existing download")
    args = parser.parse_args()

    if args.dest.exists() and any(args.dest.iterdir()):
        if not args.force:
            print(f"{args.dest} already has data; pass --force to replace it.")
            return 0
        shutil.rmtree(args.dest)

    import gdown

    args.dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.dest.parent) as tmp:
        archive = Path(tmp) / "spider_data.zip"
        if gdown.download(id=GDRIVE_ID, output=str(archive), quiet=False) is None:
            raise SystemExit("Google Drive download failed; it may be rate limited, retry later.")
        print(f"sha256 {sha256(archive)}  size {archive.stat().st_size}")

        extracted = Path(tmp) / "extracted"
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(extracted)
        shutil.move(str(find_release_root(extracted)), str(args.dest))

    print(f"Spider is ready in {args.dest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
