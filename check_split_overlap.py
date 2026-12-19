"""Find byte-identical images shared by dataset splits before training.

Run python check_split_overlap.py data/train data/val data/test
Pass two or more distinct, non-nested image directories. Exit codes are 0 for clean splits,
1 for overlap and 2 for invalid or unreadable inputs. Re-encoded images
and adjacent frames need separate review.
"""

import argparse
import hashlib
import os
from pathlib import Path


def fail_read(error):
    raise error


def images(root):
    for directory, _, names in os.walk(root, onerror=fail_read):
        for name in sorted(names):
            path = Path(directory) / name
            if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff", ".tif"}:
                yield path


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.digest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("splits", nargs="+", type=Path)
    args = parser.parse_args()
    if len(args.splits) < 2:
        parser.error("provide at least two split directories")

    matches = {}
    try:
        roots = set()
        for split in args.splits:
            resolved = split.resolve(strict=True)
            if resolved in roots:
                parser.error(f"repeated split directory: {split}")
            roots.add(resolved)
        for root in roots:
            if any(parent in roots for parent in root.parents):
                parser.error(f"split nested inside another split: {root}")

        for index, root in enumerate(args.splits):
            count = 0
            for path in images(root):
                matches.setdefault(digest(path), {}).setdefault(index, []).append(path)
                count += 1
            if not count:
                parser.error(f"no supported images in {root}")
    except OSError as error:
        parser.error(str(error))

    overlaps = 0
    for group in matches.values():
        if len(group) > 1:
            overlaps += 1
            print("Shared image:", *(str(p) for paths in group.values() for p in paths))
    print(f"{overlaps} unique images shared across splits")
    return int(overlaps > 0)


if __name__ == "__main__":
    raise SystemExit(main())
