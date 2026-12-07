#!/usr/bin/env python3
"""Verify the indexed raw trajectories without external dependencies."""

import csv
import hashlib
import re
import sys
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data" / "manifest.csv"
FIELDS = {"public_path", "source_archive_path", "run_id", "group", "bytes", "rows", "sha256"}
GROUPS = {"h2_gamma", "h2_kmesh", "diamond_ablation", "diamond_gamma", "diamond_homolog"}


def load_manifest():
    with MANIFEST.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames or set(reader.fieldnames) != FIELDS:
            raise ValueError("Unexpected manifest header")
        rows = list(reader)
    if len(rows) != 31:
        raise ValueError(f"Expected 31 manifest entries, got {len(rows)}")
    paths = [row["public_path"] for row in rows]
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate public path in manifest")
    return rows


def trajectory_path(row):
    rel = PurePosixPath(row["public_path"])
    if rel.is_absolute() or ".." in rel.parts or len(rel.parts) != 4:
        raise ValueError(f"Invalid trajectory path: {rel}")
    if rel.parts[:2] != ("data", "raw-trajectories"):
        raise ValueError(f"Unexpected trajectory path: {rel}")
    if row["group"] not in GROUPS or rel.parts[2] != row["group"]:
        raise ValueError(f"Unexpected group: {rel}")
    if rel.name != f"{row['run_id']}.csv":
        raise ValueError(f"Run ID does not match path: {rel}")
    path = ROOT.joinpath(*rel.parts)
    if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(ROOT):
        raise ValueError(f"Missing or unsafe trajectory: {rel}")
    return path


def verify(row):
    path = trajectory_path(row)
    if path.stat().st_size != int(row["bytes"]):
        raise ValueError(f"Size mismatch: {row['public_path']}")
    expected = row["sha256"]
    if not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise ValueError(f"Invalid SHA-256: {row['public_path']}")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch: {row['public_path']}")
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader, None)
        if not header or "energy" not in header or len(header) != len(set(header)):
            raise ValueError(f"Invalid CSV header: {row['public_path']}")
        count = 0
        for count, values in enumerate(reader, 1):
            if len(values) != len(header):
                raise ValueError(f"CSV row {count + 1} has wrong width: {row['public_path']}")
    if count != int(row["rows"]):
        raise ValueError(f"Row count mismatch: {row['public_path']}")


def main():
    rows = load_manifest()
    for row in rows:
        verify(row)
    indexed = {row["public_path"] for row in rows}
    actual = {path.relative_to(ROOT).as_posix() for path in (ROOT / "data/raw-trajectories").rglob("*.csv")}
    if indexed != actual:
        raise ValueError("Manifest and trajectory files do not match")
    print(f"Verified {len(rows)} trajectory files: size, SHA-256, CSV header, widths and rows")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, csv.Error) as exc:
        print(f"Verification failed: {exc}", file=sys.stderr)
        sys.exit(1)
