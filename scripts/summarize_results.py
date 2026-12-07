#!/usr/bin/env python3
"""Summarize recorded energy-column coverage; do not infer scientific claims."""

import csv
import math
import sys

from verify_checksums import load_manifest, trajectory_path, verify


def main():
    output = csv.writer(sys.stdout, lineterminator="\n")
    output.writerow(["public_path", "group", "run_id", "rows", "energy_finite", "energy_nonfinite"])
    for item in load_manifest():
        verify(item)
        finite = 0
        nonfinite = 0
        with trajectory_path(item).open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                value = float(row["energy"])
                if math.isfinite(value):
                    finite += 1
                else:
                    nonfinite += 1
        output.writerow([item["public_path"], item["group"], item["run_id"], item["rows"], finite, nonfinite])


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, csv.Error) as exc:
        print(f"Summary failed: {exc}", file=sys.stderr)
        sys.exit(1)
