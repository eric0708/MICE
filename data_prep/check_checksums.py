#!/usr/bin/env python3
"""Compare converted corpus files against reference_checksums.txt.

Each line of the reference is `<md5>  <file name>`. A file reports MATCH when it
is byte-identical to the corpus the published checkpoint was trained on, DIFFER
when it exists with other content, and MISSING when it is absent.

The mouse_lockbox files match only when the DeepLabCut pose step reproduces the
same pose output; see README.md.

    python data_prep/check_checksums.py --out-dir <out> [--names calms21 crim13 ...] [--strict]

Exit status is 1 with --strict if any checked file is DIFFER or MISSING.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import md5sum  # noqa: E402

REFERENCE = Path(__file__).resolve().parent / "reference_checksums.txt"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--names", nargs="+", default=None,
                    help="corpus names to check (default: every file in the reference)")
    ap.add_argument("--strict", action="store_true")
    a = ap.parse_args()

    bad = 0
    for line in REFERENCE.read_text().splitlines():
        if not line.strip():
            continue
        ref, fname = line.split()
        if a.names and not any(fname.startswith(f"{n}_") and
                               fname[len(n) + 1:] in ("train.json", "test.json")
                               for n in a.names):
            continue
        p = a.out_dir / fname
        if not p.is_file():
            status = "MISSING"
        else:
            status = "MATCH" if md5sum(p) == ref else "DIFFER"
        bad += status != "MATCH"
        print(f"  {status:<8} {fname}")
    return 1 if (a.strict and bad) else 0


if __name__ == "__main__":
    raise SystemExit(main())
