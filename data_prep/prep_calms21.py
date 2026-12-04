#!/usr/bin/env python3
"""CalMS21 task 1 -> MICE JSON.

CalMS21 task 1 ("classic classification") is already distributed in the JSON
layout MICE reads, so this step only takes the two released files out of the
archive (or a directory) and stores them under the corpus name:

    task1_classic_classification/calms21_task1_train.json -> <out-dir>/calms21_train.json
    task1_classic_classification/calms21_task1_test.json  -> <out-dir>/calms21_test.json

The content is not modified. It is, per sequence:
    keypoints    (T, 2, 2, 7) = (frames, mice, xy, keypoints), raw pixels of a
                 1024 x 570 frame
    annotations  (T,) ints, vocab attack 0, investigation 1, mount 2, other 3
    scores       (T, 2, 7) detector confidences (not read by MICE)
    metadata     {"vocab": ...}

The metadata carries no keypoint names and the coordinates are pixels, so load
the corpus under the name `calms21`: the loader keys both its CalMS21 keypoint
names and its 1024 x 570 frame size on that name.

Split: the official train/test split.

Usage
-----
    python data_prep/prep_calms21.py --raw-dir <dir> --out-dir <out>

<dir> may hold task1_classic_classification.zip, the extracted
task1_classic_classification/ folder, or the two JSON files themselves.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import md5sum  # noqa: E402

ZIP_NAME = "task1_classic_classification.zip"
SPLITS = {"train": "calms21_task1_train.json", "test": "calms21_task1_test.json"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, required=True,
                    help=f"directory holding {ZIP_NAME}, its extracted folder, "
                         f"or the two calms21_task1_*.json files")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--out-prefix", default="calms21")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    zip_path = args.raw_dir / ZIP_NAME
    for split, name in SPLITS.items():
        out = args.out_dir / f"{args.out_prefix}_{split}.json"
        candidates = [args.raw_dir / name,
                      args.raw_dir / "task1_classic_classification" / name]
        src = next((p for p in candidates if p.is_file()), None)
        if src is not None:
            shutil.copyfile(src, out)
            origin = str(src)
        elif zip_path.is_file():
            with zipfile.ZipFile(zip_path) as zf:
                member = next((m for m in zf.namelist() if m.endswith("/" + name) or m == name), None)
                if member is None:
                    raise SystemExit(f"{name} not found inside {zip_path}")
                with zf.open(member) as fi, open(out, "wb") as fo:
                    shutil.copyfileobj(fi, fo, length=1 << 24)
            origin = f"{zip_path}:{member}"
        else:
            raise SystemExit(f"neither {name} nor {ZIP_NAME} found under {args.raw_dir}")
        print(f"  {origin} -> {out}  ({out.stat().st_size / 1024 ** 2:.1f} MB, md5 {md5sum(out)})")


if __name__ == "__main__":
    main()
