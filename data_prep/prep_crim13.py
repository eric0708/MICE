#!/usr/bin/env python3
"""CRIM13 (MABe 2025 Kaggle release) -> MICE JSON.

Source
------
The CRIM13 corpus MICE uses is the CRIM13 track of the MABe 2025 Kaggle
challenge ("MABe-mouse-behavior-detection"), which ships CRIM13 as MARS-tracked
pose in parquet form:

    <raw-dir>/train.csv
    <raw-dir>/train_tracking/CRIM13/<video_id>.parquet    video_frame, mouse_id, bodypart, x, y
    <raw-dir>/train_annotation/CRIM13/<video_id>.parquet  agent_id, target_id, action, start_frame, stop_frame

Keypoints
---------
7 MARS bodyparts per mouse, in this channel order:
    ear_left, ear_right, hip_left, hip_right, neck, nose, tail_base
Coordinates are divided by a fixed 640 x 480 frame for every video, including
the two that train.csv lists at 656 x 490. Mouse 1 is slot 0 and
mouse 2 is slot 1. Frames that the tracking file does not cover (including any
before the first tracked frame) stay at (0, 0), the loader's "absent" sentinel.

Labels
------
One integer per frame (mutually exclusive):
    other 0, approach 1, attack 2, disengage 3, mount 4, rear 5, selfgroom 6, sniff 7
Frames outside every annotated interval are `other`. Where intervals overlap,
the higher-priority behaviour wins:
    attack > mount > approach > sniff > rear > selfgroom > disengage > other
Intervals are inclusive of stop_frame.

Split
-----
80/20 at the recording level, stratified so every label occurs in both splits
(`_common.stratified_split`, seed 42).

Output
------
    <out-dir>/crim13_train.json, <out-dir>/crim13_test.json
Keypoints are stored as (T, 2, 2, 7) = (frames, mice, xy, keypoints); the loader
detects and transposes this layout. Metadata holds only `vocab`, so the corpus
must be loaded under the name `crim13`, which supplies the keypoint names above.

Usage
-----
    python data_prep/prep_crim13.py --raw-dir <MABe-mouse-behavior-detection> --out-dir <out>
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import dump_json, stratified_split  # noqa: E402

KP_NAMES = ["ear_left", "ear_right", "hip_left", "hip_right", "neck", "nose", "tail_base"]
K = len(KP_NAMES)
KP_IDX = {name: i for i, name in enumerate(KP_NAMES)}

IMG_W = 640.0
IMG_H = 480.0

CRIM13_VOCAB: Dict[str, int] = {
    "other":     0,
    "approach":  1,
    "attack":    2,
    "disengage": 3,
    "mount":     4,
    "rear":      5,
    "selfgroom": 6,
    "sniff":     7,
}
CRIM13_IDX2NAME = {v: k for k, v in CRIM13_VOCAB.items()}

# overlap resolution: the higher value wins
LABEL_PRIORITY: Dict[str, int] = {
    "other": 0, "disengage": 1, "selfgroom": 2, "rear": 3,
    "sniff": 4, "approach": 5, "mount": 6, "attack": 7,
}


def load_sequence(track_path: Path, ann_path: Path
                  ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (kps_mouse1 (T,K,2), kps_mouse2 (T,K,2), annot (T,) int32)."""
    pf = pq.read_table(track_path)
    vid_frames = pf.column("video_frame").to_pylist()
    mouse_ids = pf.column("mouse_id").to_pylist()
    bodyparts = pf.column("bodypart").to_pylist()
    xs = pf.column("x").to_pylist()
    ys = pf.column("y").to_pylist()

    T = max(vid_frames) + 1
    kps0 = np.zeros((T, K, 2), dtype=np.float32)
    kps1 = np.zeros((T, K, 2), dtype=np.float32)

    for frame, mid, bp, x, y in zip(vid_frames, mouse_ids, bodyparts, xs, ys):
        ki = KP_IDX.get(bp)
        if ki is None:
            continue
        nx, ny = x / IMG_W, y / IMG_H
        if mid == 1:
            kps0[frame, ki] = (nx, ny)
        elif mid == 2:
            kps1[frame, ki] = (nx, ny)

    annot = np.zeros(T, dtype=np.int32)  # 0 = other
    if ann_path.exists():
        pf_a = pq.read_table(ann_path)
        actions = pf_a.column("action").to_pylist()
        starts = pf_a.column("start_frame").to_pylist()
        stops = pf_a.column("stop_frame").to_pylist()

        priority = np.full(T, LABEL_PRIORITY["other"], dtype=np.int32)
        for action, s, e in zip(actions, starts, stops):
            if action not in CRIM13_VOCAB:
                continue
            p = LABEL_PRIORITY[action]
            ci = CRIM13_VOCAB[action]
            sl = slice(max(0, s), min(T, e + 1))
            mask = priority[sl] < p
            annot[sl][mask] = ci
            priority[sl][mask] = p

    return kps0, kps1, annot


def save_json(seq_ids: List[str], kps0_all, kps1_all, annot_all, out_path: Path) -> None:
    out: Dict = {}
    for sid in seq_ids:
        # (T, 2, K, 2) -> (T, 2, 2, K) = (frames, mice, xy, keypoints)
        kps = np.stack([kps0_all[sid], kps1_all[sid]], axis=1).transpose(0, 1, 3, 2)
        out[sid] = {
            "keypoints": kps.tolist(),
            "annotations": annot_all[sid].tolist(),
            "metadata": {"vocab": CRIM13_VOCAB},
        }
    size_mb = dump_json(out, out_path)
    all_annots = np.concatenate([annot_all[s] for s in seq_ids])
    counts = {CRIM13_IDX2NAME[c]: int((all_annots == c).sum())
              for c in sorted(CRIM13_IDX2NAME) if (all_annots == c).any()}
    print(f"  wrote {out_path}  ({len(seq_ids)} seqs, {size_mb:.1f} MB)")
    print(f"    labels: {', '.join(f'{k}:{v}' for k, v in sorted(counts.items()))}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, required=True,
                    help="root of the extracted Kaggle MABe-mouse-behavior-detection data")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--out-prefix", default="crim13")
    ap.add_argument("--test-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    track_dir = args.raw_dir / "train_tracking" / "CRIM13"
    ann_dir = args.raw_dir / "train_annotation" / "CRIM13"
    seq_files = sorted(track_dir.glob("*.parquet"))
    if not seq_files:
        raise SystemExit(f"no parquet files in {track_dir}")

    print(f"CRIM13: {len(seq_files)} sequences, frame {int(IMG_W)}x{int(IMG_H)}, "
          f"K={K} {KP_NAMES}")

    kps0_all: Dict[str, np.ndarray] = {}
    kps1_all: Dict[str, np.ndarray] = {}
    annot_all: Dict[str, np.ndarray] = {}
    label_sets: Dict[str, Set[int]] = {}
    for f in seq_files:
        sid = f.stem
        kps0, kps1, annot = load_sequence(f, ann_dir / f.name)
        kps0_all[sid], kps1_all[sid], annot_all[sid] = kps0, kps1, annot
        label_sets[sid] = set(int(v) for v in np.unique(annot))
        print(f"  {sid:<15} T={len(annot):>7}  "
              f"{[CRIM13_IDX2NAME[c] for c in sorted(label_sets[sid])]}")

    all_ids = [f.stem for f in seq_files]
    train_ids, test_ids = stratified_split(all_ids, label_sets,
                                           test_ratio=args.test_ratio, seed=args.seed)
    print(f"split: {len(train_ids)} train / {len(test_ids)} test")
    print(f"  test: {test_ids}")

    save_json(train_ids, kps0_all, kps1_all, annot_all,
              args.out_dir / f"{args.out_prefix}_train.json")
    save_json(test_ids, kps0_all, kps1_all, annot_all,
              args.out_dir / f"{args.out_prefix}_test.json")


if __name__ == "__main__":
    main()
