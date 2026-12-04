#!/usr/bin/env python3
"""MABe 2025 Kaggle tracks (AdaptableSnail, NiftyGoldfinch) -> MICE JSON.

Source
------
The MABe 2025 Kaggle challenge "MABe-mouse-behavior-detection". Each lab is a
subdirectory with one parquet file per video:

    <raw-dir>/train.csv
    <raw-dir>/train_tracking/<Lab>/<video_id>.parquet    video_frame, mouse_id, bodypart, x, y
    <raw-dir>/train_annotation/<Lab>/<video_id>.parquet  agent_id, target_id, action, start_frame, stop_frame

AdaptableSnail and NiftyGoldfinch are mouse datasets; the names are the
challenge's lab codenames. Each lab is converted independently, so running
one lab or both gives the same files.

Per lab
-------
* keypoint names: `body_parts_tracked` of the train.csv row for the first video
  (sorted by video id) that has an annotation file. Every sequence in the lab
  uses that list; tracked bodyparts not in it are dropped.
* n_mice: the largest number of distinct mouse_ids among the first 10 tracking
  files (sorted). Within a video, mouse_ids are sorted and assigned to slots
  0, 1, ...; ids beyond n_mice are dropped and missing animals stay at (0, 0).
* coordinates: x / video_width_pix and y / video_height_pix of that video's
  train.csv row. Frames the tracking file does not cover stay at (0, 0).
* label type: if any two annotation intervals in the lab overlap, the lab is
  multi-label -- annotations are (T, n_labels) 0/1 and the vocab is the sorted
  action names. Otherwise it is mutually exclusive -- annotations are (T,)
  ints, `other` is class 0, the sorted actions follow, and where intervals
  touch the higher class index wins. Intervals are inclusive of stop_frame.
  Agent and target ids are not used: a behaviour is a frame-level event.
* split: 80/20 at the video level, stratified so every label present in the
  lab occurs in both splits (`_common.stratified_split`, seed 42).

Output
------
    <out-dir>/adaptablesnail_{train,test}.json
    <out-dir>/niftygoldfinch_{train,test}.json
Keypoints are stored as (T, n_mice, 2, K) = (frames, mice, xy, keypoints); the
loader detects and transposes this layout. Metadata carries vocab,
bodypart_names, mutually_exclusive and n_mice.

Usage
-----
    python data_prep/prep_mabe2025.py --raw-dir <MABe-mouse-behavior-detection> --out-dir <out>
    python data_prep/prep_mabe2025.py --raw-dir ... --out-dir ... --labs NiftyGoldfinch
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import dump_json, stratified_split  # noqa: E402

DEFAULT_LABS = ["AdaptableSnail", "NiftyGoldfinch"]


def has_overlaps(ann_files: List[Path]) -> bool:
    """True if any two intervals within any one annotation file overlap."""
    for af in ann_files:
        pf = pq.read_table(af)
        starts = pf.column("start_frame").to_pylist()
        stops = pf.column("stop_frame").to_pylist()
        intervals = list(zip(starts, stops))
        for i in range(len(intervals)):
            for j in range(i + 1, len(intervals)):
                if intervals[j][0] <= intervals[i][1] and intervals[i][0] <= intervals[j][1]:
                    return True
    return False


def load_sequence(track_path: Path, ann_path: Path, bodypart_names: List[str],
                  vocab: Dict[str, int], img_w: float, img_h: float,
                  n_mice: int, mutually_exclusive: bool
                  ) -> Tuple[np.ndarray, np.ndarray]:
    """Return kps (T, n_mice, K, 2) float32 and annot ((T,) int32 or (T, L) int8)."""
    K = len(bodypart_names)
    kp_idx = {name: i for i, name in enumerate(bodypart_names)}

    pf = pq.read_table(track_path)
    vid_frames = pf.column("video_frame").to_pylist()
    mouse_ids = pf.column("mouse_id").to_pylist()
    bodyparts = pf.column("bodypart").to_pylist()
    xs = pf.column("x").to_pylist()
    ys = pf.column("y").to_pylist()

    T = max(vid_frames) + 1
    kps = np.zeros((T, n_mice, K, 2), dtype=np.float32)

    mid_to_slot = {mid: slot for slot, mid in enumerate(sorted(set(mouse_ids)))}
    for frame, mid, bp, x, y in zip(vid_frames, mouse_ids, bodyparts, xs, ys):
        ki = kp_idx.get(bp)
        slot = mid_to_slot.get(mid)
        if ki is None or slot is None or slot >= n_mice:
            continue
        kps[frame, slot, ki, 0] = x / img_w
        kps[frame, slot, ki, 1] = y / img_h

    n_labels = len(vocab)
    if mutually_exclusive:
        annot = np.zeros(T, dtype=np.int32)          # 0 = other
        prio_arr = np.full(T, -1, dtype=np.int32)
    else:
        annot = np.zeros((T, n_labels), dtype=np.int8)

    if ann_path.exists():
        pf_a = pq.read_table(ann_path)
        actions = pf_a.column("action").to_pylist()
        starts = pf_a.column("start_frame").to_pylist()
        stops = pf_a.column("stop_frame").to_pylist()
        for action, s, e in zip(actions, starts, stops):
            ci = vocab.get(action)
            if ci is None:
                continue
            sl = slice(max(0, s), min(T, e + 1))
            if mutually_exclusive:
                mask = prio_arr[sl] < ci             # higher class index wins
                annot[sl][mask] = ci
                prio_arr[sl][mask] = ci
            else:
                annot[sl, ci] = 1

    return kps, annot


def save_json(seq_ids, kps_all, annot_all, vocab, bodypart_names,
              mutually_exclusive, n_mice, out_path: Path) -> Tuple[int, Dict[str, int], float]:
    out: Dict = {}
    total_frames = 0
    for sid in seq_ids:
        kps = kps_all[sid]
        total_frames += kps.shape[0]
        out[sid] = {
            "keypoints": kps.transpose(0, 1, 3, 2).tolist(),   # (T, M, xy, K)
            "annotations": annot_all[sid].tolist(),
            "metadata": {
                "vocab": vocab,
                "bodypart_names": bodypart_names,
                "mutually_exclusive": mutually_exclusive,
                "n_mice": n_mice,
            },
        }
    size_mb = dump_json(out, out_path)

    inv = {v: k for k, v in vocab.items()}
    if mutually_exclusive:
        a = np.concatenate([annot_all[s] for s in seq_ids])
        counts = {inv[c]: int((a == c).sum()) for c in inv}
    else:
        a = np.concatenate([annot_all[s] for s in seq_ids], axis=0)
        counts = {inv[c]: int(a[:, c].sum()) for c in range(len(vocab))}
    return total_frames, counts, size_mb


def convert_lab(lab: str, raw_dir: Path, out_dir: Path, out_prefix: str,
                video_meta: Dict[str, Dict], test_ratio: float, seed: int) -> None:
    ann_files = sorted((raw_dir / "train_annotation" / lab).glob("*.parquet"))
    track_dir = raw_dir / "train_tracking" / lab
    if not ann_files:
        raise SystemExit(f"[{lab}] no annotation parquets under "
                         f"{raw_dir / 'train_annotation' / lab}")

    bodypart_names: List[str] = video_meta.get(ann_files[0].stem, {}).get("bodyparts", [])
    if not bodypart_names and track_dir.exists():
        track_files = sorted(track_dir.glob("*.parquet"))
        if track_files:
            pf_t = pq.read_table(track_files[0], columns=["bodypart"])
            bodypart_names = sorted(set(pf_t.column("bodypart").to_pylist()))

    n_mice = 2
    if track_dir.exists():
        mice_per_seq = set()
        for tf in sorted(track_dir.glob("*.parquet"))[:10]:
            pf_t = pq.read_table(tf, columns=["mouse_id"])
            mice_per_seq.add(len(set(pf_t.column("mouse_id").to_pylist())))
        if mice_per_seq:
            n_mice = max(mice_per_seq)

    mutually_exclusive = not has_overlaps(ann_files)

    all_actions: Set[str] = set()
    for af in ann_files:
        all_actions.update(pq.read_table(af, columns=["action"]).column("action").to_pylist())
    sorted_actions = sorted(all_actions)
    if mutually_exclusive:
        vocab = {"other": 0}
        for i, label in enumerate(sorted_actions, start=1):
            vocab[label] = i
    else:
        vocab = {label: i for i, label in enumerate(sorted_actions)}

    print(f"=== {lab}: {len(ann_files)} annotated videos")
    print(f"  bodyparts ({len(bodypart_names)}): {bodypart_names}")
    print(f"  n_mice={n_mice}  mutually_exclusive={mutually_exclusive}")
    print(f"  vocab: {vocab}")

    kps_all: Dict[str, np.ndarray] = {}
    annot_all: Dict[str, np.ndarray] = {}
    label_sets: Dict[str, Set[int]] = {}
    for af in ann_files:
        sid = af.stem
        track_path = track_dir / af.name
        if not track_path.exists():
            print(f"  [skip] {sid}: no tracking file")
            continue
        vm = video_meta.get(sid, {})
        img_w, img_h = vm.get("w", 0), vm.get("h", 0)
        if img_w == 0 or img_h == 0:
            # no frame size in train.csv: estimate it from the coordinates
            pf_t = pq.read_table(track_path, columns=["x", "y"])
            img_w = float(np.percentile(pf_t.column("x").to_pylist(), 99.5)) * 1.05
            img_h = float(np.percentile(pf_t.column("y").to_pylist(), 99.5)) * 1.05
            print(f"  [warn] {sid}: no frame size in train.csv; using {img_w:.1f}x{img_h:.1f}")

        kps, annot = load_sequence(track_path, af, bodypart_names, vocab,
                                   img_w, img_h, n_mice, mutually_exclusive)
        kps_all[sid], annot_all[sid] = kps, annot
        if mutually_exclusive:
            label_sets[sid] = set(np.unique(annot).tolist())
        else:
            label_sets[sid] = set(int(ci) for ci in np.where(annot.any(axis=0))[0])
        print(f"  {sid:<12} T={kps.shape[0]:>7}  frame {img_w:g}x{img_h:g}")

    if not kps_all:
        raise SystemExit(f"[{lab}] no sequences loaded")

    train_ids, test_ids = stratified_split(sorted(kps_all), label_sets,
                                           test_ratio=test_ratio, seed=seed)
    print(f"  split: {len(train_ids)} train / {len(test_ids)} test   test={test_ids}")

    for split, ids in (("train", train_ids), ("test", test_ids)):
        p = out_dir / f"{out_prefix}_{split}.json"
        n_fr, counts, mb = save_json(ids, kps_all, annot_all, vocab, bodypart_names,
                                     mutually_exclusive, n_mice, p)
        print(f"  wrote {p}  ({len(ids)} seqs, {n_fr:,} frames, {mb:.1f} MB)")
        print(f"    labels: {counts}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, required=True,
                    help="root of the extracted Kaggle MABe-mouse-behavior-detection data")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--labs", nargs="+", default=DEFAULT_LABS,
                    help="lab subdirectories to convert; output prefix is the "
                         "lab name lower-cased (default: %(default)s)")
    ap.add_argument("--test-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    video_meta: Dict[str, Dict] = {}
    with open(args.raw_dir / "train.csv") as f:
        for row in csv.DictReader(f):
            try:
                bps = json.loads(row["body_parts_tracked"])
            except Exception:
                bps = []
            video_meta[row["video_id"]] = {
                "w": float(row["video_width_pix"]) if row["video_width_pix"] else 0,
                "h": float(row["video_height_pix"]) if row["video_height_pix"] else 0,
                "bodyparts": bps,
            }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for lab in args.labs:
        convert_lab(lab, args.raw_dir, args.out_dir, lab.lower(), video_meta,
                    args.test_ratio, args.seed)


if __name__ == "__main__":
    main()
