#!/usr/bin/env python3
"""Mouse Lockbox (Reiske et al., 2025) -> MICE JSON.

The dataset ships videos and per-frame action labels but no pose, so this is a
three-step pipeline:

  1. extract   the top-down AVIs and the *_labels.csv files from the labeled
               tar archives (mlb-labeled-mouse291.tar, mlb-labeled-mouse324.tar);
  2. pose      run DeepLabCut SuperAnimal `superanimal_topviewmouse`
               (hrnet_w32 pose model, fasterrcnn_resnet50_fpn_v2 detector,
               pcutoff 0) on every top-down video;
  3. json      pair each label CSV with its pose file, build per-frame
               multi-label annotations, split, and write the JSONs.

Steps 1 and 2 are skipped per file when their output already exists, so an
interrupted run can be resumed. DeepLabCut 3.x is needed only for step 2;
`--skip-pose` runs step 3 on pose files produced elsewhere.

Raw layout
----------
    <raw-dir>/mlb-labeled-mouse291.tar
    <raw-dir>/mlb-labeled-mouse324.tar
    (mlb-meta.tar and the unlabeled archives are not needed)

Working files go to --work-dir (default <out-dir>/mouse_lockbox_work):
    videos/  *_top-down-view.avi      labels/  *_labels.csv
    pose/    *_superanimal_topviewmouse_hrnet_w32_fasterrcnn_resnet50_fpn_v2.h5

Keypoints
---------
The 27 SuperAnimal TopViewMouse bodyparts, in the order of the pose file, one
mouse per sequence. The first individual of the DLC output is used. x and y are
divided by the video's frame width and height (read with OpenCV; 1936 x 1216 if
the video is absent); NaN becomes 0. The loader maps 12 of the 27 names onto the
universal skeleton and drops the rest. If the pose and label lengths differ,
both are truncated to the shorter.

Labels (default --label-mode action_mechanism --agreement either)
------------------------------------------------------------------
12 multi-label classes, action x mechanism, no background class:
     0 proximity_lever   1 proximity_stick   2 proximity_ball   3 proximity_sliding_door
     4 paw_touch_lever   5 paw_touch_stick   6 paw_touch_ball   7 paw_touch_sliding_door
     8 bite_lever        9 bite_stick       10 bite_ball       11 bite_sliding_door
A class is active on a frame if annotator A1 OR A2 marks it (`--agreement both`
requires both). Annotations are (T, 12) 0/1 floats, `mutually_exclusive: false`.
Sequences with fewer than --min-labeled-frames frames carrying any label, and
sequences whose keypoints are all zero, are skipped.

Split
-----
80/20 at the sequence level, stratified so every class occurs in both splits
(`_common.stratified_split`, seed 42).

Output
------
    <out-dir>/mouse_lockbox_train.json, <out-dir>/mouse_lockbox_test.json
Keypoints are stored as (T, 1, 2, 27) = (frames, mice, xy, keypoints); the
loader detects and transposes this layout.

Usage
-----
    python data_prep/prep_mouse_lockbox.py --raw-dir <dir with mlb-labeled-*.tar> --out-dir <out>
    python data_prep/prep_mouse_lockbox.py --raw-dir ... --out-dir ... --skip-pose --pose-dir <h5 dir>
"""
from __future__ import annotations

import argparse
import csv
import sys
import tarfile
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import dump_json, stratified_split  # noqa: E402

_ACTIONS = ["proximity", "paw_touch", "bite"]
_MECHANISMS = ["lever", "stick", "ball", "sliding_door"]

ACTION_VOCAB: Dict[str, int] = {"proximity": 0, "paw_touch": 1, "bite": 2}
ACTION_MECH_VOCAB: Dict[str, int] = {
    f"{a}_{m}": i for i, (a, m) in
    enumerate((a, m) for a in _ACTIONS for m in _MECHANISMS)
}

DEFAULT_IMG_W, DEFAULT_IMG_H = 1936.0, 1216.0

# suffixes DLC appends after the video stem in its output file names
_DLC_SUFFIXES = ["_superanimal_", "DLC_", "DLC-"]


# ── step 1: extraction ────────────────────────────────────────────────────────

def extract_tars(raw_dir: Path, video_dir: Path, label_dir: Path) -> None:
    video_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    tar_files = sorted(raw_dir.glob("mlb-labeled-*.tar"))
    if not tar_files:
        raise FileNotFoundError(f"no mlb-labeled-*.tar under {raw_dir}")
    for tar_path in tar_files:
        print(f"  extracting {tar_path.name}")
        with tarfile.open(tar_path) as tf:
            for member in tf.getmembers():
                name = member.name
                if name.endswith("top-down-view.avi"):
                    out = video_dir / Path(name).name
                elif name.endswith("_labels.csv"):
                    out = label_dir / Path(name).name
                else:
                    continue
                if not out.exists():
                    fobj = tf.extractfile(member)
                    if fobj:
                        out.write_bytes(fobj.read())
    print(f"  -> {len(list(video_dir.glob('*.avi')))} top-down videos, "
          f"{len(list(label_dir.glob('*.csv')))} label CSVs")


# ── step 2: pose estimation ───────────────────────────────────────────────────

def _pose_exists(video_path: Path, pose_dir: Path) -> bool:
    stem = video_path.stem
    return bool(list(pose_dir.glob(f"{stem}*.csv")) or
                list(pose_dir.glob(f"{stem}*.pickle")) or
                list(pose_dir.glob(f"{stem}*.h5")))


def run_dlc_superanimal(video_dir: Path, pose_dir: Path, batch_size: int = 8) -> None:
    """DeepLabCut SuperAnimal TopViewMouse on every AVI without existing output."""
    try:
        import deeplabcut
    except ImportError:
        raise SystemExit("DeepLabCut is required for the pose step "
                         "(Python >= 3.10): pip install 'deeplabcut[modelzoo]==3.0.0rc14'. "
                         "Or pass --skip-pose with --pose-dir.")
    pose_dir.mkdir(parents=True, exist_ok=True)
    videos = sorted(video_dir.glob("*.avi"))
    if not videos:
        raise FileNotFoundError(f"no AVI files in {video_dir}")
    todo = [v for v in videos if not _pose_exists(v, pose_dir)]
    print(f"  {len(videos) - len(todo)}/{len(videos)} videos already have pose; "
          f"running DLC on {len(todo)}")
    if not todo:
        return
    paths = [str(v) for v in todo]
    if hasattr(deeplabcut, "video_inference_superanimal"):        # DeepLabCut 3.x
        deeplabcut.video_inference_superanimal(
            paths,
            superanimal_name="superanimal_topviewmouse",
            model_name="hrnet_w32",
            detector_name="fasterrcnn_resnet50_fpn_v2",
            videotype="avi",
            dest_folder=str(pose_dir),
            batch_size=batch_size,
            detector_batch_size=batch_size,
            pcutoff=0.0,
        )
    elif hasattr(deeplabcut, "analyze_videos_superanimal"):       # DeepLabCut 2.3
        deeplabcut.analyze_videos_superanimal(
            paths,
            superanimal_name="superanimal_topviewmouse",
            videotype="avi",
            dest_folder=str(pose_dir),
            batch_size=batch_size,
            pcutoff=0.0,
        )
    else:
        raise SystemExit(f"no SuperAnimal inference function in DeepLabCut "
                         f"{deeplabcut.__version__}")


# ── step 3: reading pose + labels ─────────────────────────────────────────────

def _strip_dlc_suffix(stem: str) -> str:
    for marker in _DLC_SUFFIXES:
        idx = stem.find(marker)
        if idx != -1:
            return stem[:idx]
    return stem


def _read_dlc_h5(h5_path: Path, img_w: float, img_h: float) -> Tuple[np.ndarray, List[str]]:
    """DLC HDF5 -> (T, K, 2) normalised keypoints and the K bodypart names.

    Columns are (scorer, [individuals,] bodyparts, coords); the scorer level is
    dropped and, if present, the first individual is taken.
    """
    import pandas as pd
    df = pd.read_hdf(h5_path)
    if isinstance(df.columns, pd.MultiIndex):
        df = df[df.columns.get_level_values(0)[0]]
    if isinstance(df.columns, pd.MultiIndex) and df.columns.nlevels == 3:
        df = df[df.columns.get_level_values(0)[0]]
    kp_names = df.columns.get_level_values(0).unique().tolist()
    T, K = len(df), len(kp_names)
    kps = np.zeros((T, K, 2), dtype=np.float32)
    for ki, bp in enumerate(kp_names):
        bp_df = df[bp]
        x_col = "x" if "x" in bp_df.columns else bp_df.columns[0]
        y_col = "y" if "y" in bp_df.columns else bp_df.columns[1]
        kps[:, ki, 0] = (bp_df[x_col].to_numpy() / img_w).astype(np.float32)
        kps[:, ki, 1] = (bp_df[y_col].to_numpy() / img_h).astype(np.float32)
    return np.nan_to_num(kps, nan=0.0, posinf=0.0, neginf=0.0), kp_names


def _read_dlc_csv(csv_path: Path, img_w: float, img_h: float) -> Tuple[np.ndarray, List[str]]:
    """DLC CSV (rows: scorer, bodyparts, coords, then one row per frame)."""
    with open(csv_path, newline="") as f:
        reader = list(csv.reader(f))
    cols = list(zip(reader[1][1:], reader[2][1:]))
    kp_names: List[str] = []
    for bp, _ in cols:
        if bp not in kp_names:
            kp_names.append(bp)
    kp_idx = {n: i for i, n in enumerate(kp_names)}
    data_rows = reader[3:]
    kps = np.full((len(data_rows), len(kp_names), 2), np.nan, dtype=np.float32)
    for t, row in enumerate(data_rows):
        vals = row[1:]
        for ci, (bp, coord) in enumerate(cols):
            try:
                v = float(vals[ci])
            except (ValueError, IndexError):
                continue
            if coord == "x":
                kps[t, kp_idx[bp], 0] = v / img_w
            elif coord == "y":
                kps[t, kp_idx[bp], 1] = v / img_h
    return np.nan_to_num(kps, nan=0.0), kp_names


def read_pose(pose_path: Path, img_w: float, img_h: float) -> Tuple[np.ndarray, List[str]]:
    if pose_path.suffix == ".h5":
        return _read_dlc_h5(pose_path, img_w, img_h)
    return _read_dlc_csv(pose_path, img_w, img_h)


def parse_label_csv(csv_path: Path, agreement: str, label_mode: str,
                    vocab: Dict[str, int]) -> np.ndarray:
    """Label CSV -> (T, n_labels) 0/1 float32, merging annotators A1 and A2."""
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    annot = np.zeros((len(rows), len(vocab)), dtype=np.float32)
    am_pairs: Set[Tuple[str, str]] = set()
    for col in rows[0].keys():
        for a in _ACTIONS:
            for m in _MECHANISMS:
                if col.startswith(f"{a}_{m}_"):
                    am_pairs.add((a, m))
    for action, mech in sorted(am_pairs):
        key = action if label_mode == "action" else f"{action}_{mech}"
        if key not in vocab:
            continue
        li = vocab[key]
        c1, c2 = f"{action}_{mech}_A1", f"{action}_{mech}_A2"
        for t, row in enumerate(rows):
            v1 = float(row.get(c1, 0) or 0)
            v2 = float(row.get(c2, 0) or 0)
            active = (v1 > 0 and v2 > 0) if agreement == "both" else (v1 > 0 or v2 > 0)
            if active:
                annot[t, li] = 1.0
    return annot


def video_dims(video_path: Path) -> Tuple[float, float]:
    try:
        import cv2
    except ImportError:
        print(f"  [warn] OpenCV not installed; using {DEFAULT_IMG_W:g}x{DEFAULT_IMG_H:g}")
        return DEFAULT_IMG_W, DEFAULT_IMG_H
    cap = cv2.VideoCapture(str(video_path))
    w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    cap.release()
    return float(w), float(h)


def seq_stem(filename: str) -> str:
    """'<stem>_top-down-view.avi' / '<stem>_labels.csv' -> '<stem>'."""
    stem = Path(filename).stem
    if stem.endswith("_labels"):
        stem = stem[: -len("_labels")]
    for suffix in ("_top-down-view", "_front-view", "_side-view"):
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def save_json(seq_ids, kps_all, annot_all, kp_names, vocab, out_path: Path) -> None:
    out: Dict = {}
    for sid in seq_ids:
        # (T, K, 2) -> (T, 1, 2, K) = (frames, mice, xy, keypoints)
        kps = kps_all[sid][:, np.newaxis, :, :].transpose(0, 1, 3, 2)
        out[sid] = {
            "keypoints": kps.tolist(),
            "annotations": annot_all[sid].tolist(),
            "metadata": {
                "vocab": vocab,
                "keypoint_names": kp_names,
                "n_mice": 1,
                "mutually_exclusive": False,
            },
        }
    size_mb = dump_json(out, out_path, allow_nan=False)
    a = np.concatenate([annot_all[s] for s in seq_ids], axis=0)
    inv = {v: k for k, v in vocab.items()}
    counts = "  ".join(f"{inv[i]}:{int(a[:, i].sum())}" for i in range(len(vocab)) if a[:, i].sum() > 0)
    print(f"  wrote {out_path}  ({len(seq_ids)} seqs, {size_mb:.1f} MB)")
    print(f"    labels: {counts}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, required=True,
                    help="directory holding mlb-labeled-mouse291.tar and mlb-labeled-mouse324.tar")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--out-prefix", default="mouse_lockbox")
    ap.add_argument("--work-dir", type=Path, default=None,
                    help="extracted videos/labels and pose output "
                         "(default <out-dir>/mouse_lockbox_work)")
    ap.add_argument("--video-dir", type=Path, default=None, help="default <work-dir>/videos")
    ap.add_argument("--label-dir", type=Path, default=None, help="default <work-dir>/labels")
    ap.add_argument("--pose-dir", type=Path, default=None, help="default <work-dir>/pose")
    ap.add_argument("--skip-extract", action="store_true",
                    help="videos and label CSVs are already extracted")
    ap.add_argument("--skip-pose", action="store_true",
                    help="pose files already exist in --pose-dir; do not run DeepLabCut")
    ap.add_argument("--label-mode", choices=["action", "action_mechanism"],
                    default="action_mechanism",
                    help="'action_mechanism': 12 classes (MICE corpus); 'action': 3 classes")
    ap.add_argument("--agreement", choices=["either", "both"], default="either",
                    help="merge annotators A1/A2 with OR ('either', MICE corpus) or AND")
    ap.add_argument("--test-ratio", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dlc-batch-size", type=int, default=8)
    ap.add_argument("--min-labeled-frames", type=int, default=10,
                    help="skip sequences with fewer frames carrying any label")
    args = ap.parse_args()

    work = args.work_dir or args.out_dir / "mouse_lockbox_work"
    video_dir = args.video_dir or work / "videos"
    label_dir = args.label_dir or work / "labels"
    pose_dir = args.pose_dir or work / "pose"
    vocab = ACTION_VOCAB if args.label_mode == "action" else ACTION_MECH_VOCAB
    print(f"Mouse Lockbox: label-mode={args.label_mode} agreement={args.agreement} "
          f"({len(vocab)} classes)")

    print("\n[1/3] extract")
    if args.skip_extract:
        print(f"  skipped (videos {video_dir}, labels {label_dir})")
    else:
        extract_tars(args.raw_dir, video_dir, label_dir)

    print("\n[2/3] pose")
    if args.skip_pose:
        print(f"  skipped (pose {pose_dir})")
    else:
        run_dlc_superanimal(video_dir, pose_dir, args.dlc_batch_size)

    print("\n[3/3] json")
    label_files = sorted(label_dir.glob("*_labels.csv"))
    if not label_files:
        raise SystemExit(f"no *_labels.csv in {label_dir}")
    stem_to_label = {seq_stem(p.name): p for p in label_files}

    # prefer .h5 over .csv for the same sequence; ignore DLC's auxiliary files
    stem_to_pose: Dict[str, Path] = {}
    candidates = (sorted(pose_dir.glob("*.h5")) + sorted(pose_dir.glob("*.csv"))
                  if pose_dir.exists() else [])
    for p in candidates:
        if any(p.stem.endswith(s) for s in ("_before_adapt", "_labeled_before_adapt")):
            continue
        s = seq_stem(_strip_dlc_suffix(p.stem))
        stem_to_pose.setdefault(s, p)

    common = sorted(set(stem_to_label) & set(stem_to_pose))
    missing = sorted(set(stem_to_label) - set(stem_to_pose))
    if missing:
        print(f"  [warn] {len(missing)} label files have no pose file, e.g. {missing[0]}")
    if not common:
        raise SystemExit(f"no label CSV in {label_dir} has a matching pose file in {pose_dir}")

    kps_all: Dict[str, np.ndarray] = {}
    annot_all: Dict[str, np.ndarray] = {}
    label_sets: Dict[str, Set[int]] = {}
    kp_names: List[str] = []
    for stem in common:
        annot = parse_label_csv(stem_to_label[stem], args.agreement, args.label_mode, vocab)
        labeled = int((annot.sum(axis=1) > 0).sum())
        if labeled < args.min_labeled_frames:
            print(f"  [skip] {stem}: only {labeled} labelled frames")
            continue
        video = video_dir / f"{stem}_top-down-view.avi"
        img_w, img_h = video_dims(video) if video.exists() else (DEFAULT_IMG_W, DEFAULT_IMG_H)
        kps, kp_names = read_pose(stem_to_pose[stem], img_w, img_h)
        T = min(kps.shape[0], annot.shape[0])
        if kps.shape[0] != annot.shape[0]:
            print(f"  [warn] {stem}: pose T={kps.shape[0]} vs label T={annot.shape[0]}; "
                  f"truncating to {T}")
        kps, annot = kps[:T], annot[:T]
        if np.all(kps == 0):
            print(f"  [skip] {stem}: keypoints are all zero")
            continue
        kps_all[stem], annot_all[stem] = kps, annot
        label_sets[stem] = set(int(c) for c in np.where(annot.sum(axis=0) > 0)[0])
        print(f"  {stem:<60} T={T:>6} labelled={labeled:>6} frame {img_w:g}x{img_h:g}")

    if not kps_all:
        raise SystemExit("no sequences survived")
    print(f"  keypoints ({len(kp_names)}): {kp_names}")

    train_ids, test_ids = stratified_split(sorted(kps_all), label_sets,
                                           args.test_ratio, args.seed)
    print(f"  split: {len(train_ids)} train / {len(test_ids)} test")
    save_json(train_ids, kps_all, annot_all, kp_names, vocab,
              args.out_dir / f"{args.out_prefix}_train.json")
    save_json(test_ids, kps_all, annot_all, kp_names, vocab,
              args.out_dir / f"{args.out_prefix}_test.json")


if __name__ == "__main__":
    main()
