#!/usr/bin/env python3
"""MABe22 mouse triplets -> event-clip MICE JSON at native 30 fps.

Source
------
The MABe22 mouse-triplet benchmark (Sun et al., ICML 2023), from the CaltechDATA
record for MABe22. Two files are needed, in one directory:

    keypoints : mouse_triplet_test.npy   (also distributed as submission_data.npy)
                pickled dict {"sequences": {seq_id: {"keypoints": (1800, 3, 12, 2)}}}
                pixel coordinates, 3 mice x 12 keypoints, 30 fps
    labels    : mouse_triplets_test_labels.npy
                pickled dict {"vocabulary", "label_array" (n_tasks, total_frames),
                              "frame_number_map" {seq_id: (start, end)}}

Labels
------
Four behaviours from the MABe22 task vocabulary, plus a background class:
    chases               = chases
    huddles              = huddles
    oral_contact         = oral_ear_contact OR oral_oral_contact
    oral_genital_contact = oral_genital_contact
    other                = none of the four
Annotations are (T, 5) multi-hot floats (`mutually_exclusive: false`); NaN task
values count as 0. Every frame has at least one active column.

Clips
-----
Per recording, runs of frames with any of the four behaviours are found; runs
separated by fewer than --merge-gap frames are merged into one bout; each bout
is padded by --pad frames on both sides; a padded bout shorter than
--min-clip-len is expanded symmetrically about its centre to that length; clips
are clamped to the recording (shifted inward at an edge to keep the minimum
length); clips that then overlap are merged. Recordings with no event yield no
clip. Clip ids are `<seq_id>_cNNN`.

Coordinates are divided isotropically by 850 (or by the largest coordinate over
the first 200 recordings that yield a clip, if that is larger), and rounded to
--round-dp decimals.

Split
-----
By SOURCE RECORDING, so clips from one recording never straddle the split: the
sorted ids of recordings with at least one clip are permuted with
numpy.random.default_rng(--seed) and the first round(--val-frac * n) form the
test split. The script refuses to write if any behaviour is missing from a split.

Output
------
    <out-dir>/mabe22_clips_train.json, <out-dir>/mabe22_clips_test.json
Keypoints are (T, 3, 12, 2). Metadata carries vocab, bodypart_names (the
12-slot MABe22 skeleton, identical to the universal skeleton), n_mice=3, fps,
and `behaviour_labels` / `background_label` / `macro_exclude`, which name `other`
as the background class to leave out of macro averages.

Usage
-----
    python data_prep/prep_mabe22_clips.py --raw-dir <dir with the two .npy> --out-dir <out>
    python data_prep/prep_mabe22_clips.py --raw-dir ... --out-dir ... --probe   # statistics only
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import dump_json_chunked  # noqa: E402

LABELS = [("chases",               ["chases"]),
          ("huddles",              ["huddles"]),
          ("oral_contact",         ["oral_ear_contact", "oral_oral_contact"]),
          ("oral_genital_contact", ["oral_genital_contact"])]
BODYPARTS = ["nose", "left_ear", "right_ear", "head_midpoint",
             "left_forepaw", "right_forepaw", "mouse_center",
             "left_hindpaw", "right_hindpaw", "tail_base",
             "mid_backend", "tail_end"]
KEYPOINT_FILES = ("mouse_triplet_test.npy", "submission_data.npy")
LABEL_FILE = "mouse_triplets_test_labels.npy"


def load_npy(p):
    o = np.load(p, allow_pickle=True)
    if isinstance(o, np.ndarray) and o.dtype == object and o.shape == ():
        o = o.item()
    return o


def runs(mask):
    """contiguous True runs as (start, end_exclusive)"""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


def clips_for(any_mask, T, min_len, pad, merge_gap):
    """event runs -> merged, padded, length-floored clips"""
    ev = runs(any_mask)
    if not ev:
        return []
    merged = [list(ev[0])]
    for a, b in ev[1:]:
        if a - merged[-1][1] < merge_gap:
            merged[-1][1] = b
        else:
            merged.append([a, b])
    out = []
    for a, b in merged:
        a2, b2 = a - pad, b + pad
        if b2 - a2 < min_len:                      # centre-expand to the floor
            c = (a2 + b2) // 2
            a2, b2 = c - min_len // 2, c + (min_len - min_len // 2)
        a2 = max(0, a2); b2 = min(T, b2)
        if b2 - a2 < min_len:                      # at a recording edge
            if T < min_len:
                continue
            a2 = max(0, min(a2, T - min_len)); b2 = a2 + min_len
        out.append((int(a2), int(b2)))
    out.sort()                                     # merge overlaps created by padding
    fin = [list(out[0])]
    for a, b in out[1:]:
        if a <= fin[-1][1]:
            fin[-1][1] = max(fin[-1][1], b)
        else:
            fin.append([a, b])
    return [tuple(x) for x in fin]


def find_keypoint_file(raw_dir: Path) -> Path:
    for name in KEYPOINT_FILES:
        if (raw_dir / name).is_file():
            return raw_dir / name
    raise SystemExit(f"no keypoint file in {raw_dir}; expected one of {KEYPOINT_FILES}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, required=True,
                    help=f"directory holding {LABEL_FILE} and one of {KEYPOINT_FILES}")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--out-prefix", default="mabe22_clips")
    ap.add_argument("--min-clip-len", type=int, default=128,
                    help="floor on clip length in frames; must exceed the training "
                         "seq_len, since shorter sequences yield no windows")
    ap.add_argument("--pad", type=int, default=32,
                    help="context frames added on each side of an event bout")
    ap.add_argument("--merge-gap", type=int, default=32,
                    help="events closer than this many frames form one bout")
    ap.add_argument("--val-frac", type=float, default=0.3,
                    help="fraction of source recordings held out as the test split")
    ap.add_argument("--max-recordings", type=int, default=0,
                    help="0 = all recordings; otherwise a random subset of this size")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--round-dp", type=int, default=5)
    ap.add_argument("--probe", action="store_true", help="report statistics, write nothing")
    a = ap.parse_args()

    lb = load_npy(a.raw_dir / LABEL_FILE)
    voc = list(lb["vocabulary"]); la = lb["label_array"]; fnm = lb["frame_number_map"]
    print(f"[load] labels: {len(fnm)} recordings, vocabulary {len(voc)} tasks")

    def label_rows(sid):
        s, e = fnm[sid]
        return np.stack([
            np.logical_or.reduce([np.nan_to_num(la[voc.index(t), s:e], nan=0.0) > 0
                                  for t in srcs])
            for _, srcs in LABELS], 0)                      # (4, T)

    ids = sorted(fnm.keys())
    rng = np.random.default_rng(a.seed)
    if a.max_recordings:
        ids = list(rng.permutation(ids)[:a.max_recordings])

    # ---- plan the clips from labels only ----------------------------------
    print(f"[plan] min_len={a.min_clip_len} pad={a.pad} merge_gap={a.merge_gap}")
    plan = {}; n_frame = 0; lens = []
    for sid in ids:
        R4 = label_rows(sid)
        cl = clips_for(R4.any(axis=0), R4.shape[1], a.min_clip_len, a.pad, a.merge_gap)
        if cl:
            plan[sid] = cl; n_frame += sum(b - x for x, b in cl)
            lens += [b - x for x, b in cl]
    lens = np.array(lens)
    print(f"  recordings with >=1 event: {len(plan)}/{len(ids)}")
    print(f"  clips: {len(lens):,}   frames: {n_frame:,}")
    if len(lens):
        print(f"  clip length: min={lens.min()} med={int(np.median(lens))} "
              f"max={lens.max()} mean={lens.mean():.0f}")

    # ---- recording-level split --------------------------------------------
    perm = rng.permutation(sorted(plan))
    n_val = int(round(len(perm) * a.val_frac))
    val_ids, train_ids = set(perm[:n_val]), set(perm[n_val:])
    for nm, g in (("train", train_ids), ("test", val_ids)):
        c = sum(len(plan[s]) for s in g)
        f = sum(b - x for s in g for x, b in plan[s])
        print(f"  {nm}: {len(g)} recordings, {c:,} clips, {f:,} frames")

    # ---- per-label rates and split coverage -------------------------------
    names = [n for n, _ in LABELS]
    tot = np.zeros(4, dtype=np.int64); nf = 0; n_bg = 0
    cov = {nm: {"train": 0, "test": 0} for nm in names}
    for sid, cl in plan.items():
        R4 = label_rows(sid)
        which = "train" if sid in train_ids else "test"
        seen = np.zeros(4, bool)
        for x, b in cl:
            seg = R4[:, x:b]
            tot += seg.sum(axis=1); nf += seg.shape[1]
            n_bg += int((seg.sum(axis=0) == 0).sum())
            seen |= seg.any(axis=1)
        for j, nm in enumerate(names):
            if seen[j]:
                cov[nm][which] += 1
    print(f"\n[labels] background (-> `other`): {n_bg:,} frames = {100.0*n_bg/max(nf,1):.2f}%")
    print(f"  {'label':<22}{'%pos':>8}{'train recs':>12}{'test recs':>11}")
    miss = []
    for j, nm in enumerate(names):
        print(f"  {nm:<22}{100.0*tot[j]/max(nf,1):8.2f}{cov[nm]['train']:12}{cov[nm]['test']:11}")
        if not (cov[nm]["train"] and cov[nm]["test"]):
            miss.append(nm)
    if a.probe:
        print("\n[probe] wrote nothing.")
        return
    if miss:
        raise SystemExit(f"{miss} missing from a split")

    # ---- write -------------------------------------------------------------
    kp_path = find_keypoint_file(a.raw_dir)
    print(f"\n[load] keypoints: {kp_path.name}")
    kpd = load_npy(kp_path)["sequences"]
    names_out = names + ["other"]
    meta = {"vocab": {n: i for i, n in enumerate(names_out)},
            "bodypart_names": BODYPARTS,
            "behaviour_labels": names,
            "background_label": "other",
            "macro_exclude": ["other"],
            "mutually_exclusive": False, "n_mice": 3, "fps": 30,
            "source": "mabe22-ORIGINAL-release event clips, native 30fps",
            "label_sources": {n: s for n, s in LABELS},
            "min_clip_len": a.min_clip_len, "pad": a.pad,
            "merge_gap": a.merge_gap, "split": "by source recording"}
    mx = max(float(kpd[s]["keypoints"].max()) for s in list(plan)[:200])
    scale = 850.0 if mx <= 850.0 else mx
    print(f"[write] coord scale {scale}")
    for split, group in (("train", train_ids), ("test", val_ids)):
        out = {}
        for sid in sorted(group):
            k_all = np.asarray(kpd[sid]["keypoints"], dtype=np.float64) / scale
            R4 = label_rows(sid).T.astype(np.float64)          # (T, 4)
            for ci, (x, b) in enumerate(plan[sid]):
                seg = R4[x:b]
                oth = (seg.sum(axis=1) == 0).astype(np.float64)[:, None]
                out[f"{sid}_c{ci:03d}"] = {
                    "keypoints": np.round(k_all[x:b], a.round_dp).tolist(),
                    "annotations": np.concatenate([seg, oth], axis=1).tolist(),
                    "metadata": meta}
        p = a.out_dir / f"{a.out_prefix}_{split}.json"
        t0 = time.time()
        mb = dump_json_chunked(out, p)
        print(f"[write] {p}  ({len(out)} clips, {mb:.0f} MB, {time.time()-t0:.0f}s)")
        del out


if __name__ == "__main__":
    main()
