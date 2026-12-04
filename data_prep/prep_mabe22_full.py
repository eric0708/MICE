#!/usr/bin/env python3
"""MABe22 mouse triplets, full-recording version -> MICE JSON.

This is the MABe22 corpus the released checkpoint in weights/ was pretrained on.
It is pretraining data only: it carries no behaviour labels (one all-zero
column, vocab {"class_0": 0}). For a labelled MABe22 benchmark use
prep_mabe22_clips.py.

Input: the MABe22 window cache
------------------------------
The keypoints are not the official MABe22 tracks. They come from a multi-mouse
DeepLabCut model (12 bodyparts per mouse) run on the MABe22 video-release
videos resized to 448 x 448, cut into per-video window caches:

    <raw-dir>/{train,test}/<video_id>.pt     (a parent holding pretrain/{train,test}/ also works)

Each cache is a torch-saved dict with
    keypoints   (S, 3, F, 12, C)  x, y in [0, 1] (pixels / 448), C >= 2
    metadata    list of S dicts with start_frame, mouse_order, ...
    ds_stride   temporal subsampling of the windows (4: F = 32 per 128 frames)
S windows = time windows x 3 focal animals; each time span appears once per
focal animal with the mouse axis rotated focal-first. Neither these caches nor
the DeepLabCut model are part of the public MABe22 release; see README.md.

Conversion
----------
Per video (ids and order from --split-file):
  1. un-window onto the subsampled clock: frame f of a window lands at
     start_frame // ds_stride + f; the first window to cover a frame supplies
     it, and every window's mouse axis is permuted back to the order of the
     first window's `mouse_order`, so a slot is the same animal throughout;
  2. keep x, y; coordinates already in [0, 1] are left unscaled;
  3. NaN -> 0;
  4. emit each maximal run of covered frames that is at least --min-length long
     as its own sequence, named `<video_id>` if it spans the whole covered range,
     else `<video_id>__<start:06d>`; shorter runs are dropped.
Annotations are one all-zero column per frame.

Split
-----
`mabe22_full_split.json` (shipped next to this script) lists the train and test
video ids. They are disjoint; only videos with a cache file are converted.

Output
------
    <out-dir>/mabe22_full_train.json, <out-dir>/mabe22_full_test.json
Keypoints are (T, 3, 12, 2). Metadata holds `bodypart_names` (the 12-slot
universal skeleton, in order), so the loader maps keypoints by name whatever the
corpus is called.

Usage
-----
    python data_prep/prep_mabe22_full.py --raw-dir <window cache> --out-dir <out>
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import dump_json  # noqa: E402

# Cache channel order; identical to the universal 12-slot skeleton.
MABE_KP_NAMES: List[str] = [
    "nose", "left_ear", "right_ear", "head_midpoint",
    "left_forepaw", "right_forepaw", "mouse_center",
    "left_hindpaw", "right_hindpaw", "tail_base", "mid_backend", "tail_end",
]
K_MAX = 12
N_MAX = 4
DEFAULT_SPLIT = Path(__file__).resolve().parent / "mabe22_full_split.json"


# ── cache reading ─────────────────────────────────────────────────────────────

def _as_numpy(x) -> Optional[np.ndarray]:
    import torch
    if x is None:
        return None
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    if isinstance(x, np.ndarray):
        return x
    return np.asarray(x)


def read_cache(path: Path) -> Dict[str, Any]:
    import torch
    try:
        d = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        d = torch.load(path, map_location="cpu")
    kps = _as_numpy(d.get("keypoints"))
    if kps is None:
        raise ValueError(f"{path.name}: no 'keypoints' field")
    if kps.ndim == 4:                       # one window stored unbatched
        kps = kps[None, ...]
    if kps.ndim != 5:
        raise ValueError(f"{path.name}: unexpected keypoints shape {kps.shape}")
    kps = kps[..., :2].astype(np.float32)   # (windows, mice, frames, K, 2)

    labels = d.get("frame_labels_majority")
    if labels is None:
        labels = d.get("frame_labels")
    lmask = d.get("frame_mask_majority")
    if lmask is None:
        lmask = d.get("frame_mask")
    return {
        "keypoints": kps,
        "labels": _as_numpy(labels),
        "label_mask": _as_numpy(lmask),
        "label_name": d.get("label_name"),
        "metadata": d.get("metadata") or [],
        "ds_stride": int(d.get("ds_stride", 1)),
    }


def resolve_cache_path(cache_root: Path, split: str, video_id: str) -> Optional[Path]:
    for cand in (cache_root / split / f"{video_id}.pt",
                 cache_root / f"{video_id}.pt",
                 *(cache_root / alt / f"{video_id}.pt" for alt in ("train", "val", "test"))):
        if cand.exists():
            return cand
    return None


# ── un-windowing ──────────────────────────────────────────────────────────────

def unwindow_video(c: Dict[str, Any]) -> Optional[Dict[str, np.ndarray]]:
    """Rebuild one continuous (T, M, K, 2) sequence from a cache's windows."""
    kps = c["keypoints"]                    # (S, M, F, K, 2)
    S, M, F, K, _ = kps.shape
    meta = c["metadata"]
    stride = max(1, c["ds_stride"])

    def m_of(si):
        return meta[si] if si < len(meta) and isinstance(meta[si], dict) else {}

    starts = []
    for si in range(S):
        st = m_of(si).get("start_frame")
        starts.append(int(st) // stride if st is not None else si * F)
    total_len = max(s + F for s in starts)

    canvas = np.full((total_len, M, K, 2), np.nan, dtype=np.float32)
    filled = np.zeros(total_len, dtype=bool)

    labels, lmask = c["labels"], c["label_mask"]
    n_cls = int(labels.shape[-1]) if labels is not None and labels.ndim >= 2 else 0
    annot = np.zeros((total_len, n_cls), dtype=np.float32) if n_cls else None
    lab_ok = np.zeros(total_len, dtype=bool)

    ref_order = None
    for si in range(S):
        order = m_of(si).get("mouse_order")
        if order:
            ref_order = list(order)
            break

    for si in range(S):
        st = starts[si]
        k_si = kps[si]                                       # (M, F, K, 2)
        order = m_of(si).get("mouse_order")
        if ref_order and order and list(order) != ref_order:
            perm = [list(order).index(a) for a in ref_order if a in order]
            if len(perm) == k_si.shape[0]:
                k_si = k_si[perm]
        w = np.transpose(k_si, (1, 0, 2, 3))                 # (F, M, K, 2)
        for f in range(F):
            t = st + f
            if t >= total_len or filled[t]:
                continue
            canvas[t] = w[f]
            filled[t] = True

        if annot is not None and si < labels.shape[0]:
            li = labels[si]
            mi = lmask[si] if lmask is not None and si < len(lmask) else None
            for off in range(li.shape[0]):
                t = st + off
                if t >= total_len or lab_ok[t]:
                    continue
                if mi is not None and not bool(np.all(mi[off])):
                    continue
                row = li[off]
                if np.any(row < 0):                          # -1 = unlabelled
                    continue
                annot[t] = row
                lab_ok[t] = True

    if not filled.any():
        return None
    idx = np.flatnonzero(filled)
    lo, hi = int(idx[0]), int(idx[-1]) + 1
    return {
        "kps": canvas[lo:hi],
        "annot": annot[lo:hi] if annot is not None else np.zeros((hi - lo, 0), np.float32),
        "filled": filled[lo:hi],
    }


def contiguous_runs(mask: np.ndarray):
    """(start, end) of each maximal run of True in *mask*."""
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return
    brk = np.flatnonzero(np.diff(idx) > 1)
    starts = np.concatenate(([idx[0]], idx[brk + 1]))
    ends = np.concatenate((idx[brk], [idx[-1]])) + 1
    for a, b in zip(starts, ends):
        yield int(a), int(b)


def normalise(kps: np.ndarray) -> np.ndarray:
    """Leave [0, 1] data untouched; otherwise divide isotropically by the max."""
    finite = np.isfinite(kps)
    if not finite.any():
        return kps
    hi = float(max(np.nanmax(kps[..., 0][finite[..., 0]]),
                   np.nanmax(kps[..., 1][finite[..., 1]])))
    return kps if hi <= 1.5 else kps / hi


# ── main ──────────────────────────────────────────────────────────────────────

def convert_split(cache_root: Path, split: str, ids: List[str], min_length: int) -> Dict:
    seqs: Dict[str, Dict] = {}
    n_missing = 0
    n_mice_seen: Counter = Counter()
    n_cls = 0
    label_names: Optional[List[str]] = None
    n_short = kept = 0

    for vid in ids:
        p = resolve_cache_path(cache_root, split, vid)
        if p is None:
            n_missing += 1
            continue
        c = read_cache(p)
        rec = unwindow_video(c)
        if rec is None:
            n_missing += 1
            continue
        kps = rec["kps"]
        T, M, K_local, _ = kps.shape
        if K_local != len(MABE_KP_NAMES):
            raise SystemExit(f"{vid}: cache has {K_local} keypoints, expected "
                             f"{len(MABE_KP_NAMES)}")
        kps = normalise(kps)
        kps_uni = np.zeros((T, M, K_MAX, 2), dtype=np.float32)
        kps_uni[:, :, :K_local, :] = kps                  # identity map onto the 12 slots
        kps_uni = np.nan_to_num(kps_uni, nan=0.0)

        annot = rec["annot"]
        if annot.shape[1]:
            n_cls = max(n_cls, annot.shape[1])
        ln = c["label_name"]
        if label_names is None and isinstance(ln, (list, tuple)) and ln and isinstance(ln[0], str):
            label_names = list(ln)
        n_mice_seen[M] += 1

        for s, e in contiguous_runs(rec["filled"]):
            n = e - s
            if n < min_length:
                n_short += 1
                continue
            seg_id = vid if (s == 0 and e == T) else f"{vid}__{s:06d}"
            seqs[seg_id] = {
                "keypoints": kps_uni[s:e].tolist(),
                "annotations": annot[s:e].tolist() if annot.shape[1] else [[0.0]] * n,
            }
            kept += n

    if not seqs:
        raise SystemExit(f"split '{split}': nothing converted ({n_missing} ids had no "
                         f"cache under {cache_root})")
    if n_missing:
        print(f"  [warn] {split}: {n_missing}/{len(ids)} videos have no cache under "
              f"{cache_root}; the output will not match the published corpus")
    if label_names is None or (n_cls and len(label_names) != n_cls):
        label_names = [f"class_{i}" for i in range(max(n_cls, 1))]
    n_mice = max(n_mice_seen)
    if n_mice > N_MAX:
        raise SystemExit(f"n_mice={n_mice} exceeds {N_MAX}")

    meta = {
        "vocab": {n: i for i, n in enumerate(label_names)},
        "bodypart_names": list(MABE_KP_NAMES),
        "mutually_exclusive": False,
        "n_mice": int(n_mice),
        "source": "mabe22-ethzoom-cache",
    }
    for s in seqs.values():
        s["metadata"] = meta
    print(f"  {split}: {len(ids) - n_missing}/{len(ids)} videos, {len(seqs)} sequences, "
          f"{kept:,} frames; dropped {n_short} runs shorter than {min_length}")
    return seqs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, required=True,
                    help="MABe22 window cache: holds {train,test}/<video_id>.pt "
                         "(or pretrain/{train,test}/)")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--out-prefix", default="mabe22_full")
    ap.add_argument("--split-file", type=Path, default=DEFAULT_SPLIT,
                    help="JSON with 'train' and 'test' video-id lists (default: %(default)s)")
    ap.add_argument("--min-length", type=int, default=64,
                    help="drop covered runs shorter than this many (subsampled) frames")
    args = ap.parse_args()

    root = args.raw_dir
    if not (root / "train").is_dir() and (root / "pretrain" / "train").is_dir():
        root = root / "pretrain"
    with open(args.split_file) as f:
        split_ids = json.load(f)
    split_ids = split_ids.get("splits", split_ids)

    for split in ("train", "test"):
        seqs = convert_split(root, split, list(split_ids[split]), args.min_length)
        p = args.out_dir / f"{args.out_prefix}_{split}.json"
        mb = dump_json(seqs, p)
        print(f"  wrote {p}  ({mb:.1f} MB)")


if __name__ == "__main__":
    main()
