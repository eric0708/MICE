#!/usr/bin/env python3
"""MABe22 mouse-triplet video release -> quality-filtered good-keypoint clips
(corpus `mabe22_goodkp_seg`) at native 30 fps.

Source
------
The MABe22 mouse-triplet video release on CaltechDATA (record rdsa8-rde65), two
files in one directory:

    mouse_submission_keypoints.npy  {"sequences": {seq_id: {"keypoints": (1800, 3, 12, 2)}}}
                                    official tracks, int pixels of a ~512 px frame,
                                    (0, 0) = keypoint missing
    mouse_submission_labels.npy     {"vocabulary", "label_array" (n_tasks, total_frames),
                                     "frame_number_map" {seq_id: (start, end)}}

Labels
------
Four behaviours plus a background class, as (T, 5) multi-hot floats:
    chases               = chases
    huddles              = huddles
    oral_contact         = oral_ear_contact OR oral_oral_contact
    oral_genital_contact = oral_genital_contact
    other                = none of the four
NaN task values count as 0.

Selection (defaults are the published settings)
-----------------------------------------------
1. Frame quality. For each mouse and frame: the number of present keypoints
   (not at (0, 0)), the nose-to-tail_base length divided by that mouse's median
   length over the recording, and the centroid displacement to the next frame.
   A mouse is good on a frame when it has >= --min-kp present keypoints, its body
   length ratio is within [--body-lo, --body-hi] (frames where nose or tail_base
   is missing are judged on the keypoint count alone), and it does not move
   more than --max-jump px to or from a neighbouring good frame. A mouse whose
   length is measurable on fewer than 30 frames is never good. A frame is good
   when all three mice are.
2. Good segments. Runs of good frames are joined across a gap of at most
   --max-gap bad frames when every mouse's centroid moves less than --max-jump
   px per frame between the last good frame before the gap and the first good
   frame after it; otherwise the recording is cut there. Segments shorter than
   --min-seg-len (64) are dropped.
3. Clips. Each segment is split evenly into ceil(length / --max-clip-len)
   consecutive pieces; pieces shorter than 64 frames, and (with
   --require-event 1) pieces holding none of the four behaviours, are dropped.
   Clips are real frames only: nothing is padded or repeated.
4. Balance. Each clip is assigned its rarest behaviour by corpus-wide frame
   frequency (`other` if it has none). Clips whose rarest behaviour is
   `huddles` are kept at the fraction --huddle-keep, best first by the share of
   frames that are good without bridging, then by keypoint presence. All other
   clips are kept. --min-clip-quality (default 0, off) drops clips whose
   unbridged-good share is lower.
5. Split by source recording: each recording is assigned the rarest label among
   its clips; within each such group the sorted recording ids are permuted with
   numpy.random.default_rng(--seed) (one generator, groups in label order) and
   round(--val-frac * n) go to test (at least 1 and at most n - 1 when n >= 2).

Keypoints inside a kept segment that are missing, or belong to a mouse that is
not good on that frame, are linearly interpolated from that mouse's good
present frames within the segment (never extrapolated; set to 0 outside the
covered span). Coordinates are divided by 512 (or by the largest coordinate in
the release, if larger) and rounded to --round-dp decimals.

Output
------
    <out-dir>/mabe22_goodkp_seg_train.json, <out-dir>/mabe22_goodkp_seg_test.json
Clip ids are `<seq_id>_fNNNN` (NNNN = first frame). Keypoints are (T, 3, 12, 2);
metadata carries vocab, bodypart_names, `behaviour_labels` /
`background_label` / `macro_exclude` (report macros over the four
behaviours), and the selection settings.

Usage
-----
    python data_prep/prep_mabe22_goodkp.py --raw-dir <dir with the two .npy> --out-dir <out>
    python data_prep/prep_mabe22_goodkp.py ... --plan-only     # statistics only
    python data_prep/prep_mabe22_goodkp.py ... --features-cache f.npz   # reuse stage 1
"""
from __future__ import annotations

import argparse
import os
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
NAMES = [n for n, _ in LABELS]
BODYPARTS = ["nose", "left_ear", "right_ear", "head_midpoint",
             "left_forepaw", "right_forepaw", "mouse_center",
             "left_hindpaw", "right_hindpaw", "tail_base",
             "mid_backend", "tail_end"]
NOSE, TAIL_BASE = 0, 9
SEQ_LEN = 64
OTHER = 4                    # index of `other` in the written vocab
KEYPOINT_FILE = "mouse_submission_keypoints.npy"
LABEL_FILE = "mouse_submission_labels.npy"


def load_npy(p):
    o = np.load(p, allow_pickle=True)
    if isinstance(o, np.ndarray) and o.dtype == object and o.shape == ():
        o = o.item()
    return o


def runs(mask):
    """contiguous True runs as (start, end_exclusive)"""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))


# ── stage 1: per-frame measurements ───────────────────────────────────────────

def measure(k):
    """k: (T, M, K, 2) pixels, (0,0) = missing. Returns
    n_present (T,M) uint8, body-length ratio to the mouse's median (T,M) float16
    (nan where nose or tail_base is missing), centroid step to the next frame
    (T,M) float16 (0 on the last frame), centroid (T,M,2) float32."""
    present = ~(k == 0).all(-1)
    n_present = present.sum(-1).astype(np.uint8)
    bl = np.linalg.norm(k[:, :, NOSE] - k[:, :, TAIL_BASE], axis=-1)
    have = present[:, :, NOSE] & present[:, :, TAIL_BASE]
    ratio = np.full(bl.shape, np.nan, np.float32)
    for m in range(k.shape[1]):
        if have[:, m].sum() >= 30:
            ratio[have[:, m], m] = bl[have[:, m], m] / np.median(bl[have[:, m], m])
    cnt = np.maximum(present.sum(-1, keepdims=True), 1)
    cen = (k * present[..., None]).sum(2) / cnt
    step = np.zeros(bl.shape, np.float32)
    step[:-1] = np.linalg.norm(np.diff(cen, axis=0), axis=-1)
    return n_present, ratio.astype(np.float16), step.astype(np.float16), cen.astype(np.float32)


def label_rows_fn(lb):
    voc = list(lb["vocabulary"]); la = lb["label_array"]; fnm = lb["frame_number_map"]

    def label_rows(sid):
        s, e = fnm[sid]
        return np.stack([np.logical_or.reduce(
            [np.nan_to_num(la[voc.index(t), s:e], nan=0.0) > 0 for t in srcs])
            for _, srcs in LABELS], 0)                          # (4, T)
    return label_rows


def compute_features(kpd, lb):
    label_rows = label_rows_fn(lb)
    ids = sorted(set(kpd) & set(lb["frame_number_map"]))
    print(f"[features] {len(ids)} recordings", flush=True)
    F = {"ids": np.array(ids)}
    mx = 0.0
    for i, sid in enumerate(ids):
        k = np.asarray(kpd[sid]["keypoints"], np.float32)
        R4 = label_rows(sid)
        T = min(k.shape[0], R4.shape[1])
        F[f"n_{sid}"], F[f"r_{sid}"], F[f"s_{sid}"], F[f"c_{sid}"] = measure(k[:T])
        F[f"y_{sid}"] = R4[:, :T]
        F[f"T_{sid}"] = np.array(T)
        mx = max(mx, float(k.max()))
        if i % 300 == 0:
            print(f"  {i}/{len(ids)}", flush=True)
    F["coord_max"] = np.array(mx)
    return F


def save_features(F, path: Path):
    out = {k: (np.packbits(v, axis=1) if k.startswith("y_") else v) for k, v in F.items()}
    np.savez_compressed(path, **out)


def load_features(path: Path):
    F = dict(np.load(path))
    for k in [k for k in F if k.startswith("y_")]:
        sid = k[2:]
        F[k] = np.unpackbits(F[k], axis=1)[:, :int(F[f"T_{sid}"])].astype(bool)
    return F


# ── stage 2: selection ────────────────────────────────────────────────────────

def mouse_ok(n_present, ratio, step, a):
    ok = n_present >= a.min_kp
    r = ratio.astype(np.float32)
    bad_body = np.isfinite(r) & ((r < a.body_lo) | (r > a.body_hi))
    ok &= ~bad_body
    never = ~np.isfinite(r).any(axis=0)
    ok[:, never] = False
    st = step.astype(np.float32)[:-1]
    tele = ok[1:] & ok[:-1] & (st > a.max_jump)
    ok[1:][tele] = False
    ok[:-1][tele] = False
    return ok


def good_segments(frame_ok, max_gap, min_len, cen=None, max_jump=None):
    """good runs, joining bad gaps <= max_gap when every mouse's centroid moves
    less than max_jump per frame between the last good frame before the gap and
    the first good frame after it"""
    merged = []
    for a_, b_ in runs(frame_ok):
        g0 = merged[-1][1] - 1 if merged else 0
        ok_gap = (cen is None or
                  (np.linalg.norm(cen[a_] - cen[g0], axis=-1) < max_jump * (a_ - g0)).all())
        if merged and a_ - merged[-1][1] <= max_gap and ok_gap:
            merged[-1][1] = b_
        else:
            merged.append([a_, b_])
    return [(int(a_), int(b_)) for a_, b_ in merged if b_ - a_ >= min_len]


def clips_in_segment(any_mask, seg, a):
    """split one good segment evenly into ceil(len / max_clip_len) consecutive
    pieces; keep pieces of >= SEQ_LEN frames (and, with require_event, holding
    at least one of the four behaviours)"""
    s0, s1 = seg
    L = s1 - s0
    if L < SEQ_LEN:
        return []
    n = int(np.ceil(L / a.max_clip_len)) if a.max_clip_len else 1
    edges = np.linspace(s0, s1, n + 1).astype(int)
    return [(int(p), int(q)) for p, q in zip(edges[:-1], edges[1:])
            if q - p >= SEQ_LEN and (not a.require_event or any_mask[p:q].any())]


def plan(a, F):
    ids = list(F["ids"])
    Y = {sid: F[f"y_{sid}"] for sid in ids}
    freq = np.sum([Y[s].sum(1) for s in ids], axis=0).astype(float)
    rare_order = np.argsort(freq)                       # rarest label first
    clips, segs_of = [], {}
    tot_frames = tot_good = 0
    for sid in ids:
        okm = mouse_ok(F[f"n_{sid}"], F[f"r_{sid}"], F[f"s_{sid}"], a)
        fok = okm.all(axis=1)
        tot_frames += len(fok); tot_good += int(fok.sum())
        segs = good_segments(fok, a.max_gap, a.min_seg_len, F[f"c_{sid}"], a.max_jump)
        segs_of[sid] = segs
        anyev = Y[sid].any(axis=0)
        for seg in segs:
            for x, b in clips_in_segment(anyev, seg, a):
                lab = Y[sid][:, x:b]
                has = lab.any(axis=1)
                rare = next((int(j) for j in rare_order if has[j]), OTHER)
                q = float(fok[x:b].mean())                  # not-bridged share
                pres = float(F[f"n_{sid}"][x:b].mean() / 12.0)
                clips.append(dict(sid=sid, x=x, b=b, rare=rare, q=q, pres=pres,
                                  cnt=lab.sum(1)))
    n0 = len(clips)
    clips = [c for c in clips if c["q"] >= a.min_clip_quality]
    hud = NAMES.index("huddles")
    hc = sorted([c for c in clips if c["rare"] == hud], key=lambda c: (-c["q"], -c["pres"]))
    keep_h = hc[:int(round(len(hc) * a.huddle_keep))]
    clips = [c for c in clips if c["rare"] != hud] + keep_h

    by_rec = {}
    for c in clips:
        by_rec.setdefault(c["sid"], []).append(c)
    fr = lambda j: freq[j] if j < 4 else np.inf  # noqa: E731
    rec_rare = {s: min((c["rare"] for c in cs), key=fr) for s, cs in by_rec.items()}
    rng = np.random.default_rng(a.seed)
    train_ids, val_ids = set(), set()
    for j in range(5):
        grp = sorted(s for s, r in rec_rare.items() if r == j)
        grp = list(rng.permutation(grp))
        nv = int(round(len(grp) * a.val_frac))
        if len(grp) >= 2:
            nv = min(max(nv, 1), len(grp) - 1)
        val_ids |= set(grp[:nv]); train_ids |= set(grp[nv:])
    sel = {"train": [c for c in clips if c["sid"] in train_ids],
           "test": [c for c in clips if c["sid"] in val_ids]}

    print(f"[plan] min_kp={a.min_kp} body=[{a.body_lo},{a.body_hi}] max_jump={a.max_jump} "
          f"max_gap={a.max_gap} min_seg={a.min_seg_len} max_clip={a.max_clip_len} "
          f"req_event={a.require_event} min_clip_q={a.min_clip_quality} huddle_keep={a.huddle_keep}")
    print(f"  good frames {100*tot_good/tot_frames:.1f}%   clips {n0} -> {len(clips)} after quality+balance")
    report(sel, Y)
    return sel, segs_of, Y


def report(sel, Y):
    print(f"  {'split':<6}{'recs':>6}{'clips':>7}{'frames':>10}{'len min/med/max':>18}  "
          + "  ".join(f"{n[:12]:>12}" for n in NAMES + ["other"]))
    for sp, cs in sel.items():
        if not cs:
            print(f"  {sp:<6} EMPTY"); continue
        L = np.array([c["b"] - c["x"] for c in cs])
        cnt = np.zeros(5, np.int64)
        for c in cs:
            lab = Y[c["sid"]][:, c["x"]:c["b"]]
            cnt[:4] += lab.sum(1); cnt[4] += int((~lab.any(0)).sum())
        f = int(L.sum())
        print(f"  {sp:<6}{len({c['sid'] for c in cs}):>6}{len(cs):>7}{f:>10,}"
              f"{f'{L.min()}/{int(np.median(L))}/{L.max()}':>18}  "
              + "  ".join(f"{100*v/f:11.2f}%" for v in cnt))
        assert L.min() >= SEQ_LEN, "a clip is shorter than seq_len"


# ── stage 3: write ────────────────────────────────────────────────────────────

def interp_inside(k, ok_m, segs):
    """interpolate untrusted points from trusted ones inside good segments only;
    never extrapolate"""
    k = k.copy()
    T, M, K, _ = k.shape
    use = (~(k == 0).all(-1)) & ok_m[:, :, None]
    filled = 0
    for a_, b_ in segs:
        t = np.arange(a_, b_)
        for m in range(M):
            for j in range(K):
                u = use[a_:b_, m, j]
                if u.all():
                    continue
                if u.sum() < 2:
                    k[a_:b_, m, j] = 0.0; continue
                tu = t[u]; inside = (t >= tu[0]) & (t <= tu[-1])
                need = ~u & inside
                for c in range(2):
                    k[t[need], m, j, c] = np.interp(t[need], tu, k[tu, m, j, c])
                k[t[~u & ~inside], m, j] = 0.0
                filled += int(need.sum())
    return k, filled


def write(a, kpd, F, sel, segs_of, Y):
    mx = float(F["coord_max"]); scale = 512.0 if mx <= 512.0 else mx
    meta = {"vocab": {n: i for i, n in enumerate(NAMES + ["other"])},
            "bodypart_names": BODYPARTS, "behaviour_labels": NAMES,
            "background_label": "other", "macro_exclude": ["other"],
            "mutually_exclusive": False, "n_mice": 3, "fps": 30, "coord_scale": scale,
            "source": "mabe22 VIDEO release (mouse_submission_*), official tracks, "
                      "quality-filtered good-keypoint segments (real frames only, no padding), native 30fps",
            "label_sources": {n: s for n, s in LABELS},
            "selection": {k: getattr(a, k) for k in
                          ("min_kp", "body_lo", "body_hi", "max_jump", "max_gap", "min_seg_len",
                           "max_clip_len", "require_event",
                           "min_clip_quality", "huddle_keep", "val_frac", "seed")},
            "split": "by source recording, stratified on rarest label"}
    fill = 0
    for split, cs in sel.items():
        out = {}
        for sid in sorted({c["sid"] for c in cs}):
            T = int(F[f"T_{sid}"])
            k = np.asarray(kpd[sid]["keypoints"], np.float32)[:T]
            okm = mouse_ok(F[f"n_{sid}"], F[f"r_{sid}"], F[f"s_{sid}"], a)
            k, f = interp_inside(k, okm, segs_of[sid]); fill += f
            k = k.astype(np.float64) / scale
            R = Y[sid].T.astype(np.float64)
            for c in sorted((c for c in cs if c["sid"] == sid), key=lambda c: c["x"]):
                x, b = c["x"], c["b"]
                seg = R[x:b]; oth = (seg.sum(1) == 0).astype(np.float64)[:, None]
                out[f"{sid}_f{x:04d}"] = {"keypoints": np.round(k[x:b], a.round_dp).tolist(),
                                          "annotations": np.concatenate([seg, oth], 1).tolist(),
                                          "metadata": meta}
        p = a.out_dir / f"{a.out_prefix}_{split}.json"
        mb = dump_json_chunked(out, p)
        print(f"[write] {p}  ({len(out)} clips, {mb:.0f} MB)", flush=True)
        del out
    print(f"[write] interpolated points inside good segments: {fill:,}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, required=True,
                    help=f"directory holding {KEYPOINT_FILE} and {LABEL_FILE}")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--out-prefix", default="mabe22_goodkp_seg")
    ap.add_argument("--features-cache", type=Path, default=None,
                    help="save the stage-1 measurements here, or reuse them if the file exists")
    ap.add_argument("--plan-only", action="store_true", help="report the selection, write nothing")
    ap.add_argument("--min-kp", type=int, default=12)
    ap.add_argument("--body-lo", type=float, default=0.5)
    ap.add_argument("--body-hi", type=float, default=1.8)
    ap.add_argument("--max-jump", type=float, default=25.0)
    ap.add_argument("--max-gap", type=int, default=8)
    ap.add_argument("--min-seg-len", type=int, default=SEQ_LEN,
                    help="good segments shorter than this are dropped (>= 64)")
    ap.add_argument("--max-clip-len", type=int, default=160,
                    help="split longer segments evenly; 0 = keep whole segments")
    ap.add_argument("--require-event", type=int, default=1,
                    help="1 = drop pieces that hold none of the four behaviours")
    ap.add_argument("--min-clip-quality", type=float, default=0.0,
                    help="min share of a clip's frames that are good without bridging")
    ap.add_argument("--huddle-keep", type=float, default=0.19,
                    help="fraction of huddle-only clips kept, best quality first")
    ap.add_argument("--val-frac", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--round-dp", type=int, default=5)
    a = ap.parse_args()
    assert a.min_seg_len >= SEQ_LEN and (a.max_clip_len == 0 or a.max_clip_len >= 2 * SEQ_LEN)

    t0 = time.time()
    kpd = None
    if a.features_cache is not None and a.features_cache.is_file():
        print(f"[features] reusing {a.features_cache}")
        F = load_features(a.features_cache)
    else:
        lb = load_npy(a.raw_dir / LABEL_FILE)
        kpd = load_npy(a.raw_dir / KEYPOINT_FILE)["sequences"]
        F = compute_features(kpd, lb)
        del lb
        if a.features_cache is not None:
            a.features_cache.parent.mkdir(parents=True, exist_ok=True)
            save_features(F, a.features_cache)
            print(f"[features] saved {a.features_cache} "
                  f"({os.path.getsize(a.features_cache)/1e6:.0f} MB)")
    sel, segs_of, Y = plan(a, F)
    if a.plan_only:
        return
    if kpd is None:
        kpd = load_npy(a.raw_dir / KEYPOINT_FILE)["sequences"]
    write(a, kpd, F, sel, segs_of, Y)
    print(f"[done] {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
