#!/usr/bin/env python3
"""Validate a corpus JSON against what `dataset/multi_dataset_loader.py` expects.

Run this before launching a pretraining job. Most of the conditions checked
are accepted by the loader without an error but change what it reads. In
particular:

  * metadata is read from the FIRST sequence only, so a corpus whose later
    sequences disagree is loaded under the first one's layout;
  * coordinates are auto-rescaled when they exceed 1.5, and without a
    registered frame size the divide is isotropic by the observed max, so the
    scale depends on the largest outlier;
  * (0, 0) is the "absent keypoint" sentinel, so real positions at the origin
    are treated as missing;
  * sequences shorter than --seq-len are skipped.

Exit status is 1 if any ERROR is found, 0 otherwise (warnings do not fail).

    python tools/validate_mice_json.py --json data/mine_train.json \
        --dataset-name mycorpus --seq-len 64
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dataset.multi_dataset_loader import (  # noqa: E402
    K_MAX, N_MAX, UNIVERSAL_KP_NAMES, build_kp_mapping, load_calms21_json_spec,
)

ERRORS: list[str] = []
WARNS: list[str] = []


def err(m: str) -> None:
    ERRORS.append(m)
    print(f"  ERROR  {m}")


def warn(m: str) -> None:
    WARNS.append(m)
    print(f"  WARN   {m}")


def ok(m: str) -> None:
    print(f"  ok     {m}")


def _as_kps(raw: np.ndarray) -> tuple[np.ndarray, str]:
    """Return (T, M, K, 2) plus the layout actually detected.

    Mirrors the loader's own axis sniffing: axis 2 == 2 and axis 3 != 2 means
    (T, M, 2, K) and gets transposed; anything else is taken as (T, M, K, 2).
    """
    if raw.ndim != 4:
        return raw, f"BAD ndim={raw.ndim}"
    if raw.shape[2] == 2 and raw.shape[3] != 2:
        return raw.transpose(0, 1, 3, 2), "(T,M,2,K) -> transposed"
    return raw, "(T,M,K,2)"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--json", required=True, type=Path)
    p.add_argument("--dataset-name", required=True,
                   help="the name passed to --multi-dataset-names; it selects "
                        "the keypoint-name fallback and frame-size table")
    p.add_argument("--seq-len", type=int, default=64,
                   help="pretraining chunk length; sequences shorter than this "
                        "are unusable")
    p.add_argument("--zero-report-frac", type=float, default=0.02,
                   help="fraction of (0,0) keypoints above which to warn")
    a = p.parse_args()

    if not a.json.is_file():
        print(f"ERROR: no such file: {a.json}")
        return 1

    print(f"\n=== {a.json}  (as dataset '{a.dataset_name}') ===\n")
    with open(a.json) as f:
        raw = json.load(f)

    # ---- 1. top-level shape -------------------------------------------------
    print("[1] top-level structure")
    if not isinstance(raw, dict) or not raw:
        err("top level must be a non-empty object: "
            '{"annotator-id_0": {"<seq_id>": {...}}}')
        return 1
    keys = list(raw)
    if len(keys) > 1:
        warn(f"{len(keys)} top-level keys {keys}; the loader reads ONLY the "
             f"first ({keys[0]!r}) and silently ignores the rest")
    seqs = raw[keys[0]]
    if not isinstance(seqs, dict) or not seqs:
        err(f"raw[{keys[0]!r}] must be a non-empty object of sequences")
        return 1
    ok(f"annotator key {keys[0]!r}, {len(seqs)} sequence(s)")

    # ---- 2. metadata, which is read from the FIRST sequence only ------------
    print("\n[2] metadata (loader reads the FIRST sequence's copy for all)")
    first_id = next(iter(seqs))
    meta = seqs[first_id].get("metadata", {}) or {}
    if not meta:
        warn(f"{first_id!r} has no 'metadata'; keypoint names and the label "
             f"vocabulary will fall back to built-in defaults for "
             f"'{a.dataset_name}' or to kp_0..kp_N and no label names")

    kp_names = meta.get("keypoint_names", meta.get("bodypart_names", []))
    vocab = meta.get("vocab", {}) or {}
    declared_mice = meta.get("n_mice")
    ok(f"keypoint_names: {len(kp_names)} -> {kp_names if kp_names else '(absent)'}")
    ok(f"vocab: {vocab if vocab else '(absent)'}")
    ok(f"n_mice: {declared_mice if declared_mice is not None else '(absent -> inferred)'}")
    ok(f"mutually_exclusive: {meta.get('mutually_exclusive', True)} "
       f"(True = single-label argmax; False = multi-label)")

    divergent = [sid for sid, s in seqs.items()
                 if (s.get("metadata", {}) or {}) and
                 (s.get("metadata", {}) or {}) != meta]
    if divergent:
        err(f"{len(divergent)} sequence(s) carry metadata that differs from "
            f"{first_id!r}, e.g. {divergent[:3]}. The loader applies the FIRST "
            f"sequence's metadata to every sequence, so these will be "
            f"misinterpreted. Split them into separate corpora.")
    else:
        ok("all sequences agree on metadata (or omit it)")

    # ---- 3. label vocabulary ------------------------------------------------
    print("\n[3] label vocabulary")
    if vocab:
        vals = sorted(vocab.values())
        if vals != list(range(len(vals))):
            err(f"vocab values must be contiguous 0..{len(vals)-1}; got {vals}. "
                f"label_names is built by sorting on these, so a gap shifts "
                f"every class index.")
        else:
            ok(f"{len(vocab)} contiguous classes: "
               f"{[k for k, _ in sorted(vocab.items(), key=lambda x: x[1])]}")
    else:
        warn("no vocab; label_names will be empty and class count is inferred "
             "from the maximum observed label index")

    # ---- 4. keypoints -> universal space ------------------------------------
    print(f"\n[4] keypoint mapping into the universal {K_MAX}-slot space")
    kps0, layout = _as_kps(np.asarray(seqs[first_id]["keypoints"], dtype=np.float32))
    if layout.startswith("BAD"):
        err(f"keypoints must be 4-D (T, n_mice, n_kp, 2); {layout}")
        return 1
    T0, M0, K0, _ = kps0.shape
    ok(f"detected layout {layout}: T={T0} n_mice={M0} n_kp={K0}")
    if K0 == 2:
        warn("n_kp == 2 makes (T,M,2,K) and (T,M,K,2) indistinguishable; the "
             "loader will read it as (T,M,K,2). Verify that is what you meant.")

    names = list(kp_names) if kp_names else [f"kp_{i}" for i in range(K0)]
    if not kp_names:
        # No names in the file: use the names the loader falls back to for
        # this --dataset-name, so the check reflects what training will see.
        _, _spec = load_calms21_json_spec(Path(a.json), a.dataset_name)
        if any(not n.startswith("kp_") for n in _spec.kp_names):
            names = list(_spec.kp_names)[:K0]
            ok(f"keypoint_names absent; using the loader's built-in names for "
               f"'{a.dataset_name}'")
    if kp_names and len(kp_names) != K0:
        err(f"metadata declares {len(kp_names)} keypoint_names but the array "
            f"has {K0} keypoints")
        names = names[:K0] + [f"kp_{i}" for i in range(len(names), K0)]

    mapping = build_kp_mapping(names, dataset_name=a.dataset_name)
    matched = [(n, u) for n, u in zip(names, mapping) if u >= 0]
    dropped = [n for n, u in zip(names, mapping) if u < 0]
    ok(f"{len(matched)}/{K0} keypoints map into the universal space")
    for n, u in matched:
        print(f"           {n:<22} -> slot {u:<2} ({UNIVERSAL_KP_NAMES[u]})")
    if dropped:
        warn(f"{len(dropped)} keypoint(s) DROPPED (no universal match): "
             f"{dropped}. Add a synonym to KP_SYNONYMS in "
             f"dataset/multi_dataset_loader.py to keep them.")
    if not matched:
        err("no keypoint maps into the universal space; this corpus would "
            "train on all-zero input")
    collide = [u for u, c in Counter(u for _, u in matched).items() if c > 1]
    if collide:
        winners = {u: [n for n, v in matched if v == u][-1] for u in collide}
        warn(f"universal slot(s) {collide} are claimed by more than one local "
             f"keypoint; the last name in keypoint_names fills the slot "
             f"({winners}). {len({u for _, u in matched})} distinct slots are filled.")

    if declared_mice is None and M0 != a_static(a.dataset_name, M0):
        warn(f"no n_mice in metadata; it will be inferred as {M0} from the "
             f"array shape")
    if M0 > N_MAX:
        err(f"n_mice={M0} exceeds N_MAX={N_MAX}; animals beyond slot "
            f"{N_MAX-1} are clamped away")

    # ---- 5. per-sequence sweep ---------------------------------------------
    print(f"\n[5] per-sequence sweep ({len(seqs)} sequences)")
    tot_kp = tot_zero = tot_nonfinite = 0
    hi = 0.0
    too_short, bad_annot, shapes = [], [], Counter()
    label_max = -1
    for sid, s in seqs.items():
        if "keypoints" not in s or "annotations" not in s:
            err(f"{sid!r} is missing 'keypoints' and/or 'annotations'")
            continue
        k, lay = _as_kps(np.asarray(s["keypoints"], dtype=np.float32))
        if lay.startswith("BAD"):
            err(f"{sid!r}: keypoints {lay}")
            continue
        T, M, K, _ = k.shape
        shapes[(M, K)] += 1
        if T < a.seq_len:
            too_short.append((sid, T))

        an = np.asarray(s["annotations"])
        if an.ndim == 1:
            an = an[:, None]
        if an.shape[0] != T:
            bad_annot.append((sid, T, an.shape[0]))
        if an.size:
            label_max = max(label_max, int(np.nanmax(an)))

        fin = np.isfinite(k)
        tot_nonfinite += int((~fin).sum())
        if fin.any():
            hi = max(hi, float(np.abs(k[fin]).max()))
        tot_kp += T * M * K
        tot_zero += int((np.abs(k).sum(-1) == 0).sum())

    if len(shapes) > 1:
        err(f"sequences disagree on (n_mice, n_kp): {dict(shapes)}. The loader "
            f"takes both from the FIRST sequence, so the others are "
            f"misread. Split them into separate corpora.")
    else:
        ok(f"all sequences share (n_mice, n_kp) = {next(iter(shapes))}")

    if bad_annot:
        err(f"{len(bad_annot)} sequence(s) have annotations whose length != T, "
            f"e.g. {bad_annot[:3]} as (seq, T, n_annot)")
    else:
        ok("every annotations array is one row per frame")

    if too_short:
        frac = len(too_short) / max(1, len(seqs))
        msg = (f"{len(too_short)}/{len(seqs)} ({frac:.0%}) sequence(s) are "
               f"shorter than --seq-len {a.seq_len} and will be SILENTLY "
               f"DROPPED, e.g. {too_short[:3]} as (seq, T)")
        (err if frac > 0.25 else warn)(msg)
    else:
        ok(f"every sequence reaches seq_len {a.seq_len}")

    if vocab and label_max >= len(vocab):
        err(f"largest label index {label_max} but vocab has only "
            f"{len(vocab)} classes")

    # ---- 6. coordinate scale and the (0,0) sentinel ------------------------
    print("\n[6] coordinate scale and missing-data encoding")
    if tot_nonfinite:
        err(f"{tot_nonfinite} non-finite coordinate value(s) (NaN/inf). "
            f"Interpolate or zero-fill them before training; NaN propagates "
            f"into the loss and the whole run becomes nan.")
    else:
        ok("all coordinates finite")

    if hi <= 1.5:
        ok(f"coordinates already in [0,1] (max |v| = {hi:.4f}); no rescale")
    else:
        from dataset.multi_dataset_loader import _DATASET_IMG_SIZE
        if a.dataset_name in _DATASET_IMG_SIZE:
            w, h = _DATASET_IMG_SIZE[a.dataset_name]
            ok(f"max |v| = {hi:.1f}; a frame size {w:g}x{h:g} is registered "
               f"for '{a.dataset_name}', so x/{w:g} and y/{h:g} is applied")
        else:
            warn(f"max |v| = {hi:.1f} and no frame size is registered for "
                 f"'{a.dataset_name}'. The loader divides isotropically by the "
                 f"observed max, which ties the scale to the largest outlier. "
                 f"Either pre-normalise to [0,1] yourself, or add "
                 f"'{a.dataset_name}': (W, H) to _DATASET_IMG_SIZE.")

    zfrac = tot_zero / max(1, tot_kp)
    print(f"           {tot_zero}/{tot_kp} keypoints sit exactly at (0,0) "
          f"= {zfrac:.2%}")
    if zfrac > a.zero_report_frac:
        warn(f"(0,0) is the ABSENT-KEYPOINT sentinel. {zfrac:.2%} of this "
             f"corpus is at the origin, so that share is read as 'not "
             f"tracked'. If your tracker writes (0,0) for dropped detections "
             f"this is correct; if the arena origin is a real position, those "
             f"frames become bogus reconstruction targets. Shift the "
             f"coordinate frame so no real keypoint lands on the origin.")
    else:
        ok("(0,0) occupancy is low enough to be genuine missing data")

    # ---- verdict ------------------------------------------------------------
    print(f"\n=== {len(ERRORS)} error(s), {len(WARNS)} warning(s) ===")
    if ERRORS:
        print("NOT SAFE to pretrain on. Fix the errors above.")
    elif WARNS:
        print("Usable, but read the warnings -- each marks a silent-failure mode.")
    else:
        print("Clean.")
    return 1 if ERRORS else 0


def a_static(name: str, fallback: int) -> int:
    from dataset.multi_dataset_loader import _STATIC_N_MICE
    return _STATIC_N_MICE.get(name) or fallback


if __name__ == "__main__":
    raise SystemExit(main())
