#!/usr/bin/env python3
"""Write a corpus into the JSON format MICE pretraining reads.

Use it three ways:

1. AS A LIBRARY -- convert from your tracker's own format in Python:

       from tools.make_mice_json import write_mice_json
       write_mice_json(
           "data/mine_train.json",
           sequences={"session_01": (kps, labels)},   # (T,M,K,2) float, (T,) int
           keypoint_names=["nose", "left_ear", "right_ear", "tail_base"],
           vocab={"other": 0, "sniff": 1, "mount": 2},
           n_mice=2,
       )

2. FROM .npz FILES -- one archive per recording, holding `keypoints` (T,M,K,2)
   and `annotations` (T,) or (T,L):

       python tools/make_mice_json.py from-npz \
           --in-dir raw/train --out data/mine_train.json \
           --keypoint-names nose left_ear right_ear tail_base \
           --vocab other sniff mount

3. AS A DEMO -- synthesise a small well-formed corpus so the whole pipeline can
   be smoke-tested before any real data exists:

       python tools/make_mice_json.py demo --out-dir data/demo

Coordinates should already be normalised to [0, 1]. Pass --image-size W H to
divide by a frame size here; otherwise the loader rescales by the observed
maximum, which makes the scale depend on your largest outlier. See
`docs/DATA_FORMAT.md`, and run `tools/validate_mice_json.py` on the result.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

ArrayPair = Tuple[np.ndarray, np.ndarray]


def write_mice_json(
    out_path: Union[str, Path],
    sequences: Mapping[str, ArrayPair],
    keypoint_names: Sequence[str],
    vocab: Mapping[str, int],
    n_mice: int,
    mutually_exclusive: bool = True,
    annotator_key: str = "annotator-id_0",
    image_size: Optional[Tuple[float, float]] = None,
    indent: Optional[int] = None,
) -> Path:
    """Serialise sequences to the CalMS21-style JSON the loader expects.

    sequences       {seq_id: (keypoints (T, n_mice, n_kp, 2), annotations (T,)
                    or (T, n_labels))}
    keypoint_names  local names, in array order. They are matched against the
                    universal 12-slot vocabulary by name, so spelling decides
                    which anatomical slot a keypoint lands in -- an unmatched
                    name is DROPPED. Check the mapping the validator prints.
    vocab           {label_name: index}, indices contiguous from 0.
    n_mice          animals per frame; must be <= N_MAX (4).
    image_size      (W, H) to divide coordinates by, if they are still pixels.

    Validation here is deliberately strict: every condition checked is one the
    loader would otherwise accept and then misread.
    """
    out_path = Path(out_path)
    if not sequences:
        raise ValueError("no sequences given")

    vals = sorted(vocab.values())
    if vals != list(range(len(vals))):
        raise ValueError(f"vocab indices must be contiguous 0..{len(vals)-1}; "
                         f"got {vals}")
    if n_mice < 1 or n_mice > 4:
        raise ValueError(f"n_mice must be in 1..4 (N_MAX); got {n_mice}")

    payload: Dict[str, dict] = {}
    metadata = {
        "vocab": dict(vocab),
        "n_mice": int(n_mice),
        "keypoint_names": list(keypoint_names),
        "mutually_exclusive": bool(mutually_exclusive),
    }

    for sid, (kps, ann) in sequences.items():
        kps = np.asarray(kps, dtype=np.float32)
        ann = np.asarray(ann)

        if kps.ndim != 4:
            raise ValueError(f"{sid}: keypoints must be (T, n_mice, n_kp, 2); "
                             f"got {kps.shape}")
        T, M, K, C = kps.shape
        if C != 2:
            raise ValueError(f"{sid}: last axis must be 2 (x, y); got {C}")
        if M != n_mice:
            raise ValueError(f"{sid}: axis 1 is {M} but n_mice={n_mice}")
        if K != len(keypoint_names):
            raise ValueError(f"{sid}: {K} keypoints but "
                             f"{len(keypoint_names)} keypoint_names")
        if ann.shape[0] != T:
            raise ValueError(f"{sid}: {T} frames of keypoints but "
                             f"{ann.shape[0]} of annotations")
        if not np.isfinite(kps).all():
            raise ValueError(f"{sid}: non-finite coordinates. Interpolate or "
                             f"zero-fill them -- NaN propagates into the loss "
                             f"and the run becomes nan.")

        if image_size is not None:
            w, h = image_size
            kps = kps.copy()
            kps[..., 0] /= float(w)
            kps[..., 1] /= float(h)

        # With K == 2, (T,M,K,2) and (T,M,2,K) are indistinguishable; the
        # loader assumes (T,M,K,2), which is the layout written here.
        if K == 2:
            print(f"  note: {sid} has n_kp == 2; the loader cannot tell "
                  f"(T,M,K,2) from (T,M,2,K) and assumes the former, which is "
                  f"what is written here.")

        payload[sid] = {
            "keypoints": kps.tolist(),
            "annotations": ann.astype(int).tolist() if ann.ndim == 1
                           else ann.astype(int).tolist(),
            "metadata": metadata,
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({annotator_key: payload}, f, indent=indent)

    n_fr = sum(np.asarray(k).shape[0] for k, _ in sequences.values())
    mb = out_path.stat().st_size / 1e6
    print(f"wrote {out_path}  ({len(payload)} sequences, {n_fr} frames, "
          f"{mb:.1f} MB)")
    return out_path


# ── npz front-end ─────────────────────────────────────────────────────────────

def cmd_from_npz(a: argparse.Namespace) -> int:
    files = sorted(Path(a.in_dir).glob("*.npz"))
    if not files:
        print(f"no .npz under {a.in_dir}")
        return 1
    seqs: Dict[str, ArrayPair] = {}
    for f in files:
        with np.load(f) as z:
            for key in ("keypoints", "annotations"):
                if key not in z:
                    raise SystemExit(f"{f.name}: missing '{key}' "
                                     f"(has {list(z.keys())})")
            seqs[f.stem] = (z["keypoints"], z["annotations"])
    write_mice_json(
        a.out, seqs,
        keypoint_names=a.keypoint_names,
        vocab={n: i for i, n in enumerate(a.vocab)},
        n_mice=a.n_mice or int(np.asarray(next(iter(seqs.values()))[0]).shape[1]),
        mutually_exclusive=not a.multi_label,
        image_size=tuple(a.image_size) if a.image_size else None,
    )
    return 0


# ── demo corpus ───────────────────────────────────────────────────────────────

_DEMO_KP = ["nose", "left_ear", "right_ear", "neck",
            "mouse_center", "left_hindpaw", "right_hindpaw", "tail_base"]
_DEMO_VOCAB = {"other": 0, "approach": 1, "contact": 2}


def _demo_sequence(rng: np.random.Generator, T: int, n_mice: int, n_kp: int):
    """Two animals on smooth random walks, with a body-shaped keypoint offset.

    Not biologically meaningful -- it exists so the loader, the universal
    scatter, both training stages and the probe can be exercised end to end on
    data of the right shape and range.
    """
    # smooth centroid trajectories, kept inside [0.15, 0.85]
    steps = rng.normal(0, 0.004, size=(T, n_mice, 2))
    ctr = np.cumsum(steps, axis=0) + rng.uniform(0.3, 0.7, size=(1, n_mice, 2))
    ctr = 0.15 + 0.7 * (np.tanh(4 * (ctr - 0.5)) + 1) / 2

    # a fixed body layout, rotated by per-frame heading
    base = rng.normal(0, 0.03, size=(n_kp, 2))
    head = np.cumsum(rng.normal(0, 0.08, size=(T, n_mice)), axis=0)
    c, s = np.cos(head), np.sin(head)
    rot = np.stack([np.stack([c, -s], -1), np.stack([s, c], -1)], -2)  # T,M,2,2
    kps = ctr[:, :, None, :] + np.einsum("tmij,kj->tmki", rot, base)
    kps = np.clip(kps, 0.0, 1.0).astype(np.float32)

    # label from inter-animal distance, so it is genuinely predictable from
    # the keypoints -- a probe on this corpus should beat chance.
    d = np.linalg.norm(ctr[:, 0] - ctr[:, 1], axis=-1)
    ann = np.where(d < 0.12, 2, np.where(d < 0.25, 1, 0)).astype(int)
    return kps, ann


def cmd_demo(a: argparse.Namespace) -> int:
    rng = np.random.default_rng(a.seed)
    out = Path(a.out_dir)
    for split, n_seq in (("train", a.n_train), ("test", a.n_test)):
        seqs = {f"demo_{split}_{i:03d}":
                _demo_sequence(rng, a.seq_frames, 2, len(_DEMO_KP))
                for i in range(n_seq)}
        write_mice_json(out / f"demo_{split}.json", seqs,
                        keypoint_names=_DEMO_KP, vocab=_DEMO_VOCAB, n_mice=2)
    print(f"""
Demo corpus written to {out}/.

  1. check it:
       python tools/validate_mice_json.py --json {out}/demo_train.json \\
           --dataset-name demo --seq-len 64

  2. register it for the in-training probe, in utils/periodic_probe.py or at
     the top of your own launcher:
       from utils.periodic_probe import register_corpus
       register_corpus("demo", "{out}/demo_train.json", "{out}/demo_test.json")

  3. train on it (a few minutes on one GPU; see examples/smoke_test.sh):
       python train_mice.py --dataset multi \\
         --multi-dataset-names demo \\
         --multi-dataset-train-jsons {out}/demo_train.json \\
         --multi-dataset-test-jsons  {out}/demo_test.json \\
         --epochs-individual 5 --epochs-social 5 --skip-downstream \\
         --out-dir runs/demo

Labels are a function of inter-animal distance, so a probe should beat chance.
The motion is synthetic: use it to verify plumbing, never to draw conclusions.
""")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    z = sub.add_parser("from-npz", help="convert a directory of .npz recordings")
    z.add_argument("--in-dir", required=True)
    z.add_argument("--out", required=True)
    z.add_argument("--keypoint-names", nargs="+", required=True)
    z.add_argument("--vocab", nargs="+", required=True,
                   help="label names in index order (first = class 0)")
    z.add_argument("--n-mice", type=int, default=None)
    z.add_argument("--image-size", nargs=2, type=float, default=None,
                   metavar=("W", "H"))
    z.add_argument("--multi-label", action="store_true",
                   help="annotations are (T, n_labels) multi-hot, not (T,) indices")
    z.set_defaults(fn=cmd_from_npz)

    d = sub.add_parser("demo", help="synthesise a small valid corpus")
    d.add_argument("--out-dir", default="data/demo")
    d.add_argument("--n-train", type=int, default=12)
    d.add_argument("--n-test", type=int, default=4)
    d.add_argument("--seq-frames", type=int, default=600)
    d.add_argument("--seed", type=int, default=0)
    d.set_defaults(fn=cmd_demo)

    a = p.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
