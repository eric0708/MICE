#!/usr/bin/env python3
"""Which kinematic quantities are linearly decodable from individual vs social embeddings.

Reproduces the relational-geometry table (Table 15, Appendix J.3). For every
frame, six quantities are computed from the keypoints of the focal animal
(slot 0) and its partner (slot 1):

  centroid_dist    distance between the two animals' centroids
  body_alignment   |cos| of the angle between the two principal body axes
  approach_rate    frame-to-frame change of centroid_dist
  speed_partner    partner centroid speed
  speed_focal      focal centroid speed
  focal_spread     RMS distance of the focal animal's keypoints from its centroid

Centroids, body axes and spreads use only the keypoints that are present
(non-zero) in that frame, so the quantities are defined for any skeleton in
the universal keypoint space. A ridge regression (alpha=1, standardised
inputs) is fitted on the training frames and scored by R^2 on the test frames,
once from `ind_cat` and once from `soc_cat` (per-frame embeddings concatenated
over animals). Frames where either animal is absent are excluded. Corpora with
a single animal are skipped.

Example:
  python experiments/social_geometry_probe.py \
      --ind-ckpt runs/mice/individual_encoder_epoch500.pt \
      --soc-ckpt runs/mice/social_encoder_epoch500.pt \
      --corpus calms21 data/calms21_train.json data/calms21_test.json \
      --out results/social_geometry.json
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

TARGETS = ("centroid_dist", "body_alignment", "approach_rate",
           "speed_partner", "speed_focal", "focal_spread")


def _masked_stats(P: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """P (..., K, 2) -> centroid (..., 2), principal axis (..., 2), spread (...), valid (...)."""
    v = np.abs(P).sum(-1) > 0                                   # (..., K)
    n = v.sum(-1)
    w = v[..., None].astype(np.float64)
    c = (P * w).sum(-2) / np.maximum(n, 1)[..., None]
    Q = (P - c[..., None, :]) * w
    cov = np.einsum("...ki,...kj->...ij", Q, Q)
    _, vec = np.linalg.eigh(cov + 1e-12 * np.eye(2))
    axis = vec[..., -1]
    spread = np.sqrt((Q ** 2).sum(-1).sum(-1) / np.maximum(n, 1))
    return c, axis, spread, n >= 2


def chunk_targets(chunks: np.ndarray) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """chunks (C, T, A, K, 2) -> ({target: (C, T)}, valid (C, T)); token t <-> frame t."""
    c0, ax0, sp0, v0 = _masked_stats(chunks[:, :, 0])
    c1, ax1, _, v1 = _masked_stats(chunks[:, :, 1])
    prev = lambda x: np.concatenate([x[:, :1], x[:, :-1]], 1)   # frame t-1 (t=0 repeats)
    d = np.linalg.norm(c0 - c1, axis=-1)
    valid = v0 & v1 & prev(v0) & prev(v1)
    tg = {"centroid_dist": d,
          "body_alignment": np.abs((ax0 * ax1).sum(-1)),
          "approach_rate": d - prev(d),
          "speed_partner": np.linalg.norm(c1 - prev(c1), axis=-1),
          "speed_focal": np.linalg.norm(c0 - prev(c0), axis=-1),
          "focal_spread": sp0}
    valid[:, 0] = False
    return tg, valid


def ridge_r2(Xtr, ytr, Xte, yte, alpha: float = 1.0) -> float:
    from sklearn.linear_model import Ridge
    from sklearn.metrics import r2_score
    mu, sd = Xtr.mean(0), np.maximum(Xtr.std(0), 1e-3)
    rg = Ridge(alpha=alpha).fit((Xtr - mu) / sd, ytr)
    return float(r2_score(yte, rg.predict((Xte - mu) / sd)))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_model_args(p)
    C.add_data_args(p)
    p.add_argument("--max-train-frames", type=int, default=200000,
                   help="random subsample of training frames for the ridge fit")
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--out", type=Path, required=True)
    p.set_defaults(n_train=5000)
    a = p.parse_args()
    device = C.get_device(a.device)
    if a.soc_ckpt is None:
        raise SystemExit("--soc-ckpt is required")

    ind, smodel, cfg = C.load_mice(a.ind_ckpt, a.soc_ckpt, device, a.seq_len)
    corpora = C.load_corpora(a, cfg["seq_len"])
    res = {"model": cfg, "alpha": a.alpha, "corpora": {}}
    rng = np.random.default_rng(0)
    for name, c in corpora.items():
        if c.n_mice < 2:
            print(f"[{name}] single animal; skipped", flush=True)
            continue
        Etr = C.encode(ind, smodel, c.train_chunks, device, a.extract_bs)
        Ete = C.encode(ind, smodel, c.val_chunks, device, a.extract_bs)
        feats = {r: (C.train_tokens(C.readout(Etr, f"{r}_cat")),
                     C.val_tokens(C.readout(Ete, f"{r}_cat"), c.val_tok)) for r in ("ind", "soc")}
        del Etr, Ete
        ttr, vtr = chunk_targets(c.train_chunks)
        tte, vte = chunk_targets(c.val_chunks)
        vtr = vtr.reshape(-1)
        vte = np.concatenate([vte[i, t] for i, t in enumerate(c.val_tok)])
        itr = np.flatnonzero(vtr)
        if len(itr) > a.max_train_frames:
            itr = np.sort(rng.choice(itr, a.max_train_frames, replace=False))
        ite = np.flatnonzero(vte)
        ent = {"n_train_frames": int(len(itr)), "n_test_frames": int(len(ite))}
        print(f"\n[{name}] ridge on {len(itr)} train / {len(ite)} test frames", flush=True)
        print(f"  {'target':<16}{'ind R2':>9}{'soc R2':>9}{'soc-ind':>9}")
        for t in TARGETS:
            ytr = ttr[t].reshape(-1)[itr]
            yte = np.concatenate([tte[t][i, k] for i, k in enumerate(c.val_tok)])[ite]
            row = {r: ridge_r2(feats[r][0][itr], ytr, feats[r][1][ite], yte, a.alpha)
                   for r in ("ind", "soc")}
            row["soc_minus_ind"] = row["soc"] - row["ind"]
            ent[t] = row
            print(f"  {t:<16}{row['ind']:9.3f}{row['soc']:9.3f}{row['soc_minus_ind']:+9.3f}",
                  flush=True)
        res["corpora"][name] = ent
        C.save_json(res, a.out)
    C.save_json(res, a.out)


if __name__ == "__main__":
    main()
