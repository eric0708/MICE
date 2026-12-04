#!/usr/bin/env python3
"""Unsupervised behavioural segmentation from frozen MICE embeddings.

Reproduces the segmentation tables (Table 2 and the per-dataset breakdown,
Table 8). For every test recording:

  1. Display windows of `--window-size` frames at stride `--window-stride`
     (default 20 / 4) are laid over the recording; each window is embedded by
     running the encoder on the `seq_len`-frame chunk centred on it and
     averaging the chunk's token embeddings (readout variants as in
     experiments/common.py). Each window's ground-truth label is the majority
     label of its frames.
  2. The window embeddings are clustered, by K-means with K=50 (default) or by
     DEC (`--clustering dec`, Xie et al. 2016: K-means initialisation refined
     by KL(P||Q) self-training).
  3. Each cluster is mapped to the ground-truth class most frequent among its
     windows (many-to-one majority vote), so consecutive windows that share a
     cluster form a segment carrying that class.
  4. ARI and NMI are computed between mapped and ground-truth labels;
     Boundary-F1 counts a predicted change point as correct if it lies within
     `--tolerance` windows (default 2) of a ground-truth change point.

Metrics are averaged over test recordings, then over `--seeds` clustering
seeds; the four-dataset mean is reported per readout.

Example:
  python experiments/segmentation.py \
      --ind-ckpt runs/mice/individual_encoder_epoch500.pt \
      --soc-ckpt runs/mice/social_encoder_epoch500.pt \
      --corpora-file experiments/corpora_framelabelled.txt \
      --out results/segmentation.json
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402


# ── windows ──────────────────────────────────────────────────────────────────
def window_gt_labels(y: np.ndarray, n_cls: int, window_size: int, window_stride: int) -> np.ndarray:
    """Majority-vote label per display window. y: (T,) int."""
    T = len(y)
    W = max(1, (T - window_size) // window_stride + 1)
    gt = np.zeros(W, dtype=np.int64)
    for w in range(W):
        s = w * window_stride
        gt[w] = int(np.bincount(y[s:min(s + window_size, T)], minlength=n_cls).argmax())
    return gt


def window_chunks(kps: np.ndarray, window_size: int, window_stride: int, seq_len: int) -> np.ndarray:
    """seq_len-frame context chunk centred on each display window.

    kps (T, A, K, 2) -> (W, seq_len, A, K, 2); chunks are shifted to stay
    inside the recording, and zero-padded only if the recording is shorter
    than seq_len.
    """
    T = kps.shape[0]
    W = max(1, (T - window_size) // window_stride + 1)
    out = np.zeros((W, seq_len) + kps.shape[1:], dtype=np.float32)
    half = seq_len // 2
    for w in range(W):
        centre = w * window_stride + window_size // 2
        s = max(0, centre - half)
        e = s + seq_len
        if e > T:
            s, e = max(0, T - seq_len), T
        ch = kps[s:e]
        out[w, :len(ch)] = ch
    return out


# ── clustering ───────────────────────────────────────────────────────────────
class _DECLayer(nn.Module):
    def __init__(self, k: int, d: int, alpha: float = 1.0):
        super().__init__()
        self.mu = nn.Parameter(torch.zeros(k, d))
        self.alpha = alpha

    def forward(self, z):
        d2 = ((z.unsqueeze(1) - self.mu.unsqueeze(0)) ** 2).sum(2)
        q = (1.0 + d2 / self.alpha) ** (-(self.alpha + 1.0) / 2.0)
        return q / q.sum(1, keepdim=True)


def run_dec(X: np.ndarray, k: int, seed: int, n_iter: int = 150, tol: float = 1e-3,
            lr: float = 1e-3, update_interval: int = 5) -> np.ndarray:
    km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
    torch.manual_seed(seed)
    dec = _DECLayer(k, X.shape[1])
    dec.mu.data = torch.from_numpy(km.cluster_centers_.astype(np.float32))
    opt = torch.optim.Adam(dec.parameters(), lr=lr)
    z = torch.from_numpy(X.astype(np.float32))
    prev = km.labels_.copy()
    p = None
    for it in range(n_iter):
        if it % update_interval == 0:
            with torch.no_grad():
                q = dec(z)
                f = q.sum(0, keepdim=True)
                p = q ** 2 / f
                p = p / p.sum(1, keepdim=True)
        opt.zero_grad()
        F.kl_div(dec(z).log(), p, reduction="batchmean").backward()
        opt.step()
        if it % update_interval == 0:
            with torch.no_grad():
                lab = dec(z).argmax(1).numpy()
            if it > 0 and np.mean(lab != prev) < tol:
                break
            prev = lab.copy()
    with torch.no_grad():
        return dec(z).argmax(1).numpy().astype(np.int64)


def cluster(X: np.ndarray, k: int, method: str, seed: int) -> np.ndarray:
    if len(X) <= k:
        return np.arange(len(X)) % k
    if method == "dec":
        return run_dec(X, k, seed)
    return KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(X).astype(np.int64)


# ── metrics ──────────────────────────────────────────────────────────────────
def map_clusters_to_labels(cl: np.ndarray, gt: np.ndarray, n_cls: int) -> np.ndarray:
    """Many-to-one: each cluster takes the most frequent ground-truth class of its windows."""
    out = np.empty_like(cl)
    for c in np.unique(cl):
        m = cl == c
        out[m] = int(np.bincount(gt[m], minlength=n_cls).argmax())
    return out


def boundary_f1(pred: np.ndarray, gt: np.ndarray, tolerance: int = 2) -> float:
    def bounds(x):
        return {i + 1 for i in range(len(x) - 1) if x[i] != x[i + 1]}
    pb, gb = bounds(pred), bounds(gt)
    if not gb:
        return 1.0 if not pb else 0.0
    if not pb:
        return 0.0
    prec = sum(any(abs(a - b) <= tolerance for b in gb) for a in pb) / len(pb)
    rec = sum(any(abs(a - b) <= tolerance for b in pb) for a in gb) / len(gb)
    return 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)


def segment_metrics(cl: np.ndarray, gt: np.ndarray, n_cls: int, tol: int) -> dict:
    mp = map_clusters_to_labels(cl, gt, n_cls)
    return {"ari": 100 * float(adjusted_rand_score(gt, mp)),
            "nmi": 100 * float(normalized_mutual_info_score(gt, mp, average_method="arithmetic")),
            "bf1": 100 * float(boundary_f1(mp, gt, tol))}


# ── embeddings ───────────────────────────────────────────────────────────────
def window_features(ind, smodel, kps, a, device, variants) -> dict:
    """{variant: (W, D)} -- token-mean embedding of each display window's context chunk."""
    ch = window_chunks(kps, a.window_size, a.window_stride, a.seq_len_used)
    want = ("ind", "soc") if smodel is not None else ("ind",)
    E = C.encode(ind, smodel, ch, device, a.extract_bs, want)
    return {v: np.nan_to_num(C.readout(E, v).mean(1)) for v in variants
            if smodel is not None or v.startswith("ind_")}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_model_args(p)
    C.add_data_args(p)
    p.add_argument("--variants", nargs="+", default=["ind_cat", "ind+soc_cat", "ind+soc_mean"],
                   choices=C.VARIANTS)
    p.add_argument("--clustering", choices=["kmeans", "dec"], default="kmeans")
    p.add_argument("--n-clusters", type=int, default=50)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4],
                   help="clustering seeds")
    p.add_argument("--window-size", type=int, default=20)
    p.add_argument("--window-stride", type=int, default=4)
    p.add_argument("--tolerance", type=int, default=2,
                   help="boundary tolerance in windows")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    device = C.get_device(a.device)

    ind, smodel, cfg = C.load_mice(a.ind_ckpt, a.soc_ckpt, device, a.seq_len)
    a.seq_len_used = cfg["seq_len"]
    corpora = C.resolve_corpora(a)
    used = [v for v in a.variants if smodel is not None or v.startswith("ind_")]
    res = {"model": cfg,
           "protocol": {"clustering": a.clustering, "n_clusters": a.n_clusters,
                        "seeds": a.seeds, "window_size": a.window_size,
                        "window_stride": a.window_stride, "context": a.seq_len_used,
                        "tolerance_windows": a.tolerance,
                        "mapping": "many-to-one cluster -> majority ground-truth class",
                        "split": "test, every recording"},
           "corpora": {}}
    for name, (_, te) in corpora.items():
        # segmentation partitions every frame, so it keeps the full class list
        seqs, spec = C.read_recordings(te, name, all_frames=True)
        n_cls = max(len(spec.label_names or []), max(int(y.max()) for _, y in seqs) + 1)
        t0 = time.time()
        per = {v: {s: {"ari": [], "nmi": [], "bf1": []} for s in a.seeds} for v in used}
        n_rec = 0
        for kps, y in seqs:
            if len(kps) < 2 * a.window_size:
                continue
            gt = window_gt_labels(y, n_cls, a.window_size, a.window_stride)
            if len(gt) < 2:
                continue
            n_rec += 1
            feats = window_features(ind, smodel, kps, a, device, used)
            for v, X in feats.items():
                for s in a.seeds:
                    m = segment_metrics(cluster(X, a.n_clusters, a.clustering, s), gt, n_cls,
                                        a.tolerance)
                    for k, val in m.items():
                        per[v][s][k].append(val)
        ent = {"n_recordings": n_rec}
        if n_rec == 0:
            print(f"[{name}] no test recording is long enough; skipped", flush=True)
            continue
        for v in used:
            seed_means = {k: [float(np.mean(per[v][s][k])) for s in a.seeds]
                          for k in ("ari", "nmi", "bf1")}
            ent[v] = {k: {**C.mean_sd(vals), "per_seed": vals} for k, vals in seed_means.items()}
        res["corpora"][name] = ent
        print(f"[{name}] {n_rec} recordings, {time.time() - t0:.0f}s  " + "  ".join(
            f"{v}: ARI {ent[v]['ari']['mean']:.2f} NMI {ent[v]['nmi']['mean']:.2f} "
            f"BF1 {ent[v]['bf1']['mean']:.2f}" for v in used), flush=True)
        C.save_json(res, a.out)

    vs = [v for v in used if all(v in res["corpora"][n] for n in res["corpora"])]
    res["mean_over_corpora"] = {
        v: {k: float(np.mean([res["corpora"][n][v][k]["mean"] for n in res["corpora"]]))
            for k in ("ari", "nmi", "bf1")} for v in vs}
    for v, m in res["mean_over_corpora"].items():
        print(f"mean over {len(res['corpora'])} corpora  {v:<13} ARI {m['ari']:.2f}  "
              f"NMI {m['nmi']:.2f}  BF1 {m['bf1']:.2f}")
    C.save_json(res, a.out)


if __name__ == "__main__":
    main()
