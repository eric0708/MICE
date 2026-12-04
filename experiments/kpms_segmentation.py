#!/usr/bin/env python3
"""Keypoint-MoSeq segmentation scored with the MICE segmentation metrics.

Reproduces the Keypoint-MoSeq comparison (Table 9). OPTIONAL: requires the
`keypoint-moseq` package (and its JAX stack), which is not a MICE dependency.
This script imports neither torch nor any MICE module, so it can run in a
separate environment that has only numpy, scikit-learn and keypoint-moseq.

Data preparation (both protocols):
  * keypoints are read from the MICE JSON in each corpus's own skeleton;
  * coordinates are rescaled so the median body span of the training animals
    is `--target-span` (Keypoint-MoSeq's noise defaults assume pixel units);
  * (0,0) keypoints are linearly interpolated from the same keypoint's valid
    frames (a keypoint never observed takes the body centroid) and given
    confidence 0.01 (1.0 otherwise); an animal with < 5% valid frames in a
    recording is dropped from it;
  * each animal is a separate sequence sharing one skeleton (Keypoint-MoSeq
    models one egocentric pose per sequence).

The stickiness kappa is chosen by a short AR-only scan on a subset of the
training animals (median syllable duration closest to `--target-dur` frames),
lowered 10x for the full model and corrected by the measured AR duration.

Protocols:
  trainfit       one model is fitted on the training recordings (capped at
                 `--max-train-frames`) and applied to every test recording
  per-recording  a separate model is fitted on each test recording

Scoring matches experiments/segmentation.py: per-frame syllables are reduced to
display windows (`--window-size` / `--window-stride`, majority vote), clusters
are mapped many-to-one to ground-truth classes, and ARI / NMI / Boundary-F1
(tolerance 2 windows) are computed per animal. The headline is the best animal
per recording; the mean over animals is also reported.

`--dry-run` performs the data preparation and window labelling without
importing keypoint-moseq.

Example:
  python experiments/kpms_segmentation.py --protocol trainfit \
      --corpus calms21 data/calms21_train.json data/calms21_test.json \
      --out results/kpms_calms21.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score


# ── data ─────────────────────────────────────────────────────────────────────
def read_json_corpus(path: Path):
    """[(name, kps (T, M, K, 2), labels (T,))], label_names -- native skeleton."""
    raw = json.loads(Path(path).read_text())
    seqs = raw[next(iter(raw))]
    out, names = [], None
    for sname, d in seqs.items():
        k = np.asarray(d["keypoints"], dtype=np.float64)
        if k.ndim == 4 and k.shape[-1] != 2 and k.shape[2] == 2:
            k = k.transpose(0, 1, 3, 2)
        ann = np.asarray(d["annotations"])
        y = ann.argmax(1) if ann.ndim == 2 else ann.astype(np.int64)
        if names is None:
            vocab = (d.get("metadata") or {}).get("vocab") or {}
            names = [n for n, _ in sorted(vocab.items(), key=lambda kv: kv[1])]
        out.append((sname, np.nan_to_num(k), y.astype(np.int64)))
    n_cls = max(len(names or []), max(int(y.max()) for _, _, y in out) + 1)
    names = list(names or []) + [str(i) for i in range(len(names or []), n_cls)]
    return out, names


def body_scale(recordings, target_span: float) -> float:
    spans = []
    for _, k, _ in recordings:
        for m in range(k.shape[1]):
            km = k[:, m]
            ok = (np.abs(km).sum(-1) > 0).all(1)
            if ok.sum() > 100:
                km = km[ok]
                spans.append(np.median(np.linalg.norm(km.max(1) - km.min(1), axis=-1)))
    if not spans:
        raise SystemExit("no animal has >100 fully tracked frames; cannot set the scale")
    return target_span / float(np.median(spans))


def clean_animal(k: np.ndarray, scale: float):
    """(T, K, 2) -> (coords, confidences) with (0,0) keypoints interpolated, or None."""
    valid = np.abs(k).sum(-1) > 0
    if valid.mean() < 0.05:
        return None
    T, K, _ = k.shape
    out = np.empty_like(k, dtype=np.float64)
    t = np.arange(T)
    cen = np.where(valid[..., None], k, np.nan)
    with np.errstate(invalid="ignore"):
        c = np.nanmean(cen, axis=1)
    for j in range(K):
        v = valid[:, j]
        for dd in range(2):
            if v.sum() >= 2:
                out[:, j, dd] = np.interp(t, t[v], k[v, j, dd])
            else:
                cv = ~np.isnan(c[:, dd])
                out[:, j, dd] = np.interp(t, t[cv], c[cv, dd])
    return out * scale, np.where(valid, 1.0, 0.01)


# ── metrics (as experiments/segmentation.py) ─────────────────────────────────
def window_majority(labels: np.ndarray, ws: int, wst: int, n_cls: int = 0) -> np.ndarray:
    T = len(labels)
    W = max(1, (T - ws) // wst + 1)
    m = max(n_cls, int(labels.max()) + 1)
    return np.array([np.bincount(labels[w * wst:min(w * wst + ws, T)], minlength=m).argmax()
                     for w in range(W)], dtype=np.int64)


def map_clusters_to_labels(cl, gt, n_cls):
    out = np.empty_like(cl)
    for c in np.unique(cl):
        m = cl == c
        out[m] = int(np.bincount(gt[m], minlength=n_cls).argmax())
    return out


def boundary_f1(pred, gt, tolerance=2):
    def b(x):
        return {i + 1 for i in range(len(x) - 1) if x[i] != x[i + 1]}
    pb, gb = b(pred), b(gt)
    if not gb:
        return 1.0 if not pb else 0.0
    if not pb:
        return 0.0
    prec = sum(any(abs(a - c) <= tolerance for c in gb) for a in pb) / len(pb)
    rec = sum(any(abs(a - c) <= tolerance for c in pb) for a in gb) / len(gb)
    return 0.0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)


def score(syll, gt, n_cls, ws, wst, tol):
    pred = window_majority(np.asarray(syll).astype(np.int64), ws, wst)[:len(gt)]
    g = gt[:len(pred)]
    mp = map_clusters_to_labels(pred, g, n_cls)
    return {"ari": 100 * float(adjusted_rand_score(g, mp)),
            "nmi": 100 * float(normalized_mutual_info_score(g, mp)),
            "bf1": 100 * float(boundary_f1(mp, g, tol)),
            "n_clusters_found": int(len(np.unique(pred)))}


# ── Keypoint-MoSeq ───────────────────────────────────────────────────────────
def kpms_config(bodyparts, k, kappa, dim=2, latent_dim=10, nlags=3):
    """The config dict kpms.load_config() would return, including the integer
    anterior/posterior index arrays that fit_pca / init_model consume."""
    import jax.numpy as jnp
    K = len(bodyparts)
    return dict(
        error_estimator={"slope": -0.5, "intercept": 0.25},
        obs_hypparams={"sigmasq_0": 0.1, "sigmasq_C": 0.1, "nu_sigma": 1e5, "nu_s": 5},
        ar_hypparams={"latent_dim": int(min(latent_dim, (K - 1) * dim)), "nlags": nlags,
                      "S_0_scale": 0.01, "K_0_scale": 10.0},
        trans_hypparams={"num_states": int(k), "gamma": 1e3, "alpha": 5.7, "kappa": float(kappa)},
        cen_hypparams={"sigmasq_loc": 0.5}, added_noise_level=0.1,
        PCA_fitting_num_frames=1000000, conf_threshold=0.5, conf_pseudocount=1e-3,
        whiten=True, fix_heading=False, verbose=False,
        bodyparts=list(bodyparts), use_bodyparts=list(bodyparts), skeleton=[],
        anterior_bodyparts=[bodyparts[0]], posterior_bodyparts=[bodyparts[-1]],
        anterior_idxs=jnp.array([0]), posterior_idxs=jnp.array([K - 1]), seg_length=None)


_COMMON = dict(save_every_n_iters=None, generate_progress_plots=False,
               parallel_message_passing=False, verbose=False)


def median_duration(z, mask=None):
    z = np.asarray(z)
    z = z[None] if z.ndim == 1 else z
    m = np.ones_like(z, bool) if mask is None else np.asarray(mask).astype(bool)[:, -z.shape[1]:]
    runs, used = [], set()
    for zi, mi in zip(z, m):
        zi = zi[mi]
        if len(zi):
            used.update(np.unique(zi).tolist())
            runs.extend(np.diff(np.r_[0, np.flatnonzero(np.diff(zi)) + 1, len(zi)]).tolist())
    return (float(np.median(runs)) if runs else float("nan")), len(used)


def fit(kpms, coords, confs, bodyparts, a, kappa_ar):
    cfg = kpms_config(bodyparts, a.n_clusters, kappa_ar)
    data, meta = kpms.format_data(coords, confidences=confs, **cfg)
    pca = kpms.fit_pca(**data, **cfg)
    model = kpms.init_model(data, pca=pca, seed=a.seed, **cfg)
    model = kpms.fit_model(model, data, meta, ar_only=True, start_iter=0,
                           num_iters=a.ar_iters, **_COMMON)[0]
    ar_dur, ar_used = median_duration(model["states"]["z"], data.get("mask"))
    corr = float(np.clip(a.target_dur / ar_dur, 0.1, 10.0)) if np.isfinite(ar_dur) else 1.0
    kappa_full = kappa_ar / 10.0 * corr
    if a.full_iters:
        model = kpms.update_hypparams(model, kappa=float(kappa_full))
        model = kpms.fit_model(model, data, meta, ar_only=False, start_iter=a.ar_iters,
                               num_iters=a.ar_iters + a.full_iters, **_COMMON)[0]
    dur, used = median_duration(model["states"]["z"], data.get("mask"))
    return model, cfg, meta, {"ar_median_dur": ar_dur, "ar_states_used": ar_used,
                              "kappa_full": kappa_full, "full_median_dur": dur,
                              "full_states_used": used}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--corpus", nargs=3, required=True, metavar=("NAME", "TRAIN_JSON", "TEST_JSON"))
    p.add_argument("--protocol", choices=["trainfit", "per-recording"], default="trainfit")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--n-clusters", type=int, default=50)
    p.add_argument("--max-train-frames", type=int, default=50000)
    p.add_argument("--scan-frames", type=int, default=20000)
    p.add_argument("--scan-iters", type=int, default=15)
    p.add_argument("--kappas", type=float, nargs="+", default=[1e3, 1e4, 1e5, 1e6, 1e7],
                   help="AR-stage kappa candidates; a single value skips the scan")
    p.add_argument("--target-dur", type=float, default=12.0)
    p.add_argument("--ar-iters", type=int, default=30)
    p.add_argument("--full-iters", type=int, default=15)
    p.add_argument("--apply-iters", type=int, default=30)
    p.add_argument("--target-span", type=float, default=200.0)
    p.add_argument("--window-size", type=int, default=20)
    p.add_argument("--window-stride", type=int, default=4)
    p.add_argument("--tolerance", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    t0 = time.time()
    name, tr_json, te_json = a.corpus

    train, label_names = read_json_corpus(Path(tr_json))
    test, _ = read_json_corpus(Path(te_json))
    n_cls = len(label_names)
    K = train[0][1].shape[2]
    bodyparts = [f"kp{j}" for j in range(K)]
    scale = body_scale(train, a.target_span)
    print(f"[{name}] {len(train)} train / {len(test)} test recordings, K={K}, "
          f"scale x{scale:.2f}", flush=True)

    tr = []
    for i, (_, k, _) in enumerate(train):
        for m in range(k.shape[1]):
            r = clean_animal(k[:, m], scale)
            if r is not None:
                tr.append((f"tr{i}_a{m}", r[0], r[1]))
    per = max(1000, a.max_train_frames // max(1, len(tr)))
    coords, confs = {}, {}
    for key, c, cf in tr:
        if len(c) > per:
            s = (len(c) - per) // 2
            c, cf = c[s:s + per], cf[s:s + per]
        coords[key], confs[key] = c, cf
    gts = [window_majority(y, a.window_size, a.window_stride, n_cls) for _, _, y in test]
    print(f"[{name}] training set: {len(coords)} animal-recordings, "
          f"{sum(len(v) for v in coords.values()):,} frames; test windows "
          f"{sum(len(g) for g in gts):,}", flush=True)
    res = {"corpus": name, "protocol": a.protocol, "label_names": label_names,
           "scale": scale, "config": {k: v for k, v in vars(a).items()
                                      if k not in ("corpus", "out")}}
    if a.dry_run:
        res["dry_run"] = True
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))
        print(f"[dry-run] data preparation OK; wrote {a.out}")
        return

    import keypoint_moseq as kpms

    scan = []
    if len(a.kappas) > 1:
        per_s = max(500, a.scan_frames // max(1, len(coords)))
        sc = {k: v[:per_s] for k, v in coords.items()}
        sf = {k: v[:per_s] for k, v in confs.items()}
        for kap in a.kappas:
            cfg = kpms_config(bodyparts, a.n_clusters, kap)
            data, meta = kpms.format_data(sc, confidences=sf, **cfg)
            pca = kpms.fit_pca(**data, **cfg)
            mdl = kpms.init_model(data, pca=pca, seed=a.seed, **cfg)
            mdl = kpms.fit_model(mdl, data, meta, ar_only=True, start_iter=0,
                                 num_iters=a.scan_iters, **_COMMON)[0]
            dur, used = median_duration(mdl["states"]["z"], data.get("mask"))
            scan.append({"kappa": kap, "median_dur": dur, "states_used": used})
            print(f"  scan kappa={kap:.0e}: median duration {dur:.1f}, {used} states", flush=True)
        kappa_ar = min(scan, key=lambda s: abs(np.log(s["median_dur"] / a.target_dur))
                       if np.isfinite(s["median_dur"]) else 1e9)["kappa"]
    else:
        kappa_ar = a.kappas[0]
    res["kappa_scan"], res["kappa_ar"] = scan, kappa_ar

    if a.protocol == "trainfit":
        model, cfg, _, stats = fit(kpms, coords, confs, bodyparts, a, kappa_ar)
        res["fit"] = stats

    per_rec = []
    for (sname, k, _), gt in zip(test, gts):
        te_c, te_f = {}, {}
        for m in range(k.shape[1]):
            r = clean_animal(k[:, m], scale)
            if r is not None:
                te_c[f"a{m}"], te_f[f"a{m}"] = r
        if not te_c:
            continue
        if a.protocol == "trainfit":
            te_data, te_meta = kpms.format_data(te_c, confidences=te_f, **cfg)
            out = kpms.apply_model(model, te_data, te_meta, save_results=False,
                                   num_iters=a.apply_iters, **cfg)
            stats_r = None
        else:
            mdl, _, meta, stats_r = fit(kpms, te_c, te_f, bodyparts, a, kappa_ar)
            out = kpms.extract_results(mdl, meta, save_results=False)
        animals = [{"animal": int(key[1:]),
                    **score(out[key]["syllable"], gt, n_cls, a.window_size, a.window_stride,
                            a.tolerance)} for key in te_c if key in out]
        if not animals:
            continue
        best = max(animals, key=lambda x: x["ari"])
        per_rec.append({"recording": sname, "per_animal": animals, "fit": stats_r,
                        "best": {k2: best[k2] for k2 in ("ari", "nmi", "bf1")},
                        "mean_over_animals": {k2: float(np.mean([x[k2] for x in animals]))
                                              for k2 in ("ari", "nmi", "bf1")}})
        print(f"  {sname}: best animal ARI {best['ari']:.2f} NMI {best['nmi']:.2f} "
              f"BF1 {best['bf1']:.2f} ({time.time() - t0:.0f}s)", flush=True)
    if not per_rec:
        raise SystemExit("no test recording could be scored")
    res["per_recording"] = per_rec
    res["summary_best_animal"] = {k2: float(np.mean([r["best"][k2] for r in per_rec]))
                                  for k2 in ("ari", "nmi", "bf1")}
    res["summary_mean_animal"] = {k2: float(np.mean([r["mean_over_animals"][k2] for r in per_rec]))
                                  for k2 in ("ari", "nmi", "bf1")}
    res["wall_s"] = time.time() - t0
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=1))
    s = res["summary_best_animal"]
    print(f"[{name}] {a.protocol}: ARI {s['ari']:.2f} NMI {s['nmi']:.2f} BF1 {s['bf1']:.2f} "
          f"-> {a.out}")


if __name__ == "__main__":
    main()
