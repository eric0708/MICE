"""Periodic downstream probing during pretraining.

TOKEN/LABEL ALIGNMENT. `utils.transform_to_windows` pads the time axis with
`replicate` and centres one window on EVERY frame, so for seq_len=64 the
encoder emits **W = 64 tokens**, and token t is centred on frame t (token 0
sees frames [0,0,0,1,2], token 63 sees [61,62,63,63,63]). The label for
token t is therefore `ann[start + t]`, a strict one-to-one correspondence.

SAMPLING. Train and validation are built differently:

* TRAIN uses RANDOM OFFSETS. A frame's representation depends on where it sits
  in its subsequence (different neighbours, different relative position), while
  its behaviour label does not. Drawing chunks at random starts therefore
  yields many distinct (representation, label) pairs for the same frame, which
  both enlarges the probe's training set and makes it robust to position --
  matching how pretraining sees each frame at varying offsets.

* VALIDATION uses stride `seq_len//2` and keeps only the MIDDLE `seq_len//2`
  tokens of each chunk, so every frame is scored from the subsequence where it
  has the most bilateral context, and each frame is scored EXACTLY ONCE. The
  leading/trailing `seq_len//4` frames of a recording cannot be central in any
  chunk, so they are taken from the first/last chunk they appear in.

SCORED FRAMES. A corpus whose metadata lists `macro_exclude` labels (the
MABe22 corpora list their background class, `other`) is scored on behaviour
frames only: frames carrying none of the remaining labels get the label
IGNORE and are dropped from the probe's training, held-out and test sets, and
the excluded labels are removed from the class list, so macro-F1 averages over
the behaviours alone. A frame carrying several behaviours takes the first one
in vocab order. Every other corpus is scored on all frames. Setting
MICE_PROBE_ALL_FRAMES=1 (or `all_frames=True` in `_read`) scores every corpus
on all frames, with excluded labels kept as classes.
"""
from __future__ import annotations
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence
import numpy as np
import torch
import torch.nn as nn

# Default corpus layout: the files written by data_prep/prepare_all.sh, i.e.
# <MICE_DATA_ROOT>/<name>_{train,test}.json.
_CORPORA = ("calms21", "crim13", "adaptablesnail", "niftygoldfinch",
            "mouse_lockbox", "mabe22_goodkp_seg", "mabe22_clips")
_SPLITS = {n: (f"{n}_train.json", f"{n}_test.json") for n in _CORPORA}

# Minimum labelled VALIDATION FRAMES for a corpus to be probed; corpora with
# fewer are skipped. Corpora listed in _HIGH_VARIANCE are reported but
# excluded from the "robust" mean used for early stopping / checkpoint selection.
_MIN_PROBE_FRAMES = 300

# Label of a frame that is not scored (see SCORED FRAMES above).
IGNORE = -1
_ALL_FRAMES = os.environ.get("MICE_PROBE_ALL_FRAMES", "0") == "1"


def register_corpus(name: str, train_json: str, test_json: str) -> None:
    """Make a corpus probeable during pretraining.

    `_SPLITS` above holds the default corpus layout. Paths are relative to the
    probe root (see `data_root`), so a new corpus is registered as, e.g.

        from utils.periodic_probe import register_corpus
        register_corpus("mycorpus", "data/mine_train.json",
                                    "data/mine_test.json")

    before `--fprobe-datasets mycorpus` is passed. An unregistered corpus is
    skipped with the warning `[probe] <name>: no split registered`.
    """
    _SPLITS[name] = (train_json, test_json)


def data_root() -> "Path":
    """Root that `_SPLITS`' relative paths resolve against.

    Defaults to the current working directory. Set MICE_DATA_ROOT to point the
    probe at a corpus tree somewhere else without editing `_SPLITS`.
    """
    import os
    return Path(os.environ.get("MICE_DATA_ROOT", "."))
_HIGH_VARIANCE: tuple = ()
# Corpora listed here are reported per corpus but excluded from the robust mean.


def _read(root: Path, ds: str, rel: str, native: bool = False,
          all_frames: Optional[bool] = None):
    """native=True keeps the dataset's OWN keypoint count (for single-dataset
    checkpoints whose patching layer is sized for native K); otherwise the
    universal 12-slot space is used.

    Labels are (T,) class indices. With `all_frames` False (the default unless
    MICE_PROBE_ALL_FRAMES=1), a corpus with `macro_exclude` labels is reduced to
    its behaviour classes: frames without one are IGNORE, and
    spec.label_names lists the behaviours only."""
    from dataset.multi_dataset_loader import (load_calms21_json_spec,
                                              pad_keypoints_to_universal)
    path = root / rel
    if not path.exists():
        print(f"  [probe] {ds}: MISSING {rel}", flush=True)
        return None, None
    seqs, spec = load_calms21_json_spec(path, ds)
    keep = _scored_classes(spec, _ALL_FRAMES if all_frames is None else all_frames)
    n_mice = int(getattr(spec, "n_mice", 2) or 2)
    out = []
    for data in seqs.values():
        kps = (np.asarray(data["kps"], dtype=np.float32)[:, :n_mice] if native
               else pad_keypoints_to_universal(data["kps"], spec)[:, :n_mice])
        ann = data["annot"]
        if ann.ndim == 1:
            ann = ann[:, None]
        if keep is None:
            y = (np.rint(ann[:, 0]).astype(np.int64) if ann.shape[1] == 1
                 else ann.argmax(1).astype(np.int64))
        elif ann.shape[1] == 1:
            cls = np.rint(ann[:, 0]).astype(np.int64)
            remap = np.full(len(spec.label_names), IGNORE, dtype=np.int64)
            remap[keep] = np.arange(len(keep))
            ok = (cls >= 0) & (cls < len(remap))
            y = np.where(ok, remap[np.where(ok, cls, 0)], IGNORE)
        else:
            beh = ann[:, keep]
            y = np.where(beh.max(1) > 0, beh.argmax(1), IGNORE).astype(np.int64)
        out.append((kps.astype(np.float32), y))
    if keep is not None:
        spec.label_names = [spec.label_names[j] for j in keep]
    return out, spec


def _scored_classes(spec, all_frames: bool) -> Optional[List[int]]:
    """Indices of the behaviour classes when frames without one are dropped,
    or None when every frame is scored with the full class list."""
    excl = set(getattr(spec, "macro_exclude", []) or [])
    if all_frames or not excl:
        return None
    keep = [j for j, n in enumerate(spec.label_names) if n not in excl]
    return keep if 2 <= len(keep) < len(spec.label_names) else None


def n_scored(labels) -> int:
    """Number of scored frames in a label array or a list of label arrays."""
    if isinstance(labels, (list, tuple)):
        return int(sum(n_scored(l) for l in labels))
    return int((np.asarray(labels) != IGNORE).sum())


def _build_train(seqs, seq_len, n_chunks, rng):
    """Random-offset chunks; every one of the seq_len tokens is an entry.

    Also returns the RECORDING INDEX of each chunk, so the probe can hold out
    its early-stopping slice by recording (random offsets repeat the same frame
    across chunks, so a split over chunks would not be independent).
    """
    usable = [(k, y) for k, y in seqs if len(k) >= seq_len]
    if not usable:
        return None
    lens = np.array([len(k) - seq_len + 1 for k, _ in usable], dtype=np.float64)
    pick = rng.choice(len(usable), size=n_chunks, p=lens / lens.sum())
    chunks, labels, rec = [], [], []
    for i in pick:
        k, y = usable[i]
        s = int(rng.integers(0, len(k) - seq_len + 1))     # RANDOM offset
        chunks.append(k[s:s + seq_len])
        labels.append(y[s:s + seq_len])                    # token t <-> frame s+t
        rec.append(int(i))
    return (np.stack(chunks, 0), np.stack(labels, 0),
            np.asarray(rec, dtype=np.int64), len(usable))


def _build_val(seqs, seq_len):
    """Stride seq_len//2, keep the middle seq_len//2 tokens; each frame once."""
    half, quarter = seq_len // 2, seq_len // 4
    chunks, tok_idx, labels = [], [], []
    ci = 0
    for k, y in seqs:
        T = len(k)
        if T < seq_len:
            continue
        starts = list(range(0, T - seq_len + 1, half))
        if starts[-1] != T - seq_len:
            starts.append(T - seq_len)
        covered = np.zeros(T, dtype=bool)
        for j, s in enumerate(starts):
            lo = s if j == 0 else s + quarter                     # head frames
            hi = s + seq_len if j == len(starts) - 1 else s + quarter + half
            sel = [t for t in range(lo, hi) if not covered[t]]
            if not sel:
                continue
            covered[np.array(sel)] = True
            chunks.append(k[s:s + seq_len])
            tok_idx.append(np.array([t - s for t in sel], dtype=np.int64))
            labels.append(y[np.array(sel)])
            ci += 1
    if not chunks:
        return None
    return (np.stack(chunks, 0), tok_idx, labels)


def build_cache(root: Path, datasets: Sequence[str], seq_len: int,
                window_size: int = 0, chunk_stride: int = 0,
                n_train: int = 20000, n_test: int = 0, seed: int = 0,
                min_frames: int = _MIN_PROBE_FRAMES,
                native: bool = False) -> Dict[str, dict]:
    """Read every corpus ONCE. window_size/chunk_stride/n_test are accepted for
    call-site compatibility and unused: W is always seq_len, and the validation
    geometry is fixed (stride seq_len//2, middle seq_len//2)."""
    rng = np.random.default_rng(seed)
    cache: Dict[str, dict] = {}
    for ds in datasets:
        if ds not in _SPLITS:
            print(f"  [probe] {ds}: no split registered, skipping", flush=True)
            continue
        tr_rel, te_rel = _SPLITS[ds]
        tr_seqs, spec = _read(root, ds, tr_rel, native)
        te_seqs, _ = _read(root, ds, te_rel, native)
        if not tr_seqs or not te_seqs:
            continue
        tr = _build_train(tr_seqs, seq_len, n_train, rng)
        te = _build_val(te_seqs, seq_len)
        if tr is None or te is None:
            print(f"  [probe] {ds}: no usable chunks, skipping", flush=True)
            continue
        n_cls = max(len(spec.label_names),
                    int(max(tr[1].max(), max(l.max() for l in te[2]))) + 1)
        n_recordings = tr[3]
        n_val_frames = n_scored(te[2])
        if n_val_frames < min_frames:
            print(f"  [probe] {ds}: SKIPPED -- only {n_val_frames} labelled val "
                  f"frames (need >={min_frames}).", flush=True)
            continue
        if ds in _HIGH_VARIANCE:
            print(f"  [probe] {ds}: single-recording split -- reported, but "
                  f"EXCLUDED from probe/mean_robust (high variance, no "
                  f"recording-level generalisation).", flush=True)
        if n_cls < 2:
            print(f"  [probe] {ds}: only {n_cls} class, skipping", flush=True)
            continue
        cache[ds] = {"train": tr, "val": te,
                     "n_mice": int(getattr(spec, "n_mice", 2) or 2),
                     "n_classes": n_cls,
                     "K": int(tr[0].shape[3])}
        print(f"  [probe] {ds}: train pool {len(tr[0])} random-offset chunks; "
              f"val {len(te[0])} chunks covering {n_val_frames} scored frames once "
              f"(stride {seq_len//2}, middle {seq_len//2}); n_mice="
              f"{cache[ds]['n_mice']} classes={n_cls} "
              f"train_recordings={n_recordings}", flush=True)
    return cache


def _cat_animals(t: torch.Tensor) -> torch.Tensor:
    """(B, A, W, D) -> (B, W, A*D): concatenate animals, never average."""
    B, A, W, D = t.shape
    return t.permute(0, 2, 1, 3).reshape(B, W, A * D)


@torch.no_grad()
def _features(ind_encoder, social_model, chunks, n_mice, device, want, bs=16):
    outs: Dict[str, List[torch.Tensor]] = {k: [] for k in want}
    for i in range(0, len(chunks), bs):
        b = torch.from_numpy(chunks[i:i + bs]).float()
        b = b.permute(0, 2, 1, 3, 4).contiguous().to(device)    # (B,n,T,K,2)
        if "ind" in want:
            hs = [ind_encoder(b[:, a])["concat_embeddings"] for a in range(n_mice)]
            outs["ind"].append(_cat_animals(torch.stack(hs, 1)).cpu())
        if "soc" in want:
            o = social_model(b, return_individual=True)
            outs["soc"].append(_cat_animals(o["social"]).cpu())
    return {k: torch.cat(v, 0).numpy() for k, v in outs.items() if v}


def _probe(Xtr, ytr, Xte, yte, n_cls, device, epochs=200, seed=0,
           val_frac=0.15, patience=20, groups=None, n_groups=0):
    """Class-balanced 2-layer MLP with EARLY STOPPING on a held-out slice.

    A held-out slice of the TRAIN pool (by recording when `groups` is given)
    selects the epoch; the test set is evaluated once at the end.
    """
    from sklearn.metrics import f1_score
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    # unscored frames take no part in training, early stopping or scoring
    ktr, kte = ytr != IGNORE, yte != IGNORE
    Xtr, ytr, Xte, yte = Xtr[ktr], ytr[ktr], Xte[kte], yte[kte]
    if groups is not None:
        groups = groups[ktr]
    mu, sd = Xtr.mean(0, keepdims=True), Xtr.std(0, keepdims=True) + 1e-6
    Xa = torch.tensor((Xtr - mu) / sd, dtype=torch.float32, device=device)
    Xte_t = torch.tensor((Xte - mu) / sd, dtype=torch.float32, device=device)
    ya = torch.tensor(ytr, dtype=torch.long, device=device)

    # Split by RECORDING when group ids are available (random-offset chunks
    # repeat frames, so a per-frame split would not be independent).
    if groups is not None and n_groups > 1:
        gs = rng.permutation(n_groups)
        n_hold = max(1, int(round(val_frac * n_groups)))
        hold = set(gs[:n_hold].tolist())
        vmask = np.fromiter((g in hold for g in groups), bool, len(groups))
        if vmask.all() or not vmask.any():      # degenerate -> fall back
            vmask = np.zeros(len(groups), bool)
            vmask[rng.permutation(len(groups))[:max(1, int(val_frac * len(groups)))]] = True
        vi = torch.as_tensor(np.flatnonzero(vmask), device=device)
        ti = torch.as_tensor(np.flatnonzero(~vmask), device=device)
    else:
        perm = rng.permutation(len(Xa))
        nv = max(1, int(val_frac * len(Xa)))
        vi = torch.as_tensor(perm[:nv].copy(), device=device)
        ti = torch.as_tensor(perm[nv:].copy(), device=device)
    Xt, yt = Xa[ti], ya[ti]
    Xv, yv = Xa[vi], ya[vi]
    yv_np = yv.cpu().numpy()

    cnt = torch.bincount(yt, minlength=n_cls).float().clamp_min(1)
    w = (cnt.sum() / (n_cls * cnt)).to(device)
    net = nn.Sequential(nn.Linear(Xa.shape[1], 256), nn.ReLU(),
                        nn.Linear(256, n_cls)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss(weight=w)

    best, best_sd, bad = -1.0, None, 0
    for _ in range(epochs):
        net.train()
        pm = torch.randperm(len(Xt), device=device)
        for j in range(0, len(pm), 4096):
            k = pm[j:j + 4096]
            opt.zero_grad(); crit(net(Xt[k]), yt[k]).backward(); opt.step()
        net.eval()
        with torch.no_grad():
            pv = net(Xv).argmax(1).cpu().numpy()
        f1v = f1_score(yv_np, pv, average="macro", zero_division=0)
        if f1v > best:
            best, bad = f1v, 0
            best_sd = {k2: v.detach().clone() for k2, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_sd is not None:
        net.load_state_dict(best_sd)
    net.eval()
    with torch.no_grad():
        pte = net(Xte_t).argmax(1).cpu().numpy()
        ptr = net(Xt).argmax(1).cpu().numpy()
    f = lambda y, p: 100 * f1_score(y, p, average="macro", zero_division=0)
    return (f(yte, pte), int(len(np.unique(pte))),
            f(yt.cpu().numpy(), ptr))


def run(cache, device, stage: str, ind_encoder=None, social_model=None,
        probe_epochs: int = 200, extract_bs: int = 16,
        n_train: int = 1200, n_test: int = 0, epoch: int = 0) -> Dict[str, float]:
    """stage "individual" -> ind_cat; "social" -> soc_cat and ind+soc_cat.

    A fresh random subset of n_train chunks is drawn from each corpus's
    random-offset train pool every call (seeded by `epoch`). Validation is the
    FULL fixed middle-token set, so the test estimate carries no draw noise.
    """
    want = ("ind",) if stage == "individual" else ("ind", "soc")
    # ind_cat is reported in BOTH stages: it is the individual encoder's own
    # readout and stays comparable across stage 1 and stage 2.
    readouts = (("ind_cat",) if stage == "individual"
                else ("ind_cat", "soc_cat", "ind+soc_cat"))
    rng = np.random.default_rng(1_000_003 + epoch)

    was_i = ind_encoder.training if ind_encoder is not None else False
    was_s = social_model.training if social_model is not None else False
    if ind_encoder is not None: ind_encoder.eval()
    if social_model is not None: social_model.eval()

    out: Dict[str, float] = {}
    per: Dict[str, List[float]] = {r: [] for r in readouts}
    try:
        for ds, c in cache.items():
            try:
                nm, ncl = c["n_mice"], c["n_classes"]
                Ctr_all, Ytr_all, Rtr_all, n_rec = c["train"]
                k = min(n_train, len(Ctr_all))
                idx = np.sort(rng.choice(len(Ctr_all), size=k, replace=False))
                Ctr, Ytr, Rtr = Ctr_all[idx], Ytr_all[idx], Rtr_all[idx]
                Cte, tok_idx, lab = c["val"]

                Ftr = _features(ind_encoder, social_model, Ctr, nm, device, want, extract_bs)
                Fte = _features(ind_encoder, social_model, Cte, nm, device, want, extract_bs)

                # Train and val have different geometry, so they use separate
                # gathers.
                def g_train(F):
                    """every token of every train chunk"""
                    return F.reshape(-1, F.shape[-1])

                def g_val(F):
                    """only the selected middle tokens of each val chunk"""
                    return np.concatenate(
                        [F[i, tok_idx[i]] for i in range(len(tok_idx))], 0)

                mats = {"ind_cat": (g_train(Ftr["ind"]), g_val(Fte["ind"]))}
                if stage != "individual":
                    mats["soc_cat"] = (g_train(Ftr["soc"]), g_val(Fte["soc"]))
                    mats["ind+soc_cat"] = (
                        np.concatenate([g_train(Ftr["ind"]), g_train(Ftr["soc"])], -1),
                        np.concatenate([g_val(Fte["ind"]), g_val(Fte["soc"])], -1))
                ytr = Ytr.reshape(-1)
                yte = np.concatenate(lab, 0)
                # per-FRAME recording id, so the probe can hold out recordings
                gtr = np.repeat(Rtr, Ytr.shape[1])

                for name, (Xtr, Xte) in mats.items():
                    f1, npred, f1_tr = _probe(Xtr, ytr, Xte, yte, ncl, device,
                                              probe_epochs, groups=gtr,
                                              n_groups=n_rec)
                    out[f"probe/{ds}/{name}"] = f1
                    out[f"probe/{ds}/{name}_train"] = f1_tr
                    out[f"probe/{ds}/{name}_gap"] = f1_tr - f1
                    out[f"probe/{ds}/{name}_classes_pred"] = npred
                    per[name].append(f1)
                out[f"probe/{ds}/n_train_frames"] = n_scored(ytr)
                out[f"probe/{ds}/n_val_frames"] = n_scored(yte)
            except Exception as e:
                print(f"  [probe] {ds} FAILED: {type(e).__name__}: {e}", flush=True)
        for r, v in per.items():
            if v:
                out[f"probe/mean/{r}"] = float(np.mean(v))
                out[f"probe/n_datasets/{r}"] = len(v)
        # robust mean excludes single-recording corpora; this is what early
        # stopping and best-checkpoint selection should key on.
        for r in readouts:
            vr = [out[f"probe/{d}/{r}"] for d in cache
                  if f"probe/{d}/{r}" in out and d not in _HIGH_VARIANCE]
            if vr:
                out[f"probe/mean_robust/{r}"] = float(np.mean(vr))
                out[f"probe/n_datasets_robust/{r}"] = len(vr)
        for r in readouts:
            tr = [v for k2, v in out.items() if k2.endswith(f"/{r}_train")]
            if tr:
                out[f"probe/mean/{r}_train"] = float(np.mean(tr))
                out[f"probe/mean/{r}_gap"] = (out[f"probe/mean/{r}_train"]
                                              - out.get(f"probe/mean/{r}", 0.0))
    finally:
        if ind_encoder is not None and was_i: ind_encoder.train()
        if social_model is not None and was_s: social_model.train()
    return out


def selection_metric(metrics: Dict[str, float], stage: str) -> Optional[float]:
    """Prefer the robust mean (single-recording corpora excluded) so a noisy
    corpus cannot trigger or suppress early stopping on its own."""
    def pick(key):
        return metrics.get(f"probe/mean_robust/{key}", metrics.get(f"probe/mean/{key}"))
    if stage == "individual":
        return pick("ind_cat")
    v = [x for x in (pick("ind+soc_cat"), pick("soc_cat")) if x is not None]
    return max(v) if v else None
