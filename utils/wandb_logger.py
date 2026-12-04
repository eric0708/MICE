#!/usr/bin/env python3
"""
Weights & Biases logging for MICE pretraining, plus a periodic downstream probe.

The probe trains a small shallow classifier on the current embeddings so that
downstream behaviour-classification quality can be tracked during pretraining,
alongside the SSL losses. It is a quick trend signal; use evaluate.py for final
numbers.

Everything is fail-soft: every entry point is wrapped, and a logging or probe
error prints a warning instead of stopping training.
"""
from __future__ import annotations

import math
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

_WANDB = None          # module handle, set by init()
_RUN = None
_T0 = None


# =============================================================================
# Setup
# =============================================================================
def init(args, extra_config: Optional[Dict[str, Any]] = None):
    """Start a W&B run. Returns the run, or None when --wandb is not set."""
    global _WANDB, _RUN, _T0
    if not getattr(args, "wandb", False):
        return None
    try:
        import wandb
    except ImportError:
        print("[wandb] package not installed -- run `pip install wandb`. Continuing without logging.")
        return None

    arm = "causal" if getattr(args, "causal_attention", False) else "bidirectional"
    name = getattr(args, "wandb_run_name", None) or f"{arm}-{getattr(args,'dataset','?')}"
    tags = [t for t in (getattr(args, "wandb_tags", "") or "").split(",") if t]
    tags.append(arm)

    cfg = {k: (str(v) if not isinstance(v, (int, float, bool, type(None))) else v)
           for k, v in vars(args).items()}
    cfg["arm"] = arm
    if extra_config:
        cfg.update(extra_config)

    # A wandb init failure is caught and training continues without logging.
    try:
        _RUN = wandb.init(
            project=getattr(args, "wandb_project", "mice"),
            entity=getattr(args, "wandb_entity", None),
            name=name,
            group=getattr(args, "wandb_group", None),
            tags=tags,
            config=cfg,
        )
    except Exception as e:                                     # noqa: BLE001
        print(f"[wandb] init FAILED ({type(e).__name__}: {e}). "
              f"Continuing WITHOUT wandb -- metrics still go to stdout and to "
              f"the run's fprobe_history.jsonl.", flush=True)
        _RUN = None
        return None
    _WANDB = wandb
    _T0 = time.time()
    # Step semantics differ per phase, so declare explicit x-axes rather than
    # letting W&B infer a single global step (which would interleave the two
    # phases on one axis and make the charts unreadable).
    wandb.define_metric("individual/epoch")
    wandb.define_metric("individual/*", step_metric="individual/epoch")
    wandb.define_metric("social/epoch")
    wandb.define_metric("social/*", step_metric="social/epoch")
    wandb.define_metric("downstream/epoch")
    wandb.define_metric("downstream/*", step_metric="downstream/epoch")
    # Per-frame multi-corpus probe (utils.periodic_probe). Its own x-axis, so
    # the stage-1 and stage-2 curves do not interleave with the SSL losses.
    wandb.define_metric("probe/epoch")
    wandb.define_metric("probe/*", step_metric="probe/epoch")
    print(f"[wandb] run '{name}' (group={getattr(args,'wandb_group',None)}, arm={arm})")
    return _RUN


def log(d: Dict[str, Any], commit: bool = True) -> None:
    if _WANDB is None:
        return
    try:
        clean = {k: v for k, v in d.items()
                 if v is not None and not (isinstance(v, float) and math.isnan(v))}
        _WANDB.log(clean, commit=commit)
    except Exception as e:                                        # noqa: BLE001
        print(f"[wandb] log failed ({type(e).__name__}: {e}) -- continuing")


def finish() -> None:
    if _WANDB is None:
        return
    try:
        _WANDB.finish()
    except Exception:                                             # noqa: BLE001
        pass


def elapsed_hours() -> float:
    return 0.0 if _T0 is None else (time.time() - _T0) / 3600.0


# =============================================================================
# Model-health metrics
# =============================================================================
def model_stats(model: nn.Module, prefix: str) -> Dict[str, float]:
    """
    Gradient and weight norms, plus the grad/weight ratio.

    grad_to_weight = ||grad|| / ||weight|| over all trainable parameters; a
    very small value indicates little parameter movement, a very large one
    indicates instability.
    """
    out: Dict[str, float] = {}
    try:
        gsq = wsq = 0.0
        n_grad = 0
        for p in model.parameters():
            if p.requires_grad:
                wsq += float(p.detach().pow(2).sum())
                if p.grad is not None:
                    gsq += float(p.grad.detach().pow(2).sum())
                    n_grad += 1
        gnorm, wnorm = math.sqrt(gsq), math.sqrt(wsq)
        out[f"{prefix}/grad_norm"] = gnorm
        out[f"{prefix}/weight_norm"] = wnorm
        out[f"{prefix}/grad_to_weight"] = gnorm / max(wnorm, 1e-12)
        out[f"{prefix}/n_params_with_grad"] = n_grad
    except Exception:                                             # noqa: BLE001
        pass
    return out


def embedding_stats(emb: torch.Tensor, prefix: str) -> Dict[str, float]:
    """
    Representation-collapse diagnostics.

    `effective_rank` (exp of the entropy of normalised singular values)
    estimates how many dimensions the representation uses; a falling value
    indicates representation collapse. Also reports mean/std/absmax and the
    fraction of near-constant dimensions.
    """
    out: Dict[str, float] = {}
    try:
        x = emb.detach().reshape(-1, emb.shape[-1]).float()
        if x.shape[0] > 4096:
            x = x[torch.randperm(x.shape[0], device=x.device)[:4096]]
        out[f"{prefix}/emb_mean"] = float(x.mean())
        out[f"{prefix}/emb_std"] = float(x.std())
        out[f"{prefix}/emb_absmax"] = float(x.abs().max())
        xc = x - x.mean(0, keepdim=True)
        sv = torch.linalg.svdvals(xc.double())
        p = sv / sv.sum().clamp_min(1e-12)
        ent = -(p * (p + 1e-12).log()).sum()
        out[f"{prefix}/effective_rank"] = float(ent.exp())
        out[f"{prefix}/dim"] = int(x.shape[-1])
        # fraction of dims that are essentially dead
        out[f"{prefix}/dead_dim_frac"] = float((x.std(0) < 1e-4).float().mean())
    except Exception:                                             # noqa: BLE001
        pass
    return out


# =============================================================================
# Periodic downstream probe
# =============================================================================
@torch.no_grad()
def _extract(model, dataset, device, batch_size: int, num_mice: int):
    """
    Extract embeddings and put them in the layout build_embedding_matrix wants.

    extract_fused_embeddings returns NUMPY arrays of shape
    (total_animals, W, D) where row n is sample (n // num_mice), animal
    (n % num_mice). build_embedding_matrix expects a TORCH tensor of shape
    (n_samples, W, D) indexed by sample_idx, so rows are reshaped to
    (n_samples, num_mice, W, D) and averaged over animals (a scene-level
    readout for scene-level labels).
    """
    from trainer.social_trainer import extract_fused_embeddings
    ind, soc, fused = extract_fused_embeddings(
        model, dataset, device, batch_size=batch_size
    )[:3]

    def _to_sample_major(a):
        t = torch.as_tensor(np.asarray(a))
        n_rows, W, D = t.shape
        if n_rows % num_mice != 0:
            raise ValueError(
                f"extracted {n_rows} rows, not divisible by num_mice={num_mice}")
        return t.reshape(n_rows // num_mice, num_mice, W, D).mean(dim=1)

    return {"ind": _to_sample_major(ind),
            "soc": _to_sample_major(soc),
            "ind+soc": _to_sample_major(fused)}


def _fit_probe(Xtr, ytr, Xte, yte, n_classes: int, device, epochs: int,
               lr: float = 1e-3, balanced: bool = True):
    """
    Small MLP probe. Class-balanced cross-entropy by default, so imbalanced
    label distributions do not reduce it to a majority-class predictor.
    """
    from sklearn.metrics import f1_score

    # Labels may arrive as (N_entries, n_labels) one-hot floats; convert to
    # 1-D class indices.
    ytr = np.asarray(ytr)
    yte = np.asarray(yte)
    if ytr.ndim > 1:
        ytr = ytr.argmax(-1)
    if yte.ndim > 1:
        yte = yte.argmax(-1)

    Xtr_t = torch.as_tensor(Xtr, dtype=torch.float32, device=device)
    ytr_t = torch.as_tensor(ytr, dtype=torch.long, device=device)
    Xte_t = torch.as_tensor(Xte, dtype=torch.float32, device=device)

    mu, sd = Xtr_t.mean(0, keepdim=True), Xtr_t.std(0, keepdim=True).clamp_min(1e-6)
    Xtr_t, Xte_t = (Xtr_t - mu) / sd, (Xte_t - mu) / sd

    clf = nn.Sequential(
        nn.Linear(Xtr_t.shape[1], 256), nn.ReLU(),
        nn.Linear(256, n_classes),
    ).to(device)
    opt = torch.optim.AdamW(clf.parameters(), lr=lr, weight_decay=1e-4)

    if balanced:
        cnt = torch.bincount(ytr_t, minlength=n_classes).float().clamp_min(1)
        w = (cnt.sum() / (n_classes * cnt)).to(device)
    else:
        w = None
    crit = nn.CrossEntropyLoss(weight=w)

    bs = 4096
    for _ in range(epochs):
        clf.train()
        perm = torch.randperm(Xtr_t.shape[0], device=device)
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            crit(clf(Xtr_t[idx]), ytr_t[idx]).backward()
            opt.step()

    clf.eval()
    with torch.no_grad():
        pred = clf(Xte_t).argmax(1).cpu().numpy()
    macro = f1_score(yte, pred, average="macro", zero_division=0)
    per_class = f1_score(yte, pred, average=None, labels=list(range(n_classes)),
                         zero_division=0)
    return float(macro), per_class, int(len(np.unique(pred)))


def downstream_probe(
    social_model,
    device,
    probe_data: Dict[str, Any],
    configs: Sequence[str],
    epochs: int,
    epoch_tag: int,
    label_names: Optional[List[str]] = None,
    batch_size: int = 8,
) -> Dict[str, float]:
    """
    Run a quick probe on the CURRENT social encoder and log it.

    probe_data must supply prebuilt train/test MultiAnimalDataset objects plus
    the (meta, entries, labels) needed to align window embeddings to labels.
    Returns the flat metric dict that was logged (also useful for stdout).
    """
    out: Dict[str, float] = {"downstream/epoch": epoch_tag}
    try:
        # Imported inside the try so an import failure degrades to a warning.
        from mice_pipeline import build_embedding_matrix
        was_training = social_model.training
        social_model.eval()
        nm = probe_data["num_mice"]
        tr = _extract(social_model, probe_data["train_ds"], device, batch_size, nm)
        te = _extract(social_model, probe_data["test_ds"], device, batch_size, nm)

        n_classes = probe_data["n_classes"]
        for cfg in configs:
            key = cfg.replace("_cat", "").replace("_mean", "")
            key = key if key in tr else "ind+soc"
            Xtr, keep_tr = build_embedding_matrix(
                tr[key], probe_data["train_meta"], probe_data["train_entries"])
            Xte, keep_te = build_embedding_matrix(
                te[key], probe_data["test_meta"], probe_data["test_entries"])
            ytr = probe_data["train_labels"][keep_tr] if keep_tr is not None else probe_data["train_labels"]
            yte = probe_data["test_labels"][keep_te] if keep_te is not None else probe_data["test_labels"]

            macro, per_class, n_pred = _fit_probe(
                Xtr, ytr, Xte, yte, n_classes, device, epochs)
            out[f"downstream/{cfg}/macro_f1"] = macro * 100
            out[f"downstream/{cfg}/classes_predicted"] = n_pred
            for i, v in enumerate(per_class):
                nm = label_names[i] if label_names and i < len(label_names) else f"c{i}"
                out[f"downstream/{cfg}/f1_{nm}"] = float(v) * 100

        if was_training:
            social_model.train()
        log(out)
        pretty = "  ".join(
            f"{c}={out.get(f'downstream/{c}/macro_f1', float('nan')):.2f}" for c in configs)
        print(f"  [probe @ social epoch {epoch_tag}] {pretty}")
    except Exception as e:                                        # noqa: BLE001
        import traceback
        print(f"[probe] FAILED ({type(e).__name__}: {e}) -- training continues")
        traceback.print_exc()
    return out
