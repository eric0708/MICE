#!/usr/bin/env python3
"""
evaluate.py

Per-dataset downstream evaluation of models pre-trained on the multi-dataset
universal keypoint space (N_MAX=4, K_MAX=12, flat_dim=96).

Loads one CalMS21-format dataset, aligns it to the universal keypoint space,
extracts embeddings from each pre-trained model, trains a downstream MLP, and
reports macro-F1 + per-class F1.

Models supported:
  progressive, multiscale,
  social (ind_mean, ind_cat, soc_mean, soc_cat, ind+soc_mean, ind+soc_cat)

The baselines compared in the paper (BAMS, T-BERT, hBehaveMAE, PointNet) are
not part of this release.

Usage:
    python evaluate.py \\
        --dataset calms21 \\
        --train-json data/calms21_task1_train.json \\
        --test-json  data/calms21_task1_test.json  \\
        --progressive-ckpt runs/multi/progressive.pt \\
        --multiscale-ckpt  runs/multi/multiscale.pt  \\
        --social-ind-ckpt  runs/multi/social_ind.pt  \\
        --social-ckpt      runs/multi/social.pt      \\
        --out-dir          results/downstream_multi/
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))

# Multi-dataset utilities
from dataset.multi_dataset_loader import (
    N_MAX, K_MAX, load_calms21_json_spec, pad_keypoints_to_universal,
)

# Model imports
from model.progressive_attention_model import ProgressiveMultiScaleModel
from model.multiscale_model import MultiScaleMouseFoundationModel
from model.social_encoder import MultiAnimalFoundationModel
from trainer.social_trainer import extract_ind_soc_base, fuse_embeddings
from mice_pipeline import build_classifier

# ── Universal space constants ──────────────────────────────────────────────────
_N_MAX    = N_MAX            # 4
_K_MAX    = K_MAX            # 12
_TOTAL_KP = _N_MAX * _K_MAX  # 48
_FLAT_DIM = _TOTAL_KP * 2    # 96


# ─── Data loading ──────────────────────────────────────────────────────────────



def _concat_free(chunks):
    """np.concatenate that releases each chunk as it is copied.

    Peak memory is "output plus one chunk" rather than "output plus all
    inputs". Output is identical to np.concatenate.
    """
    if not chunks:
        return np.empty((0,))
    n = sum(c.shape[0] for c in chunks)
    out = np.empty((n,) + chunks[0].shape[1:], dtype=chunks[0].dtype)
    off = 0
    for i in range(len(chunks)):
        c = chunks[i]
        out[off:off + c.shape[0]] = c
        off += c.shape[0]
        chunks[i] = None          # free as we go
    assert off == n
    return out


def _sliding_windows(
    kps_universal: np.ndarray,  # (T, N_MAX, K_MAX, 2)
    annot: np.ndarray,          # (T, n_labels)
    seq_len: int,
    window_size: int,
    window_stride: int,
    n_classes: int = 0,         # actual number of classes (0 = infer from annot)
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Slide a seq_len window over the sequence.

    Returns
    -------
    chunks : (N_chunks, seq_len, FLAT_DIM)   float32
    labels : (N_chunks,)                      int64 — majority-vote class index

    Handles two annotation formats:
      • Integer class indices stored as (T, 1): majority vote = most frequent index
      • One-hot / multi-label stored as (T, C): sum then argmax
    """
    T = kps_universal.shape[0]
    flat = kps_universal.reshape(T, _FLAT_DIM)
    if annot.ndim == 1:
        annot = annot[:, None]
    n_ann_cols = annot.shape[1]
    if n_classes <= 0:
        n_classes = n_ann_cols

    # Detect format: integer indices if single column but multiple classes
    _is_int_indices = (n_ann_cols == 1 and n_classes > 1)

    chunks, labels = [], []
    for start in range(0, T - seq_len + 1, window_stride):
        end = start + seq_len
        chunk = flat[start:end]  # (seq_len, 96)

        # Majority vote over a centered sub-window of width window_size
        center_s = start + (seq_len - window_size) // 2
        center_s = max(start, min(center_s, end - window_size))
        center_e = center_s + window_size
        ann = annot[center_s:center_e]  # (window_size, n_ann_cols)

        if _is_int_indices:
            # ann[:, 0] contains integer class indices — proper majority vote
            lbl = int(np.bincount(ann[:, 0].astype(int), minlength=n_classes).argmax())
        elif n_ann_cols > 1:
            # One-hot or multi-label — sum columns then argmax
            lbl = int(ann.sum(axis=0).argmax())
        else:
            # Binary single-column
            lbl = int(ann.mean() > 0.5)

        chunks.append(chunk)
        labels.append(lbl)

    if not chunks:
        return (np.zeros((0, seq_len, _FLAT_DIM), dtype=np.float32),
                np.zeros(0, dtype=np.int64))

    return (np.stack(chunks).astype(np.float32),
            np.array(labels, dtype=np.int64))


def load_dataset(
    json_path: Path,
    dataset_name: str,
    seq_len: int,
    window_size: int,
    window_stride: int,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Load a CalMS21-format JSON, pad keypoints to the universal (N_MAX, K_MAX)
    space, and slice into sliding windows.

    Returns
    -------
    chunks     : (N, seq_len, 96)   flat universal keypoints
    labels     : (N,)               majority-vote class index per window
    label_names: list of class name strings
    """
    seqs, spec = load_calms21_json_spec(json_path, dataset_name)
    print(f"  {len(seqs)} sequences  |  {spec}")

    all_chunks, all_labels = [], []
    for seq_data in seqs.values():
        kps_raw = seq_data["kps"].astype(np.float32)   # (T, n_mice, n_kp, 2)
        annot   = seq_data["annot"].astype(np.float32)  # (T, n_labels)

        kps_uni = pad_keypoints_to_universal(kps_raw, spec)  # (T, N_MAX, K_MAX, 2)
        ch, lb  = _sliding_windows(kps_uni, annot, seq_len, window_size, window_stride,
                                   n_classes=len(spec.label_names))
        all_chunks.append(ch)
        all_labels.append(lb)

    if not all_chunks:
        return (np.zeros((0, seq_len, _FLAT_DIM), dtype=np.float32),
                np.zeros(0, dtype=np.int64),
                spec.label_names)

    y = np.concatenate(all_labels, axis=0)
    counts = np.bincount(y, minlength=len(spec.label_names))
    dist   = {spec.label_names[i]: int(counts[i]) for i in range(len(spec.label_names))}
    print(f"  label distribution: {dist}")
    return (np.concatenate(all_chunks, axis=0), y, spec.label_names)


# ─── State-dict helpers ────────────────────────────────────────────────────────

def _open_ckpt(path: Path, device):
    """Load checkpoint; return (state_dict, full_ckpt_dict)."""
    raw = torch.load(path, map_location=device, weights_only=False)
    if isinstance(raw, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if key in raw:
                return raw[key], raw
        return raw, raw
    return raw, {}


# Heads that are discarded after pretraining or legitimately resized; a
# mismatch here is expected. Any other tensor failing to load means the model
# architecture does not match the checkpoint and the model is partly random.
_BENIGN_LOAD_PREFIX = ("reconstruction_head.", "hoa_head.", "contrastive_head.",
                       "kp_recon_head.", "feature_hoa_head.", "kp_dist_head.",
                       "vel_hoa_head.", "diff_head.")


def _load_filtered(model: nn.Module, sd: dict, label: str = ""):
    """Non-strict load of every tensor whose name and shape match.

    Reports keys that are unknown to the model, shape-mismatched, or missing
    from the checkpoint. If any non-head tensor (outside _BENIGN_LOAD_PREFIX)
    fails to load, prints a `PARTIAL-LOAD-WARNING` line; with the environment
    variable MICE_STRICT_LOAD=1 this becomes a RuntimeError. Returns a summary
    dict (loaded / unknown / mismatch / missing / serious).
    """
    import os as _os
    own   = model.state_dict()
    ok    = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
    unk   = [k for k in sd if k not in own]
    mis   = [k for k in sd if k in own and own[k].shape != sd[k].shape]
    missing = [k for k in own if k not in sd]
    serious = [k for k in mis + missing if not k.startswith(_BENIGN_LOAD_PREFIX)]
    tag = f" {label}" if label else ""
    if unk or mis or missing:
        parts = []
        if unk:     parts.append(f"{len(unk)} unknown")
        if mis:     parts.append(f"{len(mis)} shape-mismatch")
        if missing: parts.append(f"{len(missing)} missing-from-ckpt")
        print(f"    [load]{tag} skipped {len(unk) + len(mis)} keys, "
              f"{len(missing)} absent ({', '.join(parts)})")
        for k in mis[:3]:
            print(f"      {k}: ckpt={tuple(sd[k].shape)} model={tuple(own[k].shape)}")
        for k in missing[:3]:
            print(f"      {k}: absent from checkpoint")
    if serious:
        msg = (f"[load]{tag} PARTIAL-LOAD-WARNING serious={len(serious)} "
               f"non-head tensors did not load: {serious[:6]}"
               f"{' ...' if len(serious) > 6 else ''} -- the model is PARTLY "
               f"RANDOM. Usually means the architecture was rebuilt from "
               f"defaults because the checkpoint has no 'args'.")
        print(f"    {msg}", flush=True)
        if _os.environ.get("MICE_STRICT_LOAD") == "1":
            raise RuntimeError(msg)
    else:
        print(f"    [load]{tag} OK: all {len(own) - len(missing)} non-head "
              f"tensors loaded", flush=True)
    model.load_state_dict(ok, strict=False)
    return {"loaded": len(ok), "unknown": len(unk), "mismatch": len(mis),
            "missing": len(missing), "serious": serious}


def _infer_multiscale_arch(sd: dict, defaults: dict) -> dict:
    """Infer MultiScaleMouseFoundationModel dims from checkpoint weight shapes."""
    arch = dict(defaults)
    # hidden_dim from backbone stage norm
    for s in range(10):
        k = f"backbone_stages.{s}.shared_layer.norm1.weight"
        if k in sd:
            arch["hidden_dim"] = int(sd[k].shape[0])
            break
    # token_dim from pre_backbone_proj (hidden_dim, token_dim)
    if "pre_backbone_proj.weight" in sd:
        arch["token_dim"] = int(sd["pre_backbone_proj.weight"].shape[1])
    # num_stages
    n_stages = sum(1 for k in sd if k.startswith("backbone_stages.") and k.endswith(".final_norm.weight"))
    if n_stages > 0:
        arch["num_stages"] = n_stages
    # hoa_bins from hoa_heads.0.proj.weight shape (action_feats * hoa_bins, hidden_dim)
    # We know action_feats = num_keypoints*2 when hoa_from="keypoints"
    if "hoa_heads.0.proj.weight" in sd:
        out_dim = int(sd["hoa_heads.0.proj.weight"].shape[0])
        action_feats = _TOTAL_KP * 2  # 96
        if out_dim % action_feats == 0:
            arch["hoa_bins"] = out_dim // action_feats
    return arch


# ─── Embedding extractors ──────────────────────────────────────────────────────

def _window_schedule_from_ckpt(saved: dict, seq_len: int, ws: int, wst: int):
    """
    Recover the attention-window schedule the encoder was TRAINED with.

    train_mice.py trains with linear_window_schedule=True: a per-layer
    attention window growing from --local-window to the token count, e.g.
    [3, 9, 13, ..., 63] over 12 layers. The schedule and the causal flag do not
    change weight shapes, so they are read from the checkpoint's saved args
    rather than inferred from the weights.

    Returns (linear, local_window, global_window, causal).
    """
    # The patcher pads and centres, so W = ceil(seq_len / stride).
    W_tokens = -(-seq_len // wst)
    linear = saved.get("linear_window_schedule", True)
    if "no_window_schedule" in saved:          # newer flag takes precedence
        linear = not saved["no_window_schedule"]
    local = saved.get("local_window", 3)
    glob = saved.get("global_window", -1)
    if glob is None or glob <= 0:
        glob = W_tokens
    causal = bool(saved.get("causal_attention", False))
    return bool(linear), int(local), int(glob), causal


def extract_progressive(
    chunks: np.ndarray,   # (N, seq_len, 96)
    ckpt: Path,
    seq_len: int,
    batch_size: int,
    device: torch.device,
    args,
) -> np.ndarray:
    sd, raw = _open_ckpt(ckpt, device)
    saved = raw.get("args", {}) if isinstance(raw, dict) else {}

    hidden_dim       = saved.get("hidden_dim",       args.hidden_dim)
    token_dim        = saved.get("token_dim",        args.token_dim)
    num_stages       = saved.get("num_stages",       args.num_stages)
    layers_per_stage = saved.get("layers_per_stage", args.layers_per_stage)
    albert_heads     = saved.get("albert_heads",     args.albert_heads)
    hoa_bins         = saved.get("hoa_bins",         args.hoa_bins)
    ckpt_ws          = saved.get("window_size",      3)
    ckpt_wst         = saved.get("window_stride",    1)
    ckpt_linear, ckpt_local, ckpt_global, ckpt_causal = _window_schedule_from_ckpt(
        saved, seq_len, ckpt_ws, ckpt_wst)

    model = ProgressiveMultiScaleModel(
        seq_len=seq_len, num_keypoints=_TOTAL_KP,
        window_size=ckpt_ws, window_stride=ckpt_wst,
        hidden_dim=hidden_dim, token_dim=token_dim,
        num_stages=num_stages, layers_per_stage=layers_per_stage,
        albert_heads=albert_heads,
        linear_window_schedule=ckpt_linear,
        local_window=ckpt_local, global_window=ckpt_global,
        causal=ckpt_causal,
        hoa_bins=hoa_bins,
    ).to(device)
    _load_filtered(model, sd)
    model.eval()

    N = len(chunks)
    kps = torch.from_numpy(chunks.reshape(N, seq_len, _TOTAL_KP, 2))
    all_embs = []
    with torch.no_grad():
        for i in range(0, N, batch_size):
            out = model(kps[i:i + batch_size].to(device))["concat_embeddings"]
            all_embs.append(out.mean(dim=1).cpu().numpy())
    return _concat_free(all_embs)


def extract_multiscale(
    chunks: np.ndarray,
    ckpt: Path,
    seq_len: int,
    batch_size: int,
    device: torch.device,
    args,
) -> np.ndarray:
    sd, raw = _open_ckpt(ckpt, device)
    saved = raw.get("args", {}) if isinstance(raw, dict) else {}

    # Prefer saved args → infer from shapes → fall back to CLI defaults
    ms_defaults = dict(
        hidden_dim   = saved.get("hidden_dim",   args.multiscale_hidden_dim),
        token_dim    = saved.get("token_dim",    args.multiscale_token_dim),
        albert_heads = saved.get("albert_heads", 8),
        hoa_bins     = saved.get("hoa_bins",     args.hoa_bins),
        num_stages   = saved.get("num_stages",   3),
    )
    ms_arch = _infer_multiscale_arch(sd, ms_defaults)
    hidden_dim   = ms_arch["hidden_dim"]
    token_dim    = ms_arch["token_dim"]
    albert_heads = ms_arch["albert_heads"]
    hoa_bins     = ms_arch["hoa_bins"]
    ckpt_ws      = saved.get("window_size",   3)
    ckpt_wst     = saved.get("window_stride", 1)

    model = MultiScaleMouseFoundationModel(
        seq_len=seq_len, num_keypoints=_TOTAL_KP,
        window_size=ckpt_ws, window_stride=ckpt_wst,
        hidden_dim=hidden_dim, token_dim=token_dim,
        output_dim=hidden_dim,
        albert_heads=albert_heads,
        use_features=True, num_features=_FLAT_DIM,
        hoa_from="keypoints",
        hoa_bins=hoa_bins,
        hoa_horizons=[1, 4, 32], hoa_layers=[4, 8, 12],
        hoa_directions=["centered", "centered", "global"],
    ).to(device)
    _load_filtered(model, sd)
    model.eval()

    N = len(chunks)
    kps = chunks.reshape(N, seq_len, _TOTAL_KP, 2).astype(np.float32)
    vel = np.zeros_like(chunks)
    vel[:, 1:] = chunks[:, 1:] - chunks[:, :-1]

    kps_t = torch.from_numpy(kps)
    vel_t = torch.from_numpy(vel.astype(np.float32))
    all_embs = []
    with torch.no_grad():
        for i in range(0, N, batch_size):
            out    = model(kps_t[i:i + batch_size].to(device),
                           features=vel_t[i:i + batch_size].to(device))
            states = out["all_hidden_states"]
            L      = len(states)
            ss     = max(1, (L - 1) // 3)
            emb    = torch.cat([states[min(j, L - 1)] for j in [ss, ss * 2, L - 1]], dim=-1)
            all_embs.append(emb.mean(dim=1).cpu().numpy())
    return _concat_free(all_embs)


def extract_social(
    chunks: np.ndarray,
    ind_ckpt: Path,
    soc_ckpt: Optional[Path],
    emb_types: List[str],
    seq_len: int,
    batch_size: int,
    device: torch.device,
    args,
    build_only: bool = False,
) -> Dict[str, np.ndarray]:
    """
    Extract all requested social embedding variants in one forward pass.

    Each variant in emb_types is one of:
        ind_mean, ind_cat, soc_mean, soc_cat, ind+soc_mean, ind+soc_cat

    Returns
    -------
    dict: {f"social_{et}": (N, D_out)}
    """
    # Read architecture from individual encoder checkpoint
    _, raw_ind  = _open_ckpt(ind_ckpt, device)
    saved_ind   = raw_ind.get("args", {}) if isinstance(raw_ind, dict) else {}

    hidden_dim       = saved_ind.get("hidden_dim",       args.hidden_dim)
    token_dim        = saved_ind.get("token_dim",        args.token_dim)
    num_stages       = saved_ind.get("num_stages",       args.num_stages)
    layers_per_stage = saved_ind.get("layers_per_stage", args.layers_per_stage)
    albert_heads     = saved_ind.get("albert_heads",     args.albert_heads)
    hoa_bins         = saved_ind.get("hoa_bins",         args.hoa_bins)
    ckpt_ws          = saved_ind.get("window_size",      3)
    ckpt_wst         = saved_ind.get("window_stride",    1)
    concat_dim       = hidden_dim * num_stages

    ckpt_linear, ckpt_local, ckpt_global, ckpt_causal = _window_schedule_from_ckpt(
        saved_ind, seq_len, ckpt_ws, ckpt_wst)
    print(f"    [social] attention from ckpt: linear={ckpt_linear} "
          f"local={ckpt_local} global={ckpt_global} "
          f"causal={'YES (past-only)' if ckpt_causal else 'no'}")

    saved_soc = {}
    if soc_ckpt is not None:
        _, raw_soc = _open_ckpt(soc_ckpt, device)
        saved_soc  = raw_soc.get("args", {}) if isinstance(raw_soc, dict) else {}
    num_latents       = saved_soc.get("num_latents",       args.num_latents)
    num_social_layers = saved_soc.get("num_social_layers", args.num_social_layers)

    # Build model — individual encoder processes per-mouse keypoints (K_MAX per mouse)
    individual_encoder = ProgressiveMultiScaleModel(
        seq_len=seq_len, num_keypoints=_K_MAX,
        window_size=ckpt_ws, window_stride=ckpt_wst,
        hidden_dim=hidden_dim, token_dim=token_dim,
        num_stages=num_stages, layers_per_stage=layers_per_stage,
        albert_heads=albert_heads,
        linear_window_schedule=ckpt_linear,
        local_window=ckpt_local, global_window=ckpt_global,
        causal=ckpt_causal,
        hoa_bins=hoa_bins,
    )
    social_model = MultiAnimalFoundationModel(
        individual_encoder=individual_encoder,
        d_ind=concat_dim,
        d_model=concat_dim,
        num_latents=num_latents,
        num_social_layers=num_social_layers,
        num_keypoints=_K_MAX,
        hoa_bins=hoa_bins,
        window_size=ckpt_ws,
        window_stride=ckpt_wst,
        freeze_individual=True,
        causal=ckpt_causal,
        # Must match the checkpoint's architecture (--social-mode, --no-kp-fusion).
        social_mode=getattr(args, "social_mode", "perceiver"),
        fuse_keypoints=not getattr(args, "no_kp_fusion", False),
    ).to(device)

    # Load weights
    ind_sd, _ = _open_ckpt(ind_ckpt, device)
    _load_filtered(social_model.individual_encoder, ind_sd)

    if soc_ckpt is not None:
        soc_sd, raw_soc_full = _open_ckpt(soc_ckpt, device)
        if isinstance(raw_soc_full, dict) and "social_encoder_state_dict" in raw_soc_full:
            _load_filtered(social_model.social_encoder,
                           raw_soc_full["social_encoder_state_dict"])
            if "input_proj_state_dict" in raw_soc_full:
                _load_filtered(social_model.input_proj,
                               raw_soc_full["input_proj_state_dict"])
        else:
            _load_filtered(social_model, soc_sd)

    social_model.eval()

    # Construction-only path: build_only=True returns the assembled, loaded
    # social model (architecture read from the checkpoint args) instead of
    # embeddings.
    if build_only:
        return social_model

    # chunks: (N, seq_len, 96) — extract_ind_soc_base expects (N, T, N_MAX*K_MAX*2)
    ind_base, soc_base = extract_ind_soc_base(
        social_model, chunks, _N_MAX, _K_MAX, device, batch_size=batch_size,
    )

    results: Dict[str, np.ndarray] = {}
    for et in emb_types:
        fused = fuse_embeddings(ind_base, soc_base, et)  # (N, W, D_out)
        emb   = fused.mean(dim=1) if torch.is_tensor(fused) else fused.mean(axis=1)
        if torch.is_tensor(emb):
            emb = emb.cpu().numpy()
        results[f"social_{et}"] = emb
    return results


# ─── Downstream MLP training + evaluation ─────────────────────────────────────

def train_and_eval(
    x_train: np.ndarray,   # (N_tr, D)
    y_train: np.ndarray,   # (N_tr,) int class indices
    x_test:  np.ndarray,   # (N_te, D)
    y_test:  np.ndarray,   # (N_te,) int class indices
    n_classes: int,
    label_names: List[str],
    args,
    device: torch.device,
) -> Dict[str, float]:
    """Train an MLP probe and return macro-F1 + per-class F1."""
    mlp_hidden = [args.mlp_hidden] * args.mlp_layers
    clf = build_classifier(x_train.shape[1], n_classes, "mlp", mlp_hidden, "legacy").to(device)
    opt = torch.optim.Adam(clf.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # Optional inverse-frequency class weighting (--class-weight balanced).
    cls_w = None
    if getattr(args, "class_weight", "none") == "balanced":
        counts = np.bincount(y_train, minlength=n_classes).astype(np.float64)
        inv = np.divide(len(y_train), (n_classes * np.maximum(counts, 1)))
        inv[counts == 0] = 0.0
        cls_w = torch.tensor(inv, dtype=torch.float32, device=device)
        print(f"  [probe] balanced class weights: "
              + ", ".join(f"{label_names[i]}={inv[i]:.2f}" for i in range(n_classes)))

    ds_tr  = TensorDataset(torch.from_numpy(x_train).float(),
                           torch.from_numpy(y_train).long())
    loader = DataLoader(ds_tr, batch_size=args.clf_batch_size, shuffle=True, drop_last=False)

    clf.train()
    for _ in range(args.clf_epochs):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = F.cross_entropy(clf(xb), yb, weight=cls_w)
            opt.zero_grad()
            loss.backward()
            opt.step()

    clf.eval()
    test_loader = DataLoader(TensorDataset(torch.from_numpy(x_test).float()),
                             batch_size=args.clf_batch_size, shuffle=False)
    all_logits = []
    with torch.no_grad():
        for (xb,) in test_loader:
            all_logits.append(clf(xb.to(device)).cpu().numpy())
    logits_np = np.concatenate(all_logits, axis=0)
    preds = logits_np.argmax(axis=1)

    all_labels = list(range(n_classes))
    macro_f1  = float(f1_score(y_test, preds, average="macro",
                               labels=all_labels, zero_division=0))
    per_class = f1_score(y_test, preds, average=None,
                         labels=all_labels, zero_division=0).tolist()

    metrics = {"macro_f1": macro_f1}
    for i, name in enumerate(label_names):
        metrics[f"f1_{name}"] = float(per_class[i]) if i < len(per_class) else 0.0
    return metrics


# ─── CLI ──────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Downstream eval for multi-dataset pre-trained models")

    # Dataset
    p.add_argument("--dataset",    required=True,
                   help="Dataset name (calms21 | crim13 | mabe_json | mouse_lockbox …)")
    p.add_argument("--train-json", required=True, type=Path)
    p.add_argument("--test-json",  required=True, type=Path)

    # Windowing
    p.add_argument("--seq-len",       type=int, default=64)
    p.add_argument("--window-size",   type=int, default=20)
    p.add_argument("--window-stride", type=int, default=5)

    # Model checkpoints
    p.add_argument("--progressive-ckpt", type=Path, default=None)
    p.add_argument("--multiscale-ckpt",  type=Path, default=None)
    p.add_argument("--social-ind-ckpt",  type=Path, default=None,
                   help="Individual encoder checkpoint for social model")
    p.add_argument("--class-weight", choices=["none", "balanced"], default="none",
                   help="'balanced' applies inverse-frequency class weights to the "
                        "probe's cross-entropy loss; 'none' (default) is unweighted.")
    p.add_argument("--social-mode", choices=["perceiver", "nton", "solo"],
                   default="perceiver",
                   help="Social encoder variant the checkpoint was trained with. "
                        "Must match the checkpoint, otherwise its weights do not load.")
    p.add_argument("--no-kp-fusion", action="store_true",
                   help="Set if the checkpoint was trained with --no-kp-fusion "
                        "(input_proj has a different input width).")
    p.add_argument("--social-ckpt",      type=Path, default=None,
                   help="Social encoder checkpoint (optional; ind-only if omitted)")

    # Progressive / Social individual encoder arch defaults
    p.add_argument("--hidden-dim",       type=int, default=32)
    p.add_argument("--token-dim",        type=int, default=48)
    p.add_argument("--num-stages",       type=int, default=3)
    p.add_argument("--layers-per-stage", type=int, default=4)
    p.add_argument("--albert-heads",     type=int, default=8)
    p.add_argument("--local-window",     type=int, default=3)
    p.add_argument("--global-window",    type=int, default=-1)
    p.add_argument("--hoa-bins",         type=int, default=32)

    # Multiscale arch defaults
    p.add_argument("--multiscale-hidden-dim", type=int, default=64)
    p.add_argument("--multiscale-token-dim",  type=int, default=64)

    # Social arch defaults
    p.add_argument("--num-latents",       type=int, default=16)
    p.add_argument("--num-social-layers", type=int, default=2)

    # Downstream classifier
    p.add_argument("--clf-epochs",     type=int,   default=100)
    p.add_argument("--clf-batch-size", type=int,   default=128)
    p.add_argument("--mlp-hidden",     type=int,   default=256)
    p.add_argument("--mlp-layers",     type=int,   default=2)
    p.add_argument("--lr",             type=float, default=1e-3)
    p.add_argument("--weight-decay",   type=float, default=1e-4)

    # Misc
    p.add_argument("--max-train-windows", type=int, default=0,
                   help="cap training windows (0 = all); random subsample with a "
                        "fixed seed")
    p.add_argument("--max-test-windows", type=int, default=0,
                   help="cap test windows (0 = all)")
    p.add_argument("--batch-size", type=int, default=64,
                   help="Batch size for embedding extraction")
    p.add_argument("--out-dir", type=Path,
                   default=Path("eval_results"))
    p.add_argument("--device", type=str,
                   default="cuda" if torch.cuda.is_available() else "cpu")

    return p.parse_args()


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    args   = parse_args()
    device = torch.device(args.device)
    out_dir = args.out_dir / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*70}")
    print(f"  Dataset : {args.dataset}")
    print(f"  Space   : N_MAX={_N_MAX}, K_MAX={_K_MAX}, flat_dim={_FLAT_DIM}")
    print(f"  Device  : {device}")
    print(f"{'='*70}\n")

    # ── Load data ──────────────────────────────────────────────────────────────
    print("Loading train split ...")
    x_train, y_train, label_names = load_dataset(
        args.train_json, args.dataset,
        args.seq_len, args.window_size, args.window_stride,
    )
    print(f"  x_train={x_train.shape}  y_train={y_train.shape}  labels={label_names}")

    print("\nLoading test split ...")
    x_test, y_test, _ = load_dataset(
        args.test_json, args.dataset,
        args.seq_len, args.window_size, args.window_stride,
    )
    print(f"  x_test={x_test.shape}  y_test={y_test.shape}")

    # Optional window cap to bound memory: a fixed-seed random subsample of
    # train / test windows, identical for every model evaluated in this run.
    if args.max_train_windows and len(x_train) > args.max_train_windows:
        r = np.random.default_rng(0)
        idx = np.sort(r.choice(len(x_train), args.max_train_windows, replace=False))
        x_train, y_train = x_train[idx], y_train[idx]
        print(f"  [cap] x_train -> {x_train.shape} (seed 0, --max-train-windows)")
    if args.max_test_windows and len(x_test) > args.max_test_windows:
        r = np.random.default_rng(1)
        idx = np.sort(r.choice(len(x_test), args.max_test_windows, replace=False))
        x_test, y_test = x_test[idx], y_test[idx]
        print(f"  [cap] x_test  -> {x_test.shape} (seed 1, --max-test-windows)")

    n_classes = len(label_names)
    all_results: Dict[str, Dict] = {}

    def _run(name: str, x_tr: np.ndarray, x_te: np.ndarray):
        # Diagnostic stats — flag collapsed/degenerate embeddings.
        std_global = float(x_tr.std())
        std_per_class = [float(x_tr[y_train == c].std()) for c in range(n_classes)
                         if (y_train == c).any()]
        std_between = float(np.linalg.norm(
            np.stack([x_tr[y_train == c].mean(0) for c in range(n_classes) if (y_train == c).any()]).std(0)
        ))
        print(f"  [{name}] emb_dim={x_tr.shape[1]}  train={len(x_tr)}  test={len(x_te)}  "
              f"std={std_global:.3e}  between-class-norm={std_between:.3e}")
        if std_global < 1e-6 or std_between < 1e-6:
            print(f"  [{name}] WARNING: embeddings appear collapsed (≈constant). "
                  f"Check ckpt arch / loaded keys.")
        m = train_and_eval(x_tr, y_train, x_te, y_test,
                           n_classes, label_names, args, device)
        all_results[name] = m
        per = "  ".join(f"{k}={v:.3f}" for k, v in m.items() if k.startswith("f1_"))
        print(f"  [{name}] macro_F1={m['macro_f1']:.4f}  {per}")

    # ── Progressive ───────────────────────────────────────────────────────────
    if args.progressive_ckpt:
        print(f"\n[progressive] extracting ...")
        x_tr = extract_progressive(
            x_train, args.progressive_ckpt, args.seq_len, args.batch_size, device, args)
        x_te = extract_progressive(
            x_test,  args.progressive_ckpt, args.seq_len, args.batch_size, device, args)
        _run("progressive", x_tr, x_te)

    # ── Multiscale ────────────────────────────────────────────────────────────
    if args.multiscale_ckpt:
        print(f"\n[multiscale] extracting ...")
        x_tr = extract_multiscale(
            x_train, args.multiscale_ckpt, args.seq_len, args.batch_size, device, args)
        x_te = extract_multiscale(
            x_test,  args.multiscale_ckpt, args.seq_len, args.batch_size, device, args)
        _run("multiscale", x_tr, x_te)

    # ── Social (all 6 variants in one forward pass) ────────────────────────────
    if args.social_ind_ckpt:
        print(f"\n[social] extracting base embeddings ...")
        emb_types = ["ind_mean", "ind_cat", "soc_mean", "soc_cat",
                     "ind+soc_mean", "ind+soc_cat"]
        print("  train ...")
        tr_social = extract_social(
            x_train, args.social_ind_ckpt, args.social_ckpt,
            emb_types, args.seq_len, args.batch_size, device, args,
        )
        print("  test ...")
        te_social = extract_social(
            x_test, args.social_ind_ckpt, args.social_ckpt,
            emb_types, args.seq_len, args.batch_size, device, args,
        )
        for et in emb_types:
            key = f"social_{et}"
            _run(key, tr_social[key], te_social[key])

    # ── Summary ───────────────────────────────────────────────────────────────
    col_w = max(24, max((len(n) for n in all_results), default=0) + 2)
    header = f"  {'Model':<{col_w}}  macro_F1" + \
             "".join(f"  {f'f1_{n}':<10}" for n in label_names)
    print(f"\n\n{'='*70}")
    print(f"  Summary — Dataset: {args.dataset}")
    print(f"{'='*70}")
    print(header)
    print("  " + "-" * (len(header) - 2))
    for name in sorted(all_results):
        m   = all_results[name]
        per = "".join(f"  {m.get(f'f1_{n}', 0.0):10.4f}" for n in label_names)
        print(f"  {name:<{col_w}}  {m['macro_f1']:8.4f}{per}")

    # Save JSON
    out_json = out_dir / "results.json"
    with open(out_json, "w") as f:
        json.dump({
            "dataset":     args.dataset,
            "label_names": label_names,
            "results":     all_results,
        }, f, indent=2)
    print(f"\n  Saved → {out_json}\n")


if __name__ == "__main__":
    main()
