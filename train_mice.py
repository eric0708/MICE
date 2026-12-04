#!/usr/bin/env python3
"""
Multi-Animal Social Foundation Model Training Script

This script implements:
1. Individual encoder pretraining (stage 1)
2. Perceiver-style social encoder pretraining for a variable number of animals (stage 2)
3. Dynamic batching by animal count (no padding)
4. Downstream classifiers on individual, social and combined embeddings

Data loading helpers are imported from mice_pipeline.py.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

# Utilities from shared training pipeline
from mice_pipeline import (
    load_index,
    _build_ethzoom_entries,
    load_ethzoom_keypoints,
    build_loader,
    build_embedding_matrix,
    ProgressiveMultiScaleModel,
    sanitize_labels,
    build_classifier,
    predict_probabilities,
    threshold_predictions,
    interpolate_missing_keypoints,
)

# Model, dataset, trainer and visualization components
from model.social_encoder import MultiAnimalFoundationModel
from dataset.multi_dataset_loader import (
    add_multi_dataset_args, build_collection_from_args,
    MultiDatasetCollection, N_MAX as MD_N_MAX, K_MAX as MD_K_MAX,
)
from dataset.social_dataset import (
    MultiAnimalDataset, GroupByAnimalCountSampler, collate_same_n,
)
from utils.evaluation import (
    compute_f1_per_class,
)
from visualization.social_visualization import (
    generate_social_visualization_gif, save_social_comparison_image,
)
from trainer.social_trainer import (
    train_social_encoder_epoch, train_individual_encoder_epoch,
    validate_individual_encoder,
    extract_ind_soc_base, fuse_embeddings,
    train_fused_classifier, diagnose_hoa_features,
)

# load_splits and collect_split_ids are defined locally: they use lenient behavior
# (missing keys return [] rather than raising ValueError) unlike mice_pipeline.py.
def load_splits(split_file: Path) -> Dict[str, List[str]]:
    with open(split_file, "r") as f:
        data = json.load(f)
    splits = data.get("splits", data)
    if not isinstance(splits, dict):
        raise ValueError("Split file must contain a dict with train/val/test keys.")
    return {k: list(splits.get(k, [])) for k in ("train", "val", "test") if k in splits}

def collect_split_ids(splits: Dict[str, List[str]], split_name: str) -> List[str]:
    if split_name == "all":
        ids: List[str] = []
        for name in ("train", "val", "test"):
            ids.extend(splits.get(name, []))
        return ids
    if split_name not in splits:
        return []
    return splits[split_name]


# =============================================================================
# CalMS21 dataset support
# =============================================================================

_CALMS21_IMG_W = 1024.0
_CALMS21_IMG_H = 570.0
_CALMS21_LABEL_NAMES = ["attack", "investigation", "mount", "other"]
_CALMS21_NUM_MICE = 2
_CALMS21_NUM_KP   = 7   # nose, r_ear, l_ear, neck, r_body, l_body, tail_base


def load_calms21_raw(data_path: Path) -> Tuple[List[str], Dict, Dict]:
    """Load raw CalMS21 .npy file.

    Returns:
        seq_names  : sorted list of all 70 sequence names
        mouse_data : {'mouse_0': {seq: (T,7,2)}, 'mouse_1': {seq: (T,7,2)}}
        labels_data: {behavior: {'sequences': {seq: (T,) array}}}
    """
    data = np.load(data_path, allow_pickle=True).item()
    mouse_data  = data["mouse_data"]
    labels_data = data["labels"]
    seq_names = sorted(mouse_data["mouse_0"].keys())
    return seq_names, mouse_data, labels_data


def load_calms21_task1_json(
    json_path: Path,
    label_names: Optional[List[str]] = None,
) -> Tuple[List[str], Dict, Dict, List[str], Dict[str, int], Dict]:
    """Load a CalMS21-format JSON file (works for CalMS21, CRIM13 MABe, etc.).

    JSON structure:
        {"annotator-id_0": {seq_name: {"keypoints": [...], "annotations": [...], "metadata": {...}}}}

    keypoints layout: (T, M, xy, K)  →  transposed to (T, M, K, xy) internally.
    annotations[t]   = integer class index into the vocab stored in metadata.

    Parameters
    ----------
    json_path    : path to JSON file
    label_names  : explicit label list to use; if None, derived from JSON vocab

    Returns
    -------
    seq_names         : sorted list of sequence names
    mouse_data        : {'mouse_0': {seq: (T,K,2)}, ...} for all n_mice slots
    labels_data       : {behavior: {'sequences': {seq: (T,) float32 binary array}}}
    label_names       : list of behavior names in index order
    actual_n_mice_map : {seq_name: actual_n_mice} (non-zero-padded count)
    json_meta         : dict with 'n_mice', 'mutually_exclusive', 'vocab'
    """
    print(f"  Loading JSON: {json_path}  (this may take a minute for large files)")
    with open(json_path, "r") as f:
        data = json.load(f)

    annotator_data = data["annotator-id_0"]

    # Read vocab from the first sequence's metadata
    first_seq = next(iter(annotator_data.values()))
    vocab: Dict[str, int] = first_seq["metadata"]["vocab"]
    n_mice_global: int = first_seq["metadata"].get("n_mice", 2)
    mutually_exclusive: bool = first_seq["metadata"].get("mutually_exclusive", True)

    # Derive ordered label names from vocab if not provided
    if label_names is None:
        label_names = [name for name, _ in sorted(vocab.items(), key=lambda x: x[1])]

    label_to_idx = {beh: vocab[beh] for beh in label_names if beh in vocab}

    mouse_data:  Dict = {f"mouse_{m}": {} for m in range(n_mice_global)}
    labels_data: Dict = {beh: {"sequences": {}} for beh in label_names}
    actual_n_mice_map: Dict[str, int] = {}

    for seq_name, seq in annotator_data.items():
        kps = np.array(seq["keypoints"], dtype=np.float32)  # (T, M, xy, K)
        if kps.ndim == 4 and kps.shape[2] == 2:
            kps = kps.transpose(0, 1, 3, 2)   # (T, M, K, 2)

        # Detect actual number of mice (non-zero-padded slots)
        actual_n = sum(1 for m in range(n_mice_global) if kps[:, m].any())
        actual_n_mice_map[seq_name] = max(actual_n, 1)
        for m in range(n_mice_global):
            mouse_data[f"mouse_{m}"][seq_name] = kps[:, m]  # (T, K, 2)

        annots_raw = seq["annotations"]
        if mutually_exclusive:
            annots = np.array(annots_raw, dtype=np.int32)  # (T,)
            for beh, idx in label_to_idx.items():
                labels_data[beh]["sequences"][seq_name] = (annots == idx).astype(np.float32)
        else:
            # Multi-label: annots_raw is list of binary vectors, shape (T, n_labels_in_json)
            annots = np.array(annots_raw, dtype=np.int32)  # (T, n_labels)
            for beh, idx in label_to_idx.items():
                labels_data[beh]["sequences"][seq_name] = annots[:, idx].astype(np.float32)

    seq_names = sorted(annotator_data.keys())
    json_meta = {"n_mice": n_mice_global, "mutually_exclusive": mutually_exclusive, "vocab": vocab}
    return seq_names, mouse_data, labels_data, label_names, actual_n_mice_map, json_meta


def predict_probabilities_softmax(
    clf: "nn.Module", x: np.ndarray, batch_size: int, device: "torch.device"
) -> np.ndarray:
    """Like predict_probabilities but applies softmax — for mutually exclusive classes."""
    from torch.utils.data import TensorDataset, DataLoader
    dataset = TensorDataset(torch.from_numpy(x).float())
    loader  = DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False)
    outputs = []
    clf.eval()
    with torch.no_grad():
        for (xb,) in loader:
            logits = clf(xb.to(device))
            probs  = torch.softmax(logits, dim=-1).cpu().numpy()
            outputs.append(probs)
    return np.concatenate(outputs, axis=0) if outputs else np.zeros((0, 0), dtype=np.float32)


def argmax_to_onehot(probs: np.ndarray) -> np.ndarray:
    """Convert softmax probability matrix to one-hot predictions via argmax."""
    preds = np.zeros_like(probs, dtype=np.int64)
    preds[np.arange(len(probs)), probs.argmax(axis=1)] = 1
    return preds


def _build_calms21_split(
    seq_names: List[str],
    mouse_data: Dict,
    labels_data: Dict,
    seq_len: int,
    window_size: int,
    window_stride: int,
    label_names: Optional[List[str]] = None,
    img_w: float = _CALMS21_IMG_W,
    img_h: float = _CALMS21_IMG_H,
    num_mice: int = _CALMS21_NUM_MICE,
    num_keypoints: int = _CALMS21_NUM_KP,
    actual_n_mice_map: Optional[Dict[str, int]] = None,
) -> Tuple[np.ndarray, np.ndarray, List[Dict], List[Dict], List[int]]:
    """Segment CalMS21-format sequences into fixed-length chunks.

    Each sequence is cut into non-overlapping chunks of `seq_len` frames.
    Keypoints are divided by img_w/img_h to normalise to [0, 1].
    Pass img_w=img_h=1.0 if coordinates are already normalised.

    Returns:
        keypoints         : (N_chunks, seq_len, num_mice*num_keypoints*2)  float32
        label_array       : (N_entries, n_labels)   float32 label at each window
        entries           : list of {cache_path, sample_idx, offset, ds_stride}
        meta              : list of {cache_path, sample_idx}
        entry_n_mice_list : list of int, actual n_mice per entry
    """
    if label_names is None:
        label_names = _CALMS21_LABEL_NAMES

    mid = window_size // 2
    n_labels = len(label_names)

    chunks_kps:    List[np.ndarray] = []
    chunks_labels: List[np.ndarray] = []
    meta:    List[Dict] = []
    entries: List[Dict] = []
    entry_n_mice_list: List[int] = []
    chunk_idx = 0

    for seq_name in seq_names:
        kps_list = [mouse_data[f"mouse_{m}"][seq_name].astype(np.float32) for m in range(num_mice)]
        T = kps_list[0].shape[0]
        for _kpm in kps_list:
            _kpm[..., 0] /= img_w
            _kpm[..., 1] /= img_h
        kps = np.stack(kps_list, axis=1).reshape(T, num_mice * num_keypoints * 2)
        seq_actual_n = actual_n_mice_map.get(seq_name, num_mice) if actual_n_mice_map else num_mice

        # Per-frame labels: (T, n_labels)
        labels_seq = np.zeros((T, n_labels), dtype=np.float32)
        for bi, beh in enumerate(label_names):
            seq_lbl = labels_data[beh]["sequences"].get(seq_name)
            if seq_lbl is not None:
                labels_seq[:, bi] = seq_lbl.astype(np.float32)

        # Segment into non-overlapping seq_len chunks
        n_chunks = T // seq_len
        for c in range(n_chunks):
            s, e = c * seq_len, (c + 1) * seq_len
            chunks_kps.append(kps[s:e])
            chunks_labels.append(labels_seq[s:e])
            meta.append({"cache_path": seq_name, "sample_idx": chunk_idx})

            W = (seq_len - window_size) // window_stride + 1
            for w in range(W):
                entries.append({
                    "cache_path": seq_name,
                    "sample_idx": chunk_idx,
                    "offset":     w,
                    "ds_stride":  1,
                })
                entry_n_mice_list.append(seq_actual_n)
            chunk_idx += 1

    keypoints  = np.stack(chunks_kps)    # (N_chunks, seq_len, M*K*2)
    lbl_chunks = np.stack(chunks_labels) # (N_chunks, seq_len, n_labels)

    # One label per entry: mid-frame of that window
    label_array = np.zeros((len(entries), n_labels), dtype=np.float32)
    ei = 0
    for ci in range(len(chunks_kps)):
        W = (seq_len - window_size) // window_stride + 1
        for w in range(W):
            f_mid = w * window_stride + mid
            label_array[ei] = lbl_chunks[ci, f_mid]
            ei += 1

    return keypoints, label_array, entries, meta, entry_n_mice_list


def build_raw_feature_matrix(
    keypoints: np.ndarray,
    num_mice: int,
    num_keypoints: int,
    window_size: int,
    window_stride: int,
    meta: List[Dict],
    entries: List[Dict],
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute a per-entry raw feature vector from keypoints without any encoder.

    For each entry (chunk, window_offset), extracts the window of frames, computes
    per-mouse features (velocity + centroid-relative position), concatenates across
    mice, and mean-pools over the window's time dimension.

    Features per mouse per frame:
        velocity          : K*2  (forward diff, last frame zero-padded per chunk)
        centroid-relative : K*2  (keypoint minus mean keypoint)
        total             : K*4

    Args:
        keypoints : (N_chunks, seq_len, M*K*2)
        Returns   : (N_entries, M*K*4)  and  keep_mask (N_entries,)
    """
    N, T, _ = keypoints.shape
    K, M = num_keypoints, num_mice
    feat_per_mouse = K * 4

    # Precompute per-chunk features: (N, T, M, K*4)
    kps = keypoints.reshape(N, T, M, K, 2)          # (N, T, M, K, 2)

    vel = np.zeros_like(kps)                          # (N, T, M, K, 2)
    vel[:, :-1] = kps[:, 1:] - kps[:, :-1]           # forward diff; last frame stays zero

    centroid = kps.mean(axis=3, keepdims=True)        # (N, T, M, 1, 2)
    shape = kps - centroid                            # (N, T, M, K, 2)

    # (N, T, M, K*4)
    feats = np.concatenate([
        vel.reshape(N, T, M, K * 2),
        shape.reshape(N, T, M, K * 2),
    ], axis=-1)
    # Fill NaN keypoints with 0
    feats = np.nan_to_num(feats, nan=0.0)

    # Slide windows: for each chunk, produce W windows of shape (window_size, M, K*4)
    # then mean-pool → (W, M*K*4).  Store as (N, W, M*K*4) for lookup via build_embedding_matrix.
    W = (T - window_size) // window_stride + 1
    win_feats = np.zeros((N, W, M * feat_per_mouse), dtype=np.float32)
    for w in range(W):
        s = w * window_stride
        window_slice = feats[:, s : s + window_size]   # (N, window_size, M, K*4)
        win_feats[:, w] = window_slice.mean(axis=1).reshape(N, M * feat_per_mouse)

    # Map entries → rows via vectorized numpy indexing
    N_entries = len(entries)
    sample_idx_arr = np.array([e["sample_idx"] for e in entries], dtype=np.int64)
    offset_arr     = np.array([e["offset"]     for e in entries], dtype=np.int64)

    meta_sidx = np.array([m["sample_idx"] for m in meta], dtype=np.int64)
    if np.array_equal(meta_sidx, np.arange(len(meta), dtype=np.int64)):
        row_idx = sample_idx_arr
    else:
        idx_map = {int(m["sample_idx"]): i for i, m in enumerate(meta)}
        row_idx = np.array([idx_map.get(int(s), -1) for s in sample_idx_arr], dtype=np.int64)

    valid = (row_idx >= 0) & (row_idx < N) & (offset_arr < W)
    out = np.zeros((N_entries, M * feat_per_mouse), dtype=np.float32)
    out[valid] = win_feats[row_idx[valid], offset_arr[valid]]
    return out, valid


def _compute_recon_keypoints(
    encoder: nn.Module,
    recon_head: nn.Module,
    keypoints_raw: np.ndarray,
    num_mice: int,
    num_keypoints: int,
    window_size: int,
    window_stride: int,
    device: torch.device,
    batch_size: int = 32,
) -> np.ndarray:
    """
    Run individual encoder + kp_recon_head to get reconstructed keypoints.

    For each window token w, the mid-frame reconstruction is placed at
    frame index  f = w * window_stride + window_size // 2.
    Frames not hit by any window midpoint remain NaN.

    Args:
        keypoints_raw : (N, T, M*K*2)
    Returns:
        recon_kps     : (N, T, M*K*2)  float32, NaN where uncovered
    """
    N, T, total_kp = keypoints_raw.shape
    K, M = num_keypoints, num_mice

    recon_out = np.full((N, T, total_kp), np.nan, dtype=np.float32)

    # Per-mouse sequences: (N*M, T, K*2)
    kps_per_mouse = (
        keypoints_raw.reshape(N, T, M, K * 2)
        .transpose(0, 2, 1, 3)
        .reshape(N * M, T, K * 2)
    )

    encoder.eval()
    recon_head.eval()
    with torch.no_grad():
        for start in range(0, N * M, batch_size):
            end   = min(start + batch_size, N * M)
            batch = torch.from_numpy(
                kps_per_mouse[start:end].astype(np.float32)
            ).to(device)
            out         = encoder(batch)
            concat_embs = out["concat_embeddings"]          # (B, W_enc, D)
            recon_raw   = recon_head(concat_embs)           # (B, W_enc, ws*K*2)

            # Derive actual W and window_size from tensor shapes to avoid arg mismatch
            W_enc = concat_embs.shape[1]
            ws    = recon_raw.shape[-1] // (K * 2)          # recon window_size
            mid   = ws // 2

            recon_raw = recon_raw.reshape(
                end - start, W_enc, ws, K, 2
            ).cpu().numpy()

            for b in range(end - start):
                nm    = start + b
                n_idx = nm // M
                m_idx = nm % M
                for w in range(W_enc):
                    f_mid = w * window_stride + mid
                    if f_mid < T:
                        recon_out[
                            n_idx, f_mid,
                            m_idx * K * 2 : (m_idx + 1) * K * 2
                        ] = recon_raw[b, w, mid].reshape(K * 2)

    return recon_out


# =============================================================================
# Main
# =============================================================================

from utils import wandb_logger as WB

def main():
    parser = argparse.ArgumentParser(description="Train Multi-Animal Social Foundation Model")

    # Dataset selection
    parser.add_argument("--dataset", type=str, default="mabe", choices=["mabe", "calms21", "crim13", "mabe_json", "mouse_lockbox", "multi"],
                        help="Dataset to use: 'mabe' (default, cached MABe22 layout), 'calms21', 'crim13', 'mabe_json', 'mouse_lockbox', or 'multi'")

    # Cached MABe22 layout data paths (required when --dataset mabe)
    parser.add_argument("--pretrain-stage-dir", type=Path, default=None)
    parser.add_argument("--finetune-stage-dir", type=Path, default=None)
    parser.add_argument("--pretrain-split-file", type=Path, default=None)
    parser.add_argument("--finetune-split-file", type=Path, default=None)
    parser.add_argument("--ethzoom-cache-root", type=Path, default=None)

    # CalMS21 data paths
    parser.add_argument("--calms21-data", type=Path, default=None,
                        help="Path to CalMS21 .npy data file (legacy; use --calms21-train-json / --calms21-test-json instead)")
    parser.add_argument("--calms21-train-json", type=Path, default=None,
                        help="Path to calms21_task1_train.json (official format)")
    parser.add_argument("--calms21-test-json", type=Path, default=None,
                        help="Path to calms21_task1_test.json (official format)")
    parser.add_argument("--seq-len", type=int, default=64,
                        help="Sequence chunk length for CalMS21 segmentation (default 64)")

    # Individual encoder checkpoint (optional - can train from scratch)
    parser.add_argument("--individual-ckpt", type=Path, default=None,
                        help="Path to pretrained individual encoder checkpoint (optional)")

    # Individual encoder pretraining settings
    parser.add_argument("--skip-individual-pretrain", action="store_true",
                        help="Skip individual encoder pretraining (requires --individual-ckpt)")
    parser.add_argument("--epochs-individual", type=int, default=500,
                        help="Epochs for individual encoder pretraining")
    parser.add_argument("--start-epoch-individual", type=int, default=1,
                        help="Resume individual encoder pretraining from this epoch (restores optimizer state and LR schedule)")
    parser.add_argument("--lr-individual", type=float, default=5e-4,
                        help="Learning rate for individual encoder pretraining")
    parser.add_argument("--hoa-weight", type=float, default=1.0,
                        help="Weight for HoA loss in individual pretraining")
    parser.add_argument("--recon-weight", type=float, default=1.0,
                        help="Weight for reconstruction loss in individual pretraining")
    parser.add_argument("--data-parallel", action="store_true",
                        help="Wrap the encoders in nn.DataParallel to use every "
                             "visible GPU. Scale --batch-size with the GPU count; "
                             "checkpoints are still saved unwrapped so they load "
                             "into single-GPU code unchanged.")
    parser.add_argument("--save-every", type=int, default=50,
                        help="Save checkpoint every N epochs")
    parser.add_argument("--pretrain-subsample", type=float, default=1.0,
                        help="Fraction of pretrain batches to use per epoch (0 < x ≤ 1). "
                             "E.g. 0.25 uses a random quarter of batches each epoch.")

    # Model architecture
    parser.add_argument("--d-model", type=int, default=None,
                        help="Social-encoder width. Always hidden_dim * num_stages, "
                             "because the social stage carries a residual from the "
                             "individual embedding. If given, it must equal that "
                             "value (a mismatch raises an error). To change the "
                             "width, change --hidden-dim.")
    parser.add_argument("--num-latents", type=int, default=16,
                        help="Number of latent queries in Perceiver social encoder")
    parser.add_argument("--social-mode", type=str, default="perceiver",
                        choices=["perceiver", "nton", "solo"],
                        help="Social encoder architecture: perceiver "
                             "(default, latent queries), nton (direct N-to-N "
                             "cross-attention, no latent codebook), solo "
                             "(per-animal, capacity-matched, no social interaction)")
    parser.add_argument("--no-kp-fusion", action="store_true",
                        help="Drop raw keypoints from the social input projection")
    parser.add_argument("--num-social-layers", type=int, default=2,
                        help="Number of self-attention layers in social encoder")
    parser.add_argument("--freeze-individual", action="store_true", default=True,
                        help="Freeze individual encoder weights")

    # Individual encoder params (must match checkpoint)
    parser.add_argument("--hidden-dim", type=int, default=32)
    parser.add_argument("--token-dim", type=int, default=48)
    parser.add_argument("--num-stages", type=int, default=3)
    parser.add_argument("--layers-per-stage", type=int, default=4)
    parser.add_argument("--albert-heads", type=int, default=8)
    parser.add_argument("--window-size", type=int, default=3)
    parser.add_argument("--window-stride", type=int, default=1)
    parser.add_argument("--hoa-bins", type=int, default=32)
    parser.add_argument("--hoa-window", type=int, default=7,
                        help="Frames pooled into each local HoA histogram (must be odd, "
                             "centred). Independent of --local-window, which sets the "
                             "attention schedule.")
    parser.add_argument("--hoa-adaptive-bins", action="store_true",
                        help="Per-channel HoA bin ranges: drop |v|<=0.1, take the "
                             "[0.5,99.5] percentiles over a sample of the training pool, "
                             "divide by max(|low|,|high|) before binning. Computed once "
                             "and frozen. Default off.")
    parser.add_argument("--hoa-dropout-mask", action="store_true",
                        help="Exclude per-frame tracking dropout (keypoints at (0,0)) "
                             "from the HoA targets and from the adaptive bin ranges. "
                             "Does not change the keypoint-reconstruction targets. "
                             "Default off.")
    parser.add_argument("--hoa-dropout-granularity", choices=["channel", "frame"],
                        default="channel",
                        help="With --hoa-dropout-mask: 'channel' (default) masks only "
                             "the channels whose own keypoint is missing at that frame; "
                             "'frame' drops the whole frame if any tracked slot is "
                             "missing. Ignored without --hoa-dropout-mask.")
    parser.add_argument("--hoa-scale-scope", choices=["percorpus", "pooled"],
                        default="percorpus",
                        help="With --hoa-adaptive-bins: compute the percentile bin ranges "
                             "per corpus ('percorpus', default) or over the pooled "
                             "multi-corpus training set ('pooled'). Ignored when "
                             "adaptive bins are off.")
    parser.add_argument("--hoa-emd-reduction", choices=["sum", "mean"], default="sum",
                        help="How the squared EMD of the HoA loss is reduced over bins "
                             "('sum' (default) or 'mean').")
    parser.add_argument("--local-window", type=int, default=3,
                        help="attention window of the FIRST layer in the linear schedule")
    parser.add_argument("--global-window", type=int, default=-1,
                        help="attention window of the LAST layer; <=0 means the full "
                             "token count (default)")
    parser.add_argument("--no-window-schedule", action="store_true",
                        help="Disable the widening schedule and give every layer the "
                             "same window. With --num-stages 1 --layers-per-stage 12 "
                             "this gives a plain transformer encoder.")
    parser.add_argument("--linear-window-schedule", action="store_true")

    # --- Causal (past-only) attention ------------------------------------
    # When set, every temporal attention in BOTH encoders masks out future
    # tokens, so the embedding at window w depends only on windows <= w. Only
    # the attention mask changes (same parameters); each layer attends to the
    # same number of tokens as in the bidirectional model.
    parser.add_argument("--causal-attention", action="store_true",
                        help="Past-only attention in the individual and social "
                             "encoders (no future context at all).")

    # --- Weights & Biases -------------------------------------------------
    parser.add_argument("--wandb", action="store_true",
                        help="Log training/validation metrics to Weights & Biases.")
    parser.add_argument("--wandb-project", type=str, default="mice")
    parser.add_argument("--wandb-entity", type=str, default=None)
    parser.add_argument("--wandb-run-name", type=str, default=None)
    parser.add_argument("--wandb-group", type=str, default=None,
                        help="W&B run group.")
    parser.add_argument("--wandb-tags", type=str, default=None,
                        help="Comma-separated tags.")

    # --- Periodic downstream probing during training ----------------------
    parser.add_argument("--embstats-every", type=int, default=10,
                        help="log representation-collapse diagnostics "
                             "(effective rank, dead dims) every N individual "
                             "epochs.")
    parser.add_argument("--downstream-every", type=int, default=0,
                        help="Run a downstream probe every N social epochs "
                             "(0 = off). Logged to W&B as downstream/*.")
    parser.add_argument("--downstream-epochs", type=int, default=30,
                        help="Classifier epochs for the periodic probe.")
    parser.add_argument("--probe-max-samples", type=int, default=1500,
                        help="Cap on sequences used by the periodic probe "
                             "(0 = no cap). A fixed prefix of the sequences is "
                             "used so sample_idx stays valid and every epoch "
                             "probes the same data.")
    # ---- periodic per-frame multi-corpus probing (concatenated embeddings)
    # Distinct from --downstream-every, which uses utils.wandb_logger's probe and
    # averages embeddings over animals.
    parser.add_argument("--fprobe-every", type=int, default=0,
                        help="Run the per-frame multi-corpus probe every N epochs "
                             "(0 = off). Stage 1 reports ind_cat; stage 2 reports "
                             "soc_cat and ind+soc_cat.")
    parser.add_argument("--fprobe-datasets", nargs="+", default=None,
                        help="Corpora to probe (default: --multi-dataset-names).")
    parser.add_argument("--fprobe-pool-train", type=int, default=20000,
                        help="Train chunks loaded per corpus (the pool the probe "
                             "resamples from).")
    parser.add_argument("--fprobe-pool-test", type=int, default=20000,
                        help="Test chunks loaded per corpus (resampling pool).")
    parser.add_argument("--fprobe-n-train", type=int, default=1200,
                        help="Train chunks drawn fresh from the pool at each probe.")
    parser.add_argument("--fprobe-n-test", type=int, default=700,
                        help="Test chunks sampled per corpus for the probe.")
    parser.add_argument("--fprobe-epochs", type=int, default=60,
                        help="Probe MLP epochs.")
    parser.add_argument("--fprobe-extract-bs", type=int, default=16,
                        help="Batch size for embedding extraction during probing.")
    parser.add_argument("--early-stop-patience", type=int, default=0,
                        help="Stop a stage when the probe's mean macro-F1 has not "
                             "improved for this many epochs (0 = never). Requires "
                             "--fprobe-every.")
    parser.add_argument("--early-stop-min-delta", type=float, default=0.0,
                        help="Minimum macro-F1 gain that counts as improvement.")
    parser.add_argument("--probe-batch-size", type=int, default=64,
                        help="Batch size for probe embedding extraction "
                             "(inference only, so it can be much larger than "
                             "the training batch).")
    parser.add_argument("--downstream-configs", nargs="+",
                        default=["ind_cat", "soc_cat", "ind+soc_cat"],
                        help="Embedding readouts to probe periodically.")

    # Training settings
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers-social", type=int, default=4,
                        help="DataLoader workers for social encoder training")
    parser.add_argument("--start-epoch-social", type=int, default=1,
                        help="Resume the social stage at this epoch. Pair with "
                             "--social-ckpt so the encoder, the input projection "
                             "and the optimiser state are all restored.")
    parser.add_argument("--epochs-social", type=int, default=500,
                        help="Epochs for social encoder training")
    parser.add_argument("--social-subsample", type=float, default=1.0,
                        help="Fraction of batches to use per social encoder epoch (e.g. 0.25)")
    parser.add_argument("--lr-social", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)

    # Keypoint reconstruction auxiliary loss for individual encoder
    parser.add_argument("--kp-recon-weight", type=float, default=1.0,
                        help="Weight for keypoint position reconstruction auxiliary loss in individual encoder pretraining")

    # Span masking for individual encoder pretraining
    parser.add_argument("--mask-frac", type=float, default=0.25,
                        help="Fraction of frames to mask per sequence (default 0.25 → ~8/32 frames)")
    parser.add_argument("--mask-min-span", type=int, default=4,
                        help="Minimum contiguous span to mask (default 4 for seq_len=32)")
    parser.add_argument("--mask-max-span", type=int, default=12,
                        help="Maximum contiguous span to mask (default 12 for seq_len=32)")

    # Scenario settings
    parser.add_argument("--animal-scenarios", type=str, default="1,2,3",
                        help="Comma-separated list of animal counts for finetuning dataset")
    parser.add_argument("--social-animal-scenarios", type=str, default="2,3",
                        help="Comma-separated list of animal counts for social pretraining (no N=1)")
    parser.add_argument("--samples-per-scenario", type=int, default=None,
                        help="Limit samples per scenario for balancing")

    # Distributed training, seeding and social encoder masking
    parser.add_argument("--ddp", action="store_true",
                        help="Train with DistributedDataParallel. Launch under "
                             "torchrun; one process per GPU.")
    parser.add_argument("--seed", type=int, default=None,
                        help="Seed Python random, numpy and torch (span masks "
                             "are drawn from Python's `random`). Offset per DDP "
                             "rank so replicas draw different masks.")
    parser.add_argument("--ddp-timeout-min", type=int, default=90,
                        help="DDP collective timeout in minutes. Must exceed the "
                             "longest periodic probe, since non-main ranks wait "
                             "inside a collective while rank 0 probes.")
    parser.add_argument("--ddp-backend", type=str, default="nccl",
                        choices=["nccl", "gloo"])
    parser.add_argument("--partner-intervention", type=str, default="none",
                        choices=["none", "shuffle", "mask"],
                        help="Train-time partner intervention. 'shuffle' swaps each "
                             "partner slot with the same slot from another "
                             "sample in the batch (destroys focal-partner "
                             "coupling, keeps partner marginals); 'mask' zeroes "
                             "partners so the focal animal trains alone. "
                             "Targets are recomputed from the intervened batch, "
                             "so this retrains the stage rather than perturbing "
                             "it at test time.")
    parser.add_argument("--mask-frac-social", type=float, default=0.25,
                        help="Fraction of W tokens to mask per animal during social pretraining")
    parser.add_argument("--mask-min-span-social", type=int, default=2,
                        help="Minimum span length for social encoder token masking")
    parser.add_argument("--mask-max-span-social", type=int, default=6,
                        help="Maximum span length for social encoder token masking")

    # Classifier settings
    parser.add_argument("--classifier", type=str, default="mlp")
    parser.add_argument("--mlp-hidden", type=str, default="256,256")
    parser.add_argument("--mlp-style", type=str, default="legacy",
                        help="MLP architecture style: 'legacy' (linear+ReLU only) or 'standard' (LayerNorm+Dropout)")
    parser.add_argument("--emb-configs", nargs="+", default=None,
                        choices=["raw", "ind_mean", "ind_cat", "soc_mean",
                                 "soc_cat", "ind+soc_mean", "ind+soc_cat"],
                        help="Restrict downstream training to these embedding "
                             "variants (default: all seven). With variable animal "
                             "counts, one classifier is trained per n_mice group "
                             "for each variant.")
    parser.add_argument("--epochs-mlp", type=int, default=500)
    parser.add_argument("--batch-size-mlp", type=int, default=2048)
    parser.add_argument("--lr-mlp", type=float, default=1e-4)
    parser.add_argument("--weight-decay-mlp", type=float, default=1e-2)
    parser.add_argument("--pred-threshold", type=float, default=0.5)
    parser.add_argument("--batch-size-inference", type=int, default=256,
                        help="Batch size for embedding extraction (no gradients — can be much larger than training batch size)")

    # Output
    parser.add_argument("--out-dir", type=Path, default=Path("./social_model_runs"))
    parser.add_argument("--skip-social-training", action="store_true",
                        help="Skip social encoder training (requires --social-ckpt)")
    parser.add_argument("--social-ckpt", type=Path, default=None,
                        help="Path to pretrained social encoder checkpoint (required if --skip-social-training)")
    parser.add_argument("--skip-downstream", action="store_true",
                        help="Skip embedding extraction and classifier training. "
                             "Use with --viz-emb-type to load a saved classifier for GIF generation.")
    parser.add_argument("--limit-windows", type=int, default=None)

    # Visualization
    parser.add_argument("--generate-gifs", action="store_true",
                        help="Generate GIFs showing individual vs social embeddings")
    parser.add_argument("--gif-output-dir", type=Path, default=None,
                        help="Directory for GIF output (defaults to out-dir/gifs)")
    parser.add_argument("--num-gif-samples", type=int, default=10,
                        help="Number of samples to generate GIFs for")
    parser.add_argument("--gif-fps", type=int, default=3,
                        help="Frames per second for GIFs")
    parser.add_argument("--viz-emb-type", type=str, default=None,
                        choices=["raw", "ind_mean", "ind_cat", "soc_mean", "soc_cat",
                                 "ind+soc_mean", "ind+soc_cat"],
                        help="Embedding config to use for GIF generation. "
                             "If set, loads the saved classifier for that config from --out-dir "
                             "instead of using the best-by-F1 config from the current run.")

    add_multi_dataset_args(parser)
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Validate dataset-specific required args
    if args.dataset == "mabe":
        for flag, val in [
            ("--pretrain-stage-dir", args.pretrain_stage_dir),
            ("--finetune-stage-dir", args.finetune_stage_dir),
            ("--pretrain-split-file", args.pretrain_split_file),
            ("--finetune-split-file", args.finetune_split_file),
        ]:
            if val is None:
                raise ValueError(f"{flag} is required when --dataset mabe")
    elif args.dataset == "calms21":
        has_json  = args.calms21_train_json is not None and args.calms21_test_json is not None
        has_npy   = args.calms21_data is not None
        if not has_json and not has_npy:
            raise ValueError(
                "--dataset calms21 requires either "
                "(--calms21-train-json + --calms21-test-json) or --calms21-data"
            )
    elif args.dataset == "crim13":
        if args.calms21_train_json is None or args.calms21_test_json is None:
            raise ValueError(
                "--dataset crim13 requires --calms21-train-json and --calms21-test-json "
                "(point them to crim13_train.json and crim13_test.json from data_prep/prep_crim13.py)"
            )

    elif args.dataset == "mabe_json":
        if args.calms21_train_json is None or args.calms21_test_json is None:
            raise ValueError(
                "--dataset mabe_json requires --calms21-train-json and --calms21-test-json "
                "(point them to a data_prep/prep_mabe2025.py or prep_mabe22_goodkp.py output, e.g. adaptablesnail_train.json)"
            )

    elif args.dataset == "mouse_lockbox":
        if args.calms21_train_json is None or args.calms21_test_json is None:
            raise ValueError(
                "--dataset mouse_lockbox requires --calms21-train-json and --calms21-test-json "
                "(point them to data_prep/prep_mouse_lockbox.py output, e.g. mouse_lockbox_train.json)"
            )
    elif args.dataset == "multi":
        if not getattr(args, "multi_dataset_names", None):
            parser.error(
                "--dataset multi requires --multi-dataset-names, "
                "--multi-dataset-train-jsons, --multi-dataset-test-jsons"
            )

    # ---- DistributedDataParallel bring-up -------------------------------
    # torchrun sets RANK / WORLD_SIZE / LOCAL_RANK.  When --ddp is absent (or
    # the job was launched without torchrun) these stay at the single-process
    # values and every DDP-conditional block below is a no-op.
    _DDP_RANK, _DDP_WORLD, _DDP_LOCAL = 0, 1, 0
    if getattr(args, "ddp", False):
        import torch.distributed as _dist
        _DDP_RANK  = int(os.environ.get("RANK", 0))
        _DDP_WORLD = int(os.environ.get("WORLD_SIZE", 1))
        _DDP_LOCAL = int(os.environ.get("LOCAL_RANK", 0))
        if _DDP_WORLD > 1:
            torch.cuda.set_device(_DDP_LOCAL)
            # Long collective timeout: while rank 0 runs the periodic probe,
            # the other ranks wait in the _stop_flag all_reduce.
            import datetime as _dt
            _dist.init_process_group(
                backend=args.ddp_backend, init_method="env://",
                timeout=_dt.timedelta(minutes=getattr(args, "ddp_timeout_min", 90)))
            args.device = f"cuda:{_DDP_LOCAL}"
            # Only rank 0 writes checkpoints, logs and probe results.
            if _DDP_RANK != 0:
                args.wandb = False
                args.generate_gifs = False
        else:
            print("[ddp] --ddp given but WORLD_SIZE=1; running single-process")

    _IS_MAIN = (_DDP_RANK == 0)

    if getattr(args, "seed", None) is not None:
        # Per-rank offset so replicas draw different masks.
        _sd = int(args.seed) + 1000 * _DDP_RANK
        import random as _rnd
        _rnd.seed(_sd)
        np.random.seed(_sd)
        torch.manual_seed(_sd)
        torch.cuda.manual_seed_all(_sd)
        print(f"[seed] rank {_DDP_RANK}: random/numpy/torch seeded with {_sd}")

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}"
          + (f"  [ddp rank {_DDP_RANK}/{_DDP_WORLD}]" if _DDP_WORLD > 1 else ""))

    # Parse animal scenarios
    animal_scenarios = [int(x) for x in args.animal_scenarios.split(",")]
    print(f"Animal scenarios: {animal_scenarios}")

    # ── CalMS21 / CRIM13 / MABe JSON: load data once, build all splits up-front ──
    multi_collection: Optional[MultiDatasetCollection] = None  # set in "multi" branch below
    _train_entry_n_mice: List[int] = []
    _test_entry_n_mice:  List[int] = []
    _json_mutually_exclusive: bool = True
    _has_variable_mice: bool = False

    if args.dataset in ("calms21", "crim13", "mabe_json", "mouse_lockbox"):
        is_crim13 = args.dataset == "crim13"
        use_json  = args.calms21_train_json is not None and args.calms21_test_json is not None

        if use_json:
            ds_label = "CRIM13 (MABe)" if is_crim13 else ("Mouse Lockbox" if args.dataset == "mouse_lockbox" else ("MABe JSON" if args.dataset == "mabe_json" else "CalMS21"))
            print(f"\nLoading {ds_label} from JSON files")
            print(f"  Train JSON: {args.calms21_train_json}")
            print(f"  Test  JSON: {args.calms21_test_json}")
            train_seq_names, calms21_train_mouse_data, calms21_train_labels_data, _label_names, _train_n_mice_map, _json_meta = \
                load_calms21_task1_json(args.calms21_train_json)
            test_seq_names, calms21_test_mouse_data, calms21_test_labels_data, _, _test_n_mice_map, _ = \
                load_calms21_task1_json(args.calms21_test_json, label_names=_label_names)
            print(f"  Train seqs: {len(train_seq_names)}  |  Test seqs: {len(test_seq_names)}")
        else:
            print(f"\nLoading CalMS21 dataset from: {args.calms21_data}")
            all_seq_names, _mouse_data, _labels_data = load_calms21_raw(args.calms21_data)
            _label_names = _CALMS21_LABEL_NAMES
            print(f"  Total sequences: {len(all_seq_names)}  |  seq_len={args.seq_len}")
            train_seq_names = all_seq_names[:56]
            test_seq_names  = all_seq_names[56:]
            calms21_train_mouse_data = calms21_test_mouse_data = _mouse_data
            calms21_train_labels_data = calms21_test_labels_data = _labels_data
            _train_n_mice_map = {}
            _test_n_mice_map  = {}
            _json_meta = {"n_mice": _CALMS21_NUM_MICE, "mutually_exclusive": True, "vocab": {}}
            print(f"  Train seqs: {len(train_seq_names)}  |  Test seqs: {len(test_seq_names)}")

        # CRIM13/MABe JSON/Mouse Lockbox coords are already normalised to [0,1]; CalMS21 are in pixels.
        _img_w = 1.0 if (is_crim13 or args.dataset in ("mabe_json", "mouse_lockbox")) else _CALMS21_IMG_W
        _img_h = 1.0 if (is_crim13 or args.dataset in ("mabe_json", "mouse_lockbox")) else _CALMS21_IMG_H
        # Infer num_keypoints from loaded data
        _sample_kp = next(iter(calms21_train_mouse_data["mouse_0"].values()))
        _num_kp = _sample_kp.shape[1]

        calms21_train_kps, calms21_train_labels, calms21_train_entries, calms21_train_meta, _train_entry_n_mice = \
            _build_calms21_split(train_seq_names, calms21_train_mouse_data, calms21_train_labels_data,
                                 args.seq_len, args.window_size, args.window_stride,
                                 label_names=_label_names, img_w=_img_w, img_h=_img_h,
                                 num_mice=_json_meta["n_mice"], num_keypoints=_num_kp,
                                 actual_n_mice_map=_train_n_mice_map)
        calms21_test_kps,  calms21_test_labels,  calms21_test_entries,  calms21_test_meta, _test_entry_n_mice = \
            _build_calms21_split(test_seq_names,  calms21_test_mouse_data,  calms21_test_labels_data,
                                 args.seq_len, args.window_size, args.window_stride,
                                 label_names=_label_names, img_w=_img_w, img_h=_img_h,
                                 num_mice=_json_meta["n_mice"], num_keypoints=_num_kp,
                                 actual_n_mice_map=_test_n_mice_map)

        print(f"  Train chunks: {calms21_train_kps.shape}  entries: {len(calms21_train_entries)}")
        print(f"  Test  chunks: {calms21_test_kps.shape}   entries: {len(calms21_test_entries)}")

        num_mice       = _json_meta["n_mice"]
        num_keypoints  = _num_kp
        seq_len        = args.seq_len
        label_names    = _label_names
        _json_mutually_exclusive = _json_meta["mutually_exclusive"]
        _unique_n_mice = sorted(set(_train_n_mice_map.values()) | set(_test_n_mice_map.values()))
        _has_variable_mice = len(_unique_n_mice) > 1
        if _has_variable_mice:
            print(f"  Variable mouse count detected: {_unique_n_mice} (will train separate classifiers per group)")

        # K*4 HoA features (velocity + centroid-relative position, no MABe scalar features)
        N_hoa_features = num_keypoints * 4
    elif args.dataset == "multi":
        # ── Multi-dataset: universal keypoint space ───────────────────────────
        multi_collection: Optional[MultiDatasetCollection] = build_collection_from_args(
            args, args.seq_len, args.window_size, args.window_stride
        )
        # Determine max n_mice across all datasets in collection
        _max_n_mice = max(spec.n_mice for spec in [multi_collection.spec(n)
                          for n in multi_collection.dataset_names()])
        num_mice      = min(_max_n_mice, MD_N_MAX)
        num_keypoints = MD_K_MAX
        seq_len       = args.seq_len
        N_hoa_features = num_keypoints * 4
        # Labels / other vars are per-dataset; set empty defaults for now
        label_names          = []
        _json_mutually_exclusive = True
        _has_variable_mice   = False
        _train_entry_n_mice  = []
        _test_entry_n_mice   = []
        calms21_train_kps    = calms21_train_labels = calms21_train_entries = calms21_train_meta = None
        calms21_test_kps     = calms21_test_labels  = calms21_test_entries  = calms21_test_meta  = None
        pretrain_cache_root  = None
        finetune_cache_root  = None
    else:
        multi_collection = None
        # Resolve MABe cache roots
        if args.ethzoom_cache_root is None:
            args.ethzoom_cache_root = args.pretrain_stage_dir.parent / "ethzoom_mabe_cache"
        pretrain_cache_root = args.ethzoom_cache_root / "pretrain"
        finetune_cache_root = args.ethzoom_cache_root / "finetune"

    # ==========================================================================
    # 1. Load pretrained individual encoder
    # ==========================================================================
    print("\n" + "="*60)
    print("LOADING INDIVIDUAL ENCODER")
    print("="*60)

    if args.dataset == "mabe":
        # Load a small slice of pretrain data just to infer dimensions
        pretrain_splits = load_splits(args.pretrain_split_file)
        pretrain_ids    = collect_split_ids(pretrain_splits, "train")
        train_data, _ = load_ethzoom_keypoints(
            pretrain_cache_root, "train", pretrain_ids[:10],
            limit_windows=10,
        )
        _kp_diag = train_data.reshape(train_data.shape[0], train_data.shape[1], -1, 2)
        _valid = _kp_diag[np.isfinite(_kp_diag).all(axis=-1)]
        print(f"\n[DIAG] Raw keypoint coordinate ranges:")
        print(f"  x — min={_valid[:, 0].min():.2f}  max={_valid[:, 0].max():.2f}  "
              f"mean={_valid[:, 0].mean():.2f}  std={_valid[:, 0].std():.2f}")
        print(f"  y — min={_valid[:, 1].min():.2f}  max={_valid[:, 1].max():.2f}  "
              f"mean={_valid[:, 1].mean():.2f}  std={_valid[:, 1].std():.2f}")
        del _kp_diag, _valid
        num_feats     = train_data.shape[-1]
        num_mice      = 3
        num_keypoints = num_feats // (num_mice * 2)
        seq_len       = train_data.shape[1]
        N_hoa_features = num_keypoints * 4 + 7   # K*4 velocity/shape + 7 MABe scalar features
    elif args.dataset == "multi":
        pass  # dims already set in multi block above; no calms21_train_kps to diagnose
    else:
        # CalMS21 / CRIM13: dims already set above; print coordinate diagnostic
        _kp_diag = calms21_train_kps[:10].reshape(-1, num_keypoints * num_mice, 2)
        _valid = _kp_diag[np.isfinite(_kp_diag).all(axis=-1)]
        print(f"\n[DIAG] {args.dataset.upper()} normalised keypoint coordinate ranges:")
        print(f"  x — min={_valid[:, 0].min():.3f}  max={_valid[:, 0].max():.3f}  "
              f"mean={_valid[:, 0].mean():.3f}  std={_valid[:, 0].std():.3f}")
        print(f"  y — min={_valid[:, 1].min():.3f}  max={_valid[:, 1].max():.3f}  "
              f"mean={_valid[:, 1].mean():.3f}  std={_valid[:, 1].std():.3f}")
        del _kp_diag, _valid
        # num_mice, num_keypoints, seq_len, N_hoa_features already set above

    print(f"Data dimensions: seq_len={seq_len}, num_mice={num_mice}, num_keypoints={num_keypoints}")
    req_output_dim = N_hoa_features * args.hoa_bins

    # Compute the number of window tokens W, which sets global_window so the last
    # transformer layer attends to the full sequence (linear schedule: 3 → W).
    # transform_to_windows replicate-pads and centres one window on every
    # frame, so W = ceil(seq_len / window_stride).
    W_tokens = -(-seq_len // args.window_stride)

    def _dp(module, tag):
        """Wrap in DataParallel when asked for and more than one GPU is visible."""
        if not getattr(args, "data_parallel", False):
            return module
        n = torch.cuda.device_count()
        if n < 2:
            print(f"  [data-parallel] only {n} GPU visible; {tag} left unwrapped")
            return module
        print(f"  [data-parallel] {tag} replicated over {n} GPUs "
              f"(per-GPU batch = {args.batch_size // n})")
        return nn.DataParallel(module)

    def _bare(module):
        """Return the unwrapped module, so saved state-dict keys carry no
        'module.' prefix and load into single-GPU code."""
        inner = module
        while isinstance(inner, (nn.DataParallel,
                                 nn.parallel.DistributedDataParallel)):
            inner = inner.module
        # Under DDP the wrapped module is the loss-carrying step, whose real
        # weights live one level deeper on .core.
        if type(inner).__name__ in ("SocialTrainStep", "IndividualTrainStep"):
            inner = inner.core
        return inner

    _probe_data = None   # set below when --downstream-every > 0

    # ── Build the per-frame multi-corpus probe cache once ────────────────────
    # Loaded once and reused at every probe interval. Only rank 0 probes.
    _fprobe_cache = {}
    if getattr(args, "fprobe_every", 0) > 0 and _IS_MAIN:
        import utils.periodic_probe as _PP0
        _fp_ds = (args.fprobe_datasets
                  or getattr(args, "multi_dataset_names", None)
                  or [args.dataset])
        print(f"\n[fprobe] building probe cache for {_fp_ds} "
              f"(every {args.fprobe_every} epochs)", flush=True)
        # Sample pools: the probe draws a fresh random sample from these on
        # every call.
        _fprobe_cache = _PP0.build_cache(
            _PP0.data_root(), _fp_ds, args.seq_len, args.window_size,
            chunk_stride=args.seq_len,
            n_train=args.fprobe_pool_train, n_test=args.fprobe_pool_test, seed=0)
        if not _fprobe_cache:
            print("[fprobe] WARNING: no corpora usable; periodic probing disabled",
                  flush=True)

    WB.init(args, extra_config={
        "num_keypoints": num_keypoints,
        "seq_len": seq_len,
        "W_tokens": W_tokens,
        "concat_dim": args.hidden_dim * args.num_stages,
    })

    individual_encoder = ProgressiveMultiScaleModel(
        seq_len=seq_len,
        num_keypoints=num_keypoints,
        window_size=args.window_size,
        window_stride=args.window_stride,
        hidden_dim=args.hidden_dim,
        token_dim=args.token_dim,
        output_dim=req_output_dim,
        num_stages=args.num_stages,
        layers_per_stage=args.layers_per_stage,
        albert_heads=args.albert_heads,
        # Default: per-layer linear schedule, window growing from --local-window
        # (first layer) to the full token count (last layer), so early layers are
        # local and the final layer has global context. Pass
        # --no-window-schedule to give every layer the same window.
        linear_window_schedule=not args.no_window_schedule,
        local_window=args.local_window,
        global_window=(W_tokens if args.global_window <= 0 else args.global_window),
        hoa_enable=True,
        hoa_bins=args.hoa_bins,
        hoa_from="keypoints",
        hoa_n_features=N_hoa_features,
        causal=args.causal_attention,
    ).to(device)
    individual_encoder = _dp(individual_encoder, "individual encoder")
    WB.log({"params/individual_encoder":
            sum(p.numel() for p in _bare(individual_encoder).parameters())})
    if args.causal_attention:
        print("[causal] individual encoder is PAST-ONLY: token w sees windows <= w")

    # Determine if we need to pretrain individual encoder
    # An existing checkpoint is loaded and pretraining skipped, unless
    # --start-epoch-individual > 1, which resumes training from it.
    need_individual_pretrain = not args.skip_individual_pretrain and (
        args.individual_ckpt is None
        or not args.individual_ckpt.exists()
        or args.start_epoch_individual > 1
    )

    # Load checkpoint if provided
    _resume_optimizer_state = None
    if args.individual_ckpt is not None and args.individual_ckpt.exists():
        state = torch.load(args.individual_ckpt, map_location=device)
        # Pretraining heads may be absent from the checkpoint; any other
        # missing key would leave that tensor randomly initialised.
        _OKH = ("reconstruction_head.", "hoa_head.", "contrastive_head.",
                "kp_recon_head.")
        if isinstance(state, dict) and "model_state_dict" in state:
            _miss, _unexp = _bare(individual_encoder).load_state_dict(
                state["model_state_dict"], strict=False)
            _resume_optimizer_state = state.get("optimizer_state_dict", None)
            # Auto-detect resume epoch from checkpoint if --start-epoch-individual not set explicitly
            if args.start_epoch_individual == 1 and "epoch" in state:
                _ckpt_epoch = int(state["epoch"])
                print(f"  Checkpoint epoch={_ckpt_epoch}. "
                      f"Pass --start-epoch-individual {_ckpt_epoch + 1} to resume from there.")
        else:
            _miss, _unexp = _bare(individual_encoder).load_state_dict(
                state, strict=False)
        # Abort if any non-head encoder tensor was not restored.
        _bad = [k for k in _miss if not k.startswith(_OKH)]
        if _unexp:
            print(f"  [load] {len(_unexp)} unexpected key(s) ignored, "
                  f"e.g. {list(_unexp)[:4]}", flush=True)
        if _bad:
            raise SystemExit(
                f"FATAL: {len(_bad)} non-head tensor(s) were NOT restored from "
                f"{args.individual_ckpt} and would stay randomly initialised: "
                f"{_bad[:8]}{' ...' if len(_bad) > 8 else ''}\n"
                f"       Refusing to continue -- stage 2 would train on a partly "
                f"random individual encoder.")
        _n_enc = sum(1 for k in _bare(individual_encoder).state_dict()
                     if not k.startswith(_OKH))
        print(f"Loaded individual encoder from: {args.individual_ckpt} "
              f"({_n_enc} non-head tensors verified)")
    elif args.skip_individual_pretrain:
        raise FileNotFoundError(
            f"--skip-individual-pretrain requires a valid --individual-ckpt. "
            f"Provided: {args.individual_ckpt}"
        )
    else:
        print("No pretrained checkpoint provided. Will train individual encoder from scratch.")

    # ==========================================================================
    # 1.5 Individual Encoder Pretraining (if needed)
    # ==========================================================================
    if need_individual_pretrain:
        print("\n" + "="*60)
        print("PRETRAINING INDIVIDUAL ENCODER")
        print("="*60)

        # ── Load and reshape multi-mouse data to per-mouse sequences ─────────
        if multi_collection is not None:
            pretrain_kps_uni, _ds_ids, _vmasks = multi_collection.pretrain_data()
            # (N, seq_len, N_MAX, K_MAX, 2) → (N, seq_len, N_MAX * K_MAX * 2)
            pretrain_data_full = pretrain_kps_uni.reshape(
                len(pretrain_kps_uni), pretrain_kps_uni.shape[1], MD_N_MAX * MD_K_MAX * 2
            )
            num_samples_pt, T_pt = pretrain_data_full.shape[:2]
            # Flatten to single-mouse sequences: (N*N_MAX, T, K_MAX*2)
            _kps_per_mouse = MD_K_MAX * 2
            pretrain_data_single = (
                pretrain_data_full
                .reshape(num_samples_pt, T_pt, MD_N_MAX, _kps_per_mouse)
                .transpose(0, 2, 1, 3)
                .reshape(num_samples_pt * MD_N_MAX, T_pt, _kps_per_mouse)
            )
            # Remove all-zero mouse slots (zero-padded mice from single-mouse datasets)
            _nonzero_mask = pretrain_data_single.any(axis=(1, 2))
            pretrain_data_single = pretrain_data_single[_nonzero_mask]
            # Corpus id per single-mouse sequence. The flatten above is
            # sample-major (index = n*N_MAX + m), so np.repeat matches it
            # exactly; the same boolean mask then drops the padded slots.
            ds_single = np.repeat(np.asarray(_ds_ids), MD_N_MAX)[_nonzero_mask]
            print(f"[multi] Individual encoder pretrain: {len(pretrain_data_single)} single-mouse sequences "
                  f"from {len(multi_collection.dataset_names())} datasets")
            # Per-channel HoA bin scales, computed once over a sample of the
            # pool and then frozen, so the target distribution is fixed
            # across epochs.
            if getattr(args, "hoa_adaptive_bins", False):
                import torch as _t
                _ns = min(4096, len(pretrain_data_single))
                _sel = np.random.default_rng(0).choice(len(pretrain_data_single), _ns, replace=False)
                _smp = _t.from_numpy(pretrain_data_single[np.sort(_sel)]).float()
                _smp = _smp.view(_ns, _smp.shape[1], MD_K_MAX, 2).to(device)
                from trainer.social_trainer import compute_hoa_channel_scales as _chs
                # Bin ranges drop invalid frames only for frame-level masking;
                # with channel-level masking a channel's absent frames give
                # exact zeros, which the |v|>0.1 filter already discards.
                _drop_inv = bool(getattr(args, "hoa_dropout_mask", False)) and \
                    getattr(args, "hoa_dropout_granularity", "channel") == "frame"
                _HOA_SCALE = _chs(_smp, N_hoa_features, drop_invalid_frames=_drop_inv)
                print(f"[hoa] POOLED bin scales over {_ns} sequences: "
                      f"min={_HOA_SCALE.min():.4f} median={_HOA_SCALE.median():.4f} "
                      f"max={_HOA_SCALE.max():.4f}", flush=True)
                # Per-corpus scales: each corpus gets its own percentile range,
                # selected per sample at loss time by ds_id.
                _HOA_SCALE_MAT = None
                if getattr(args, "hoa_scale_scope", "percorpus") == "percorpus":
                    _names_all = list(multi_collection.dataset_names())
                    _n_corp = int(np.asarray(_ds_ids).max()) + 1
                    _rows = []
                    for _c in range(_n_corp):
                        _idx_c = np.flatnonzero(ds_single == _c)
                        _nm = _names_all[_c] if _c < len(_names_all) else f"ds{_c}"
                        if len(_idx_c) < 32:
                            # Too few sequences for stable percentiles; use
                            # the pooled vector for this corpus.
                            _rows.append(_HOA_SCALE.clone())
                            print(f"[hoa]   {_nm:<16s} n={len(_idx_c):<7d} -> pooled fallback",
                                  flush=True)
                            continue
                        _nc = min(4096, len(_idx_c))
                        _selc = np.random.default_rng(1000 + _c).choice(_idx_c, _nc, replace=False)
                        _smpc = _t.from_numpy(pretrain_data_single[np.sort(_selc)]).float()
                        _smpc = _smpc.view(_nc, _smpc.shape[1], MD_K_MAX, 2).to(device)
                        _sc = _chs(_smpc, N_hoa_features, drop_invalid_frames=_drop_inv)
                        _rows.append(_sc)
                        print(f"[hoa]   {_nm:<16s} n={len(_idx_c):<7d} "
                              f"min={_sc.min():.4f} median={_sc.median():.4f} "
                              f"max={_sc.max():.4f}", flush=True)
                        del _smpc
                    _HOA_SCALE_MAT = _t.stack(_rows)          # (n_corpora, N_feat)
                    _med = _HOA_SCALE_MAT.median(dim=1).values
                    print(f"[hoa] per-corpus medians: "
                          f"{[round(float(v), 3) for v in _med]}  "
                          f"spread={float(_med.max() / _med.clamp_min(1e-6).min()):.2f}x",
                          flush=True)
                    args._hoa_chan_scale_mat_list = [
                        [float(v) for v in r.cpu()] for r in _HOA_SCALE_MAT
                    ]
                # Record the scales on `args` so they are saved in the
                # checkpoint via vars(args).
                args._hoa_chan_scale_list = [float(v) for v in _HOA_SCALE.cpu()]
            else:
                _HOA_SCALE = None
                _HOA_SCALE_MAT = None
        elif args.dataset == "mabe":
            pretrain_ids_full = collect_split_ids(pretrain_splits, "train")
            pretrain_data_full, _ = load_ethzoom_keypoints(
                pretrain_cache_root, "train", pretrain_ids_full,
                limit_windows=args.limit_windows,
            )
            num_samples_pt, T_pt = pretrain_data_full.shape[0], pretrain_data_full.shape[1]
            pretrain_data_3d = pretrain_data_full.reshape(num_samples_pt, T_pt, num_mice, num_keypoints, 2)
            for _s in range(num_samples_pt):
                pretrain_data_3d[_s] = interpolate_missing_keypoints(pretrain_data_3d[_s])
            pretrain_data_full = pretrain_data_3d.reshape(num_samples_pt, T_pt, num_mice * num_keypoints * 2)
        else:
            # CalMS21: train chunks already built and normalised; no interpolation needed
            pretrain_data_full = calms21_train_kps                   # (N, seq_len, 28)
            num_samples_pt, T_pt = pretrain_data_full.shape[0], pretrain_data_full.shape[1]

        if multi_collection is None:
            single_mouse_kps_per_frame = num_keypoints * 2
            pretrain_data_single = (
                pretrain_data_full
                .reshape(num_samples_pt, T_pt, num_mice, single_mouse_kps_per_frame)
                .transpose(0, 2, 1, 3)
                .reshape(num_samples_pt * num_mice, T_pt, single_mouse_kps_per_frame)
            )

        print(f"Individual pretraining data: {pretrain_data_single.shape}")
        print(f"  Single mouse samples: {pretrain_data_single.shape[0]}")

        print("\nRunning HoA feature diagnostics on pretraining data...")
        _diag_kp = torch.from_numpy(
            pretrain_data_single[:min(2000, len(pretrain_data_single))].astype(np.float32)
        ).view(-1, pretrain_data_single.shape[1], num_keypoints, 2)
        diagnose_hoa_features(_diag_kp, bins=args.hoa_bins)
        del _diag_kp

        # Under DDP each rank gets a disjoint shard via DistributedSampler.
        # The stage-1 dataset carries a second tensor (corpus id) only when
        # per-corpus HoA scales are used; the epoch loops accept (kp,) or
        # (kp, ds).
        _ind_extra_tensors = []
        if locals().get("_HOA_SCALE_MAT") is not None and "ds_single" in locals():
            _ind_extra_tensors = [torch.from_numpy(np.asarray(ds_single)).long()]

        _ind_sampler = None
        if _DDP_WORLD > 1:
            from torch.utils.data import TensorDataset as _TD, DataLoader as _DL
            from torch.utils.data.distributed import DistributedSampler as _DS
            _ind_ds = _TD(torch.from_numpy(pretrain_data_single).float(),
                          *_ind_extra_tensors)
            _ind_sampler = _DS(_ind_ds, num_replicas=_DDP_WORLD, rank=_DDP_RANK,
                               shuffle=True, seed=0, drop_last=True)
            train_loader_individual = _DL(
                _ind_ds, batch_size=args.batch_size, sampler=_ind_sampler,
                num_workers=getattr(args, "num_workers_social", 4),
                pin_memory=True, drop_last=True,
                persistent_workers=getattr(args, "num_workers_social", 4) > 0)
            print(f"[ddp] rank {_DDP_RANK}/{_DDP_WORLD} stage-1 shard: "
                  f"{len(_ind_sampler)} samples, {len(train_loader_individual)} batches/epoch")
        else:
            # Same loader settings as the DDP branch (worker processes for
            # collation); worker count affects throughput only.
            from torch.utils.data import TensorDataset as _TD1, DataLoader as _DL1
            _nw = getattr(args, "num_workers_social", 4)
            train_loader_individual = _DL1(
                _TD1(torch.from_numpy(pretrain_data_single).float(),
                     *_ind_extra_tensors),
                batch_size=args.batch_size, shuffle=True, drop_last=False,
                num_workers=_nw, pin_memory=True,
                persistent_workers=_nw > 0)
            print(f"[eager] stage-1 loader: {len(pretrain_data_single)} samples, "
                  f"{len(train_loader_individual)} batches/epoch, num_workers={_nw}",
                  flush=True)

        # Validation loader (MABe only; CalMS21 has no val split)
        val_loader_individual = None
        if args.dataset == "mabe":
            pretrain_val_ids = pretrain_splits.get("val", [])
            if pretrain_val_ids:
                val_data_full, _ = load_ethzoom_keypoints(
                    pretrain_cache_root, "val", pretrain_val_ids,
                    limit_windows=args.limit_windows,
                )
                _vN, _vT = val_data_full.shape[0], val_data_full.shape[1]
                val_data_3d = val_data_full.reshape(_vN, _vT, num_mice, num_keypoints, 2)
                for _s in range(_vN):
                    val_data_3d[_s] = interpolate_missing_keypoints(val_data_3d[_s])
                val_data_full = val_data_3d.reshape(_vN, _vT, num_mice * num_keypoints * 2)
                val_data_single = (
                    val_data_full
                    .reshape(_vN, _vT, num_mice, single_mouse_kps_per_frame)
                    .transpose(0, 2, 1, 3)
                    .reshape(_vN * num_mice, _vT, single_mouse_kps_per_frame)
                )
                val_loader_individual = build_loader(val_data_single, args.batch_size, shuffle=False)

        # Set up args for pretraining
        class PretrainArgs:
            pass
        pretrain_args = PretrainArgs()
        pretrain_args.num_keypoints  = num_keypoints
        pretrain_args.hoa_bins       = args.hoa_bins
        pretrain_args.hoa_weight     = args.hoa_weight
        pretrain_args.recon_weight   = args.recon_weight
        pretrain_args.window_size    = args.window_size
        pretrain_args.window_stride  = args.window_stride
        pretrain_args.hoa_n_features = N_hoa_features   # K*4+7 for mabe, K*4 for calms21
        # --- HoA target settings ---
        pretrain_args.hoa_window        = args.hoa_window
        pretrain_args.hoa_emd_reduction = args.hoa_emd_reduction
        # _HOA_SCALE only exists on the --dataset multi path; locals().get keeps
        # the other dataset paths working without it.
        pretrain_args.hoa_dropout_mask    = bool(getattr(args, "hoa_dropout_mask", False))
        pretrain_args.hoa_dropout_granularity = getattr(args, "hoa_dropout_granularity",
                                                        "channel")
        pretrain_args._hoa_chan_scale     = locals().get("_HOA_SCALE")
        pretrain_args._hoa_chan_scale_mat = locals().get("_HOA_SCALE_MAT")
        if args.hoa_window % 2 == 0:
            raise SystemExit(f"--hoa-window must be odd (centred pool), got {args.hoa_window}")
        print(f"[hoa] window={args.hoa_window} frames  emd_reduction={args.hoa_emd_reduction}  "
              f"adaptive_bins={'on' if pretrain_args._hoa_chan_scale is not None else 'off'}"
              f"  scale_scope={'per-corpus' if pretrain_args._hoa_chan_scale_mat is not None else 'pooled'}"
              f"  dropout_mask={'on (' + pretrain_args.hoa_dropout_granularity + ')' if pretrain_args.hoa_dropout_mask else 'off'}",
              flush=True)

        # Keypoint reconstruction head: concat_embeddings → original keypoints.
        # Predicts position (centroid) and shape (relative keypoints) separately
        # for both masked and unmasked tokens.
        # Discarded after pretraining — knowledge stays in encoder weights.
        concat_dim = args.hidden_dim * args.num_stages
        kp_recon_head = nn.Linear(concat_dim, args.window_size * num_keypoints * 2).to(device)

        # Optimizer for individual encoder + keypoint reconstruction head
        optimizer_individual = torch.optim.AdamW(
            list(individual_encoder.parameters()) + list(kp_recon_head.parameters()),
            lr=args.lr_individual,
            weight_decay=args.weight_decay,
        )

        # Restore optimizer state if resuming
        if _resume_optimizer_state is not None and args.start_epoch_individual > 1:
            try:
                optimizer_individual.load_state_dict(_resume_optimizer_state)
                print(f"  Restored optimizer state from checkpoint.")
            except Exception as e:
                print(f"  Warning: could not restore optimizer state ({e}). Starting fresh.")

        # Learning rate scheduler — pass last_epoch so cosine LR resumes at the right position
        _sched_last_epoch = args.start_epoch_individual - 1  # -1 means start from scratch
        scheduler_individual = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer_individual, T_max=args.epochs_individual, eta_min=1e-6,
            last_epoch=_sched_last_epoch if _sched_last_epoch > 0 else -1,
        )

        # Training loop
        best_val_loss = float('inf')
        # ── DDP for stage 1 ──────────────────────────────────────────────────
        # Wrap the loss-carrying step, not the encoder, so kp_recon_head's
        # gradients are synchronised across ranks too. DDP hooks the existing
        # parameters in place, so the optimizer needs no rebuild.
        _ind_step = None
        if _DDP_WORLD > 1:
            from trainer.social_trainer import IndividualTrainStep as _ITS
            from utils.utils import HoALoss as _HL
            _ind_step = nn.parallel.DistributedDataParallel(
                _ITS(individual_encoder, kp_recon_head, _HL()).to(device),
                device_ids=[_DDP_LOCAL], output_device=_DDP_LOCAL,
                find_unused_parameters=True,
            )
            print(f"[ddp] rank {_DDP_RANK}/{_DDP_WORLD} wrapped IndividualTrainStep "
                  f"on cuda:{_DDP_LOCAL}")

        _es_best, _es_since = None, 0
        for epoch in range(args.start_epoch_individual, args.epochs_individual + 1):
            # Train
            train_metrics = train_individual_encoder_epoch(
                individual_encoder, train_loader_individual, optimizer_individual,
                device, pretrain_args, epoch,
                kp_recon_head=kp_recon_head,
                kp_recon_weight=args.kp_recon_weight,
                mask_frac=args.mask_frac,
                mask_min_span=args.mask_min_span,
                mask_max_span=args.mask_max_span,
                subsample=args.pretrain_subsample,
                step_module=_ind_step,
                sampler=_ind_sampler,
            )

            # Validate
            if val_loader_individual is not None:
                val_metrics = validate_individual_encoder(
                    individual_encoder, val_loader_individual, device, pretrain_args,
                    kp_recon_head=kp_recon_head,
                    kp_recon_weight=args.kp_recon_weight,
                    mask_frac=args.mask_frac,
                    mask_min_span=args.mask_min_span,
                    mask_max_span=args.mask_max_span,
                )
                val_loss = val_metrics["val_loss"]
            else:
                val_loss = train_metrics["total_loss"]
                val_metrics = {"val_loss": val_loss}

            scheduler_individual.step()

            # ── Detailed per-epoch logging ────────────────────────────────────
            m = train_metrics
            print(f"\n[Individual] Epoch {epoch:4d}/{args.epochs_individual}  "
                  f"loss={m['total_loss']:.4f}  val_loss={val_loss:.4f}  "
                  f"lr={scheduler_individual.get_last_lr()[0]:.2e}")
            print(f"  Global HoA : masked={m['global_hoa_masked']:.4f}  "
                  f"unmasked={m['global_hoa_unmasked']:.4f}")
            print(f"  Local  HoA : masked={m['local_hoa_masked']:.4f}  "
                  f"unmasked={m['local_hoa_unmasked']:.4f}")
            print(f"  KP pos     : masked={m['mask_pred_pos']:.4f}  "
                  f"unmasked={m['recon_pos']:.4f}")
            print(f"  KP shape   : masked={m['mask_pred_shape']:.4f}  "
                  f"unmasked={m['recon_shape']:.4f}")

            # ── W&B: every SSL loss component, plus model-health diagnostics ──
            _wb = {"individual/epoch": epoch,
                   "individual/lr": scheduler_individual.get_last_lr()[0],
                   "individual/train_loss": m["total_loss"],
                   "individual/val_loss": val_loss,
                   "individual/elapsed_h": WB.elapsed_hours()}
            for k, v in m.items():
                if isinstance(v, (int, float)):
                    _wb[f"individual/train_{k}"] = v
            for k, v in (val_metrics or {}).items():
                if isinstance(v, (int, float)):
                    _wb[f"individual/{k}"] = v
            # generalisation gap (val - train loss)
            _wb["individual/gen_gap"] = val_loss - m["total_loss"]
            _wb.update(WB.model_stats(_bare(individual_encoder), "individual"))
            # Representation-collapse diagnostics (effective rank = exp-entropy
            # of the singular values), computed on one batch every
            # --embstats-every epochs.
            if epoch % max(1, args.embstats_every) == 0:
                try:
                    _m = _bare(individual_encoder)
                    _m.eval()
                    with torch.no_grad():
                        _xb = next(iter(train_loader_individual))
                        _xb = (_xb[0] if isinstance(_xb, (list, tuple)) else _xb)
                        _xb = _xb[:64].to(device)
                        _o = _m(_xb.view(_xb.shape[0], -1, num_keypoints, 2))
                        _wb.update(WB.embedding_stats(
                            _o["concat_embeddings"], "individual"))
                    _m.train()
                except Exception as _e:                          # noqa: BLE001
                    print(f"  [embstats] skipped ({type(_e).__name__}: {_e})")
            WB.log(_wb)

            # ── Periodic multi-corpus probe (per-frame, cat) + early stopping ─
            # Only rank 0 probes; the stop decision is shared with every rank
            # through the all_reduce below, which all ranks must reach.
            if args.fprobe_every > 0 and epoch % args.fprobe_every == 0:
                _stop_flag = torch.zeros(1, device=device)
                if _IS_MAIN and _fprobe_cache:
                    import utils.periodic_probe as _PP
                    _pm = _PP.run(_fprobe_cache, device, "individual",
                                  ind_encoder=_bare(individual_encoder),
                                  probe_epochs=args.fprobe_epochs,
                                  extract_bs=args.fprobe_extract_bs,
                                  n_train=args.fprobe_n_train,
                                  n_test=args.fprobe_n_test,
                                  epoch=epoch)
                    _pm["probe/epoch"] = epoch
                    _pm["probe/stage"] = 1
                    WB.log(_pm)
                    try:
                        import json as _json
                        with open(args.out_dir / "fprobe_history.jsonl", "a") as _fh:
                            _fh.write(_json.dumps(_pm) + "\n")
                    except Exception as _e:                      # noqa: BLE001
                        print(f"  [fprobe] history write failed: {_e}", flush=True)
                    _sel = _PP.selection_metric(_pm, "individual")
                    print(f"  [fprobe] ep{epoch} mean ind_cat="
                          f"{_sel if _sel is not None else float('nan'):.2f}  "
                          + "  ".join(f"{k.split('/')[1]}={v:.1f}"
                                      for k, v in sorted(_pm.items())
                                      if k.endswith('/ind_cat')), flush=True)
                    if _sel is not None:
                        if _es_best is None or _sel > _es_best + args.early_stop_min_delta:
                            _es_best, _es_since = _sel, 0
                            torch.save({
                                'epoch': epoch,
                                'model_state_dict': _bare(individual_encoder).state_dict(),
                                'probe_mean_ind_cat': _sel,
                                'args': vars(args),
                            }, args.out_dir / "individual_encoder_bestprobe.pt")
                            print(f"  [fprobe] new best mean ind_cat={_sel:.2f} -> "
                                  f"individual_encoder_bestprobe.pt", flush=True)
                        else:
                            _es_since += args.fprobe_every
                            print(f"  [fprobe] no gain for {_es_since} epochs "
                                  f"(best {_es_best:.2f})", flush=True)
                        if args.early_stop_patience > 0 \
                                and _es_since >= args.early_stop_patience:
                            print(f"\n[early stop] stage 1: mean ind_cat flat for "
                                  f"{_es_since} epochs (best {_es_best:.2f}). "
                                  f"Moving to stage 2.", flush=True)
                            _stop_flag.fill_(1)
                if _DDP_WORLD > 1:
                    import torch.distributed as _d2
                    _d2.all_reduce(_stop_flag, op=_d2.ReduceOp.MAX)
                if _stop_flag.item() > 0:
                    break

            # Save best checkpoint
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': _bare(individual_encoder).state_dict(),
                    'optimizer_state_dict': optimizer_individual.state_dict(),
                    'train_loss': train_metrics['total_loss'],
                    'val_loss': val_loss,
                    'args': vars(args),
                }, args.out_dir / "individual_encoder_best.pt")
                torch.save(kp_recon_head.state_dict(),
                           args.out_dir / "kp_recon_head_best.pt")
                print(f"  Saved best individual encoder checkpoint (val_loss={val_loss:.4f})")

            # Save periodic checkpoints
            if epoch % args.save_every == 0 or epoch == args.epochs_individual:
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': _bare(individual_encoder).state_dict(),
                    'optimizer_state_dict': optimizer_individual.state_dict(),
                    'train_loss': train_metrics['total_loss'],
                    'val_loss': val_loss,
                    # Saved so the architecture can be rebuilt from the checkpoint.
                    'args': vars(args),
                }, args.out_dir / f"individual_encoder_epoch{epoch}.pt")
                torch.save(kp_recon_head.state_dict(),
                           args.out_dir / f"kp_recon_head_epoch{epoch}.pt")
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': _bare(individual_encoder).state_dict(),
                    'optimizer_state_dict': optimizer_individual.state_dict(),
                    'train_loss': train_metrics['total_loss'],
                    'val_loss': val_loss,
                    'args': vars(args),
                }, args.out_dir / "individual_encoder_latest.pt")
                torch.save(kp_recon_head.state_dict(),
                           args.out_dir / "kp_recon_head_latest.pt")

        # Save final checkpoint
        torch.save({
            'epoch': args.epochs_individual,
            'model_state_dict': _bare(individual_encoder).state_dict(),
            # Saved so the architecture can be rebuilt from the checkpoint.
            'args': vars(args),
        }, args.out_dir / "individual_encoder_final.pt")
        torch.save(kp_recon_head.state_dict(),
                   args.out_dir / "kp_recon_head_final.pt")

        print(f"\nIndividual encoder pretraining complete.")
        print(f"Best validation loss: {best_val_loss:.4f}")
        print(f"Checkpoints saved to: {args.out_dir}")

    # ==========================================================================
    # 2. Create Multi-Animal Foundation Model
    # ==========================================================================
    print("\n" + "="*60)
    print("CREATING MULTI-ANIMAL FOUNDATION MODEL")
    print("="*60)

    # concat_dim = D_ind = hidden_dim * num_stages (individual encoder output dim)
    concat_dim = args.hidden_dim * args.num_stages

    # The social stage's width is derived: it carries a residual from the
    # individual embedding, so d_model must equal d_ind. --d-model is only
    # checked against that value.
    if args.d_model is not None and int(args.d_model) != concat_dim:
        raise SystemExit(
            f"FATAL: --d-model {args.d_model} but the social stage is "
            f"hard-wired to d_ind = hidden_dim * num_stages = "
            f"{args.hidden_dim} * {args.num_stages} = {concat_dim}.\n"
            f"       Drop --d-model, or set --hidden-dim "
            f"{int(args.d_model) // args.num_stages} to get "
            f"{args.d_model} this way.")

    social_model = MultiAnimalFoundationModel(
        individual_encoder=_bare(individual_encoder),
        d_ind=concat_dim,
        d_model=concat_dim,        # keep d_model == d_ind by default
        num_latents=args.num_latents,
        num_social_layers=args.num_social_layers,
        num_keypoints=num_keypoints,
        hoa_bins=args.hoa_bins,
        window_size=args.window_size,
        window_stride=args.window_stride,
        freeze_individual=args.freeze_individual,
        social_mode=args.social_mode,
        fuse_keypoints=not args.no_kp_fusion,
        causal=args.causal_attention,
    ).to(device)
    social_model = _dp(social_model, "social model")
    if args.causal_attention:
        print("[causal] social encoder temporal attention is PAST-ONLY")

    print(f"Social encoder parameters: {sum(p.numel() for p in _bare(social_model).social_encoder.parameters()):,}")
    print(f"Total parameters: {sum(p.numel() for p in social_model.parameters()):,}")

    # Load social encoder checkpoint if provided
    if args.social_ckpt is not None and args.social_ckpt.exists():
        state = torch.load(args.social_ckpt, map_location=device)
        if "model_state_dict" in state:
            # Written by the periodic snapshots: the full model state,
            # including the pairwise loss heads.
            _missing, _unexpected = _bare(social_model).load_state_dict(
                state["model_state_dict"], strict=False)
            print(f"Loaded FULL social model from: {args.social_ckpt}")
            # The frozen individual encoder's keys may be absent from a
            # snapshot; report any other missing or unexpected keys.
            _notable = [k for k in _missing if not k.startswith("individual_encoder.")]
            if _notable:
                print(f"  [warn] {len(_notable)} key(s) not restored, e.g. {_notable[:4]}")
            if _unexpected:
                print(f"  [warn] {len(_unexpected)} unexpected key(s), e.g. {list(_unexpected)[:4]}")
        else:
            if "social_encoder_state_dict" in state:
                _bare(social_model).social_encoder.load_state_dict(state["social_encoder_state_dict"], strict=False)
                print(f"Loaded social encoder from: {args.social_ckpt}")
            if "input_proj_state_dict" in state:
                _bare(social_model).input_proj.load_state_dict(state["input_proj_state_dict"], strict=False)
                print(f"Loaded input projection from: {args.social_ckpt}")
    elif args.skip_social_training and args.dataset != "mouse_lockbox":
        if args.skip_downstream:
            # Stage-1-only run: --skip-social-training with --skip-downstream
            # pretrains the individual encoder and exits successfully. Its
            # checkpoints were already written inside the pretraining loop.
            print("[stage1-only] --skip-social-training with --skip-downstream: "
                  "individual encoder trained and saved; no social model to "
                  "build and no downstream stage to run.")
            WB.finish()
            return
        raise FileNotFoundError(
            f"--skip-social-training requires a valid --social-ckpt. "
            f"Provided: {args.social_ckpt}"
        )

    # ==========================================================================
    # 3. Social Encoder Training
    # ==========================================================================
    if not args.skip_social_training:
        print("\n" + "="*60)
        print("TRAINING SOCIAL ENCODER")
        print("="*60)

        # Load full training data
        if multi_collection is not None:
            # Social encoder: only use multi-mouse datasets from the collection
            _multi_mouse_ds = [n for n in multi_collection.dataset_names()
                               if multi_collection.spec(n).n_mice > 1]
            if not _multi_mouse_ds:
                print("[multi] No multi-mouse datasets in collection — skipping social encoder training.")
                args.skip_social_training = True
            else:
                # Concatenate multi-mouse datasets' train kps in universal space.
                # Pad all to num_mice=max slots; track actual n_mice per sample so
                # MultiAnimalDataset only generates valid (non-zero-padded) combinations.
                _actual_multi_mice = max(
                    multi_collection.spec(n).n_mice for n in _multi_mouse_ds
                )
                num_mice = _actual_multi_mice  # override the global num_mice for social
                # Pre-size the destination once and fill it through views, one
                # dataset at a time, to avoid holding per-dataset copies and
                # the concatenated result in memory simultaneously.
                _sizes = [multi_collection._train[_d][0].shape[0]
                          for _d in _multi_mouse_ds]
                sl = multi_collection._train[_multi_mouse_ds[0]][0].shape[1]
                _total_chunks = int(sum(_sizes))
                train_data = np.zeros(
                    (_total_chunks, sl, num_mice * MD_K_MAX * 2), dtype=np.float32
                )
                _social_per_sample_n_mice = np.zeros(_total_chunks, dtype=np.int32)
                # Which mouse slots actually carry data in each chunk, as opposed
                # to the corpus's declared n_mice. See MultiAnimalDataset.
                _social_per_sample_present = np.zeros(
                    (_total_chunks, num_mice), dtype=bool)
                _off = 0
                for _dsn in _multi_mouse_ds:
                    _tr_kps_uni = multi_collection._train[_dsn][0]  # (N, sl, N_MAX, K_MAX, 2)
                    N_c = _tr_kps_uni.shape[0]
                    _ds_actual_n = multi_collection.spec(_dsn).n_mice
                    # A row-slice of a C-contiguous array reshapes to a view, so
                    # this writes straight into train_data; slots beyond this
                    # dataset's mouse count stay at the zeros already there.
                    _slot = train_data[_off:_off + N_c].reshape(
                        N_c, sl, num_mice, MD_K_MAX, 2
                    )
                    assert _slot.base is not None, "reshape copied; fill would be lost"
                    _slot[:, :, :_ds_actual_n, :, :] = \
                        _tr_kps_uni[:, :, :_ds_actual_n, :, :]
                    # Record actual n_mice so only valid combos are generated
                    _social_per_sample_n_mice[_off:_off + N_c] = _ds_actual_n
                    # Per-chunk presence: a mouse is present when any keypoint is
                    # non-zero on any frame of the chunk. Computed in blocks to
                    # bound the size of the boolean temporary.
                    for _b0 in range(0, N_c, 4096):
                        _b1 = min(_b0 + 4096, N_c)
                        _blk = _tr_kps_uni[_b0:_b1, :, :_ds_actual_n]
                        _social_per_sample_present[_off + _b0:_off + _b1,
                                                   :_ds_actual_n] = \
                            (_blk != 0).any(axis=(1, 4)).any(axis=2)
                    _off += N_c
                    print(f"  [{_dsn}] n_mice={_ds_actual_n}, chunks={N_c}", flush=True)
                assert _off == _total_chunks
                train_meta = {}
                print(f"[multi] Social encoder data from {_multi_mouse_ds}: {len(train_data)} chunks "
                      f"(num_mice_max={num_mice}, num_kp={MD_K_MAX})")
        elif args.dataset in ("calms21", "crim13", "mabe_json", "mouse_lockbox"):
            train_data, train_meta = calms21_train_kps, calms21_train_meta
            _social_per_sample_n_mice = None
            _social_per_sample_present = None
        else:
            train_data, train_meta = load_ethzoom_keypoints(
                pretrain_cache_root, "train", pretrain_ids,
                limit_windows=args.limit_windows,
            )
            _social_per_sample_n_mice = None
            _social_per_sample_present = None

        # Social pretraining uses N=2 and N=3 only (no single-animal data)
        social_animal_scenarios = [int(x) for x in args.social_animal_scenarios.split(",")]
        if multi_collection is not None:
            # Clamp scenarios to actual max mice in multi-mouse datasets
            social_animal_scenarios = [s for s in social_animal_scenarios if s <= num_mice]
            if not social_animal_scenarios:
                social_animal_scenarios = [num_mice]
        print(f"Social pretraining animal scenarios: {social_animal_scenarios}")

        # Create multi-animal dataset (no interpolation for pretraining)
        # per_sample_n_mice ensures zero-padded mouse slots are never selected
        # ── Build the periodic-probe data once, before the loop ───────────
        # Uses the labelled finetune split, which already exists at this point.
        _probe_data = None
        if args.downstream_every > 0:
            try:
                # Subsample by taking a prefix of the sequences and dropping
                # entries that point past it. Entries index samples by
                # position, so a prefix keeps every surviving sample_idx valid.
                def _prefix(kps, entries, labels, cap):
                    if not cap or cap <= 0 or len(kps) <= cap:
                        return kps, entries, labels
                    keep = np.array(
                        [i for i, e in enumerate(entries)
                         if int(e["sample_idx"]) < cap], dtype=np.int64)
                    return (kps[:cap],
                            [entries[i] for i in keep],
                            labels[keep] if labels is not None else None)

                _cap = args.probe_max_samples
                _tr_kps, _tr_ent, _tr_lab = _prefix(
                    calms21_train_kps, calms21_train_entries,
                    calms21_train_labels, _cap)
                _te_kps, _te_ent, _te_lab = _prefix(
                    calms21_test_kps, calms21_test_entries,
                    calms21_test_labels, _cap)

                _pd_train = MultiAnimalDataset(
                    keypoints=_tr_kps, labels=None,
                    num_keypoints=num_keypoints, num_mice=num_mice,
                    animal_scenarios=[num_mice], samples_per_scenario=None,
                    interpolate=True,
                )
                _pd_test = MultiAnimalDataset(
                    keypoints=_te_kps, labels=None,
                    num_keypoints=num_keypoints, num_mice=num_mice,
                    animal_scenarios=[num_mice], samples_per_scenario=None,
                    interpolate=True,
                )
                _probe_data = {
                    "train_ds": _pd_train, "test_ds": _pd_test,
                    "train_meta": calms21_train_meta[:len(_tr_kps)],
                    "test_meta": calms21_test_meta[:len(_te_kps)],
                    "train_entries": _tr_ent, "test_entries": _te_ent,
                    # 1-D class indices, not the (N, n_labels) one-hot array
                    "train_labels": (np.asarray(_tr_lab).argmax(-1)
                                     if np.asarray(_tr_lab).ndim > 1 else _tr_lab),
                    "test_labels": (np.asarray(_te_lab).argmax(-1)
                                    if np.asarray(_te_lab).ndim > 1 else _te_lab),
                    "n_classes": len(_label_names),
                    "label_names": list(_label_names),
                    "num_mice": num_mice,
                }
                print(f"[probe] sequences: train {len(_tr_kps)}/"
                      f"{len(calms21_train_kps)}  test {len(_te_kps)}/"
                      f"{len(calms21_test_kps)}  (cap={_cap or 'none'})")
                print(f"[probe] entries:   train {len(_tr_ent)}  test {len(_te_ent)}")
                print(f"[probe] periodic downstream probe enabled every "
                      f"{args.downstream_every} social epochs "
                      f"({len(_label_names)} classes: {list(_label_names)})")
            except Exception as e:                                    # noqa: BLE001
                print(f"[probe] could not build probe data ({type(e).__name__}: {e}); "
                      f"periodic probing disabled")
                _probe_data = None

        train_dataset = MultiAnimalDataset(
            keypoints=train_data,
            labels=None,
            num_keypoints=num_keypoints,
            num_mice=num_mice,
            animal_scenarios=social_animal_scenarios,
            samples_per_scenario=args.samples_per_scenario,
            interpolate=True,
            per_sample_n_mice=_social_per_sample_n_mice,
            per_sample_present=_social_per_sample_present,
            # The stage-2 objective is pairwise, so chunks with <2 present
            # animals are dropped.
            min_animals=2,
        )

        print(f"Multi-animal dataset: {len(train_dataset)} samples "
              f"({getattr(train_dataset, 'n_dropped', 0)} dropped: "
              f"fewer than 2 animals present)")
        for n in sorted(train_dataset.n_animals_to_indices):
            count = len(train_dataset.n_animals_to_indices[n])
            print(f"  N={n}: {count} samples")

        # Create sampler and dataloader
        sampler = GroupByAnimalCountSampler(
            train_dataset, batch_size=args.batch_size, shuffle=True,
            rank=_DDP_RANK, world_size=_DDP_WORLD, seed=0,
        )
        train_loader = DataLoader(
            train_dataset,
            batch_sampler=sampler,
            collate_fn=collate_same_n,
            num_workers=getattr(args, "num_workers_social", 4),
            pin_memory=True,
        )

        if _DDP_WORLD > 1:
            # Wrap the loss-carrying step module, not the bare model, so the
            # pairwise heads' gradients are synchronised across ranks too
            # (see SocialTrainStep).
            from trainer.social_trainer import SocialTrainStep
            from utils.utils import HoALoss as _HoALoss
            _step = SocialTrainStep(_bare(social_model), _HoALoss()).to(device)
            social_model = nn.parallel.DistributedDataParallel(
                _step, device_ids=[_DDP_LOCAL], output_device=_DDP_LOCAL,
                find_unused_parameters=True,
            )
            print(f"[ddp] rank {_DDP_RANK}/{_DDP_WORLD} wrapped SocialTrainStep "
                  f"on cuda:{_DDP_LOCAL}; {len(sampler)} batches/rank/epoch")

        # Optimizer: all trainable params (excludes frozen individual encoder)
        social_params = [p for p in social_model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(social_params, lr=args.lr_social, weight_decay=args.weight_decay)
        if args.start_epoch_social > 1 and args.social_ckpt is not None \
                and Path(args.social_ckpt).exists():
            _st = torch.load(args.social_ckpt, map_location=device, weights_only=False)
            if isinstance(_st, dict) and "optimizer_state_dict" in _st:
                try:
                    optimizer.load_state_dict(_st["optimizer_state_dict"])
                    print(f"[resume] social optimiser restored from {args.social_ckpt} "
                          f"(saved at epoch {_st.get('epoch', '?')})")
                except Exception as _e:                              # noqa: BLE001
                    print(f"[resume] optimiser state not loadable ({_e}); "
                          f"continuing with fresh moments")
            else:
                print("[resume] checkpoint carries no optimiser state -- Adam "
                      "restarts with zeroed moments")

        # Training loop
        best_loss = float('inf')
        _es2_best, _es2_since = None, 0
        for epoch in range(args.start_epoch_social, args.epochs_social + 1):
            metrics = train_social_encoder_epoch(
                social_model, train_loader, optimizer, device, epoch,
                mask_frac=args.mask_frac_social,
                mask_min_span=args.mask_min_span_social,
                mask_max_span=args.mask_max_span_social,
                subsample=args.social_subsample,
                partner_intervention=args.partner_intervention,
            )

            print(f"\n[Social] Epoch {epoch:4d}/{args.epochs_social}  loss={metrics['total_loss']:.4f}")
            print(f"  FeatHoA: masked={metrics['feat_hoa_masked']:.4f}  unmasked={metrics['feat_hoa_unmasked']:.4f}")
            print(f"  KpDist : masked={metrics['dist_masked']:.4f}  unmasked={metrics['dist_unmasked']:.4f}")

            _wb = {"social/epoch": epoch,
                   "social/train_loss": metrics["total_loss"],
                   "social/lr": optimizer.param_groups[0]["lr"],
                   "social/elapsed_h": WB.elapsed_hours()}
            for k, v in metrics.items():
                if isinstance(v, (int, float)):
                    _wb[f"social/train_{k}"] = v
            _wb.update(WB.model_stats(_bare(social_model).social_encoder, "social"))
            WB.log(_wb)

            # Periodic downstream probe (--downstream-every).
            if (args.downstream_every > 0
                    and _probe_data is not None
                    and (epoch % args.downstream_every == 0 or epoch == args.epochs_social)):
                WB.downstream_probe(
                    _bare(social_model), device, _probe_data,
                    configs=args.downstream_configs,
                    epochs=args.downstream_epochs,
                    epoch_tag=epoch,
                    label_names=_probe_data.get("label_names"),
                    batch_size=args.probe_batch_size,
                )

            # ── Periodic multi-corpus probe (per-frame, cat) + early stopping ─
            # Reports soc_cat and ind+soc_cat. Rank 0 probes; the stop decision
            # is shared with every rank through the all_reduce below.
            if args.fprobe_every > 0 \
                    and (epoch % args.fprobe_every == 0 or epoch == args.epochs_social):
                _stop_flag2 = torch.zeros(1, device=device)
                if _IS_MAIN and _fprobe_cache:
                    import utils.periodic_probe as _PP
                    _core = _bare(social_model)
                    _pm = _PP.run(_fprobe_cache, device, "social",
                                  ind_encoder=_core.individual_encoder,
                                  social_model=_core,
                                  probe_epochs=args.fprobe_epochs,
                                  extract_bs=args.fprobe_extract_bs,
                                  n_train=args.fprobe_n_train,
                                  n_test=args.fprobe_n_test,
                                  epoch=epoch)
                    _pm["probe/epoch"] = epoch
                    _pm["probe/stage"] = 2
                    WB.log(_pm)
                    try:
                        import json as _json
                        with open(args.out_dir / "fprobe_history.jsonl", "a") as _fh:
                            _fh.write(_json.dumps(_pm) + "\n")
                    except Exception as _e:                      # noqa: BLE001
                        print(f"  [fprobe] history write failed: {_e}", flush=True)
                    _sel = _PP.selection_metric(_pm, "social")
                    # Print mean_robust (as in stage 1) and the all-corpora mean.
                    print(f"  [fprobe] ep{epoch} mean soc_cat="
                          f"{_pm.get('probe/mean_robust/soc_cat', float('nan')):.2f}  "
                          f"mean ind+soc_cat="
                          f"{_pm.get('probe/mean_robust/ind+soc_cat', float('nan')):.2f}"
                          f"  (all-corpora: {_pm.get('probe/mean/soc_cat', float('nan')):.2f}"
                          f" / {_pm.get('probe/mean/ind+soc_cat', float('nan')):.2f})",
                          flush=True)
                    if _sel is not None:
                        if _es2_best is None or _sel > _es2_best + args.early_stop_min_delta:
                            _es2_best, _es2_since = _sel, 0
                            torch.save({
                                'epoch': epoch,
                                'social_encoder_state_dict': _core.social_encoder.state_dict(),
                                'input_proj_state_dict': _core.input_proj.state_dict(),
                                'probe_mean': _sel,
                                'args': vars(args),
                            }, args.out_dir / "social_encoder_bestprobe.pt")
                            print(f"  [fprobe] new best mean={_sel:.2f} -> "
                                  f"social_encoder_bestprobe.pt", flush=True)
                        else:
                            _es2_since += args.fprobe_every
                            print(f"  [fprobe] no gain for {_es2_since} epochs "
                                  f"(best {_es2_best:.2f})", flush=True)
                        if args.early_stop_patience > 0 \
                                and _es2_since >= args.early_stop_patience:
                            print(f"\n[early stop] stage 2: probe flat for "
                                  f"{_es2_since} epochs (best {_es2_best:.2f}).",
                                  flush=True)
                            _stop_flag2.fill_(1)
                if _DDP_WORLD > 1:
                    import torch.distributed as _d3
                    _d3.all_reduce(_stop_flag2, op=_d3.ReduceOp.MAX)
                if _stop_flag2.item() > 0:
                    break

            if metrics['total_loss'] < best_loss:
                best_loss = metrics['total_loss']
                torch.save({
                    'epoch': epoch,
                    'social_encoder_state_dict': _bare(social_model).social_encoder.state_dict(),
                    'input_proj_state_dict': _bare(social_model).input_proj.state_dict(),
                    'args': vars(args),
                }, args.out_dir / "social_encoder_best.pt")

            # Periodic snapshots (every --save-every epochs).
            if epoch % args.save_every == 0 or epoch == args.epochs_social:
                _snap = {
                    'epoch': epoch,
                    'social_encoder_state_dict': _bare(social_model).social_encoder.state_dict(),
                    'input_proj_state_dict': _bare(social_model).input_proj.state_dict(),
                    # Full state dict: also covers pairwise_proj /
                    # feature_hoa_head / kp_dist_head, which are siblings of
                    # social_encoder. Read in preference on resume.
                    'model_state_dict': _bare(social_model).state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'args': vars(args),
                }
                torch.save(_snap, args.out_dir / f"social_encoder_epoch{epoch}.pt")
                # Always points at the most recent snapshot, for resuming.
                torch.save(_snap, args.out_dir / "social_encoder_latest.pt")

        # Save final
        torch.save({
            'social_encoder_state_dict': _bare(social_model).social_encoder.state_dict(),
            'input_proj_state_dict': _bare(social_model).input_proj.state_dict(),
            'args': vars(args),
        }, args.out_dir / "social_encoder_final.pt")

    # ==========================================================================
    # 4. Finetuning: Extract Per-Frame Embeddings via _build_ethzoom_entries
    # ==========================================================================
    print("\n" + "="*60)
    print("FINETUNING — extracting embeddings for all splits")
    print("="*60)

    # ── Multi-dataset per-dataset finetune ─────────────────────────────────────
    if multi_collection is not None and not args.skip_downstream:
        mlp_hidden = tuple(int(x) for x in args.mlp_hidden.split(",") if x)

        for ds_name, tr_kps_uni, tr_ann, tr_entries, te_kps_uni, te_ann, te_entries, spec \
                in multi_collection.finetune_splits():
            print(f"\n{'='*60}\nSOCIAL FINETUNE: {ds_name}  (labels={spec.label_names})\n{'='*60}")
            ds_out = args.out_dir / f"finetune_{ds_name}"
            ds_out.mkdir(parents=True, exist_ok=True)

            # Use first spec.n_mice mouse slots from universal space
            _ds_n_mice = spec.n_mice
            _use_social = _ds_n_mice > 1

            def _social_prep(kps_uni, ann, raw_entries):
                N_c, sl = kps_uni.shape[:2]
                # (N, sl, N_MAX, K_MAX, 2) → (N, sl, ds_n_mice * K_MAX * 2)
                flat = kps_uni[:, :, :_ds_n_mice, :, :].reshape(N_c, sl, _ds_n_mice * MD_K_MAX * 2)
                raw = np.array(raw_entries, dtype=np.int64)  # (N_entries, 3)
                sidx = raw[:, 0];  off = raw[:, 2]
                return flat, sidx, off, ann

            tr_flat, tr_sidx, tr_off, tr_a = _social_prep(tr_kps_uni, tr_ann, tr_entries)
            te_flat, te_sidx, te_off, te_a = _social_prep(te_kps_uni, te_ann, te_entries)
            if len(tr_flat) == 0 or len(te_flat) == 0:
                print(f"  [skip] {ds_name}: empty split."); continue

            EMB_CONFIGS = (["raw", "ind_mean", "ind_cat", "soc_mean", "soc_cat", "ind+soc_mean", "ind+soc_cat"]
                           if _use_social else ["raw", "ind_mean", "ind_cat"])

            split_ind, split_soc, split_flat, split_sidx_d, split_off_d, split_ann = {}, {}, {}, {}, {}, {}
            for tag, flat, sidx_l, off_l, ann_l in [
                    ("train", tr_flat, tr_sidx, tr_off, tr_a),
                    ("test",  te_flat, te_sidx, te_off, te_a)]:
                ind_b, soc_b = extract_ind_soc_base(
                    social_model, flat, _ds_n_mice, MD_K_MAX, device, args.batch_size_inference
                )
                split_ind[tag]      = ind_b
                split_soc[tag]      = soc_b
                split_flat[tag]     = flat
                split_sidx_d[tag]   = sidx_l
                split_off_d[tag]    = off_l
                split_ann[tag]      = ann_l

            ds_labels = spec.label_names or [f"label_{i}" for i in range(tr_a.shape[1])]

            for emb_type in EMB_CONFIGS:
                print(f"\n  [{ds_name}] emb_type={emb_type!r}")
                x_parts = {}
                for tag in ("train", "test"):
                    fused = fuse_embeddings(split_ind[tag], split_soc[tag], emb_type)
                    x_mat, keep = build_embedding_matrix(fused, None, (split_sidx_d[tag], split_off_d[tag]))
                    x_parts[tag] = (x_mat[keep], split_ann[tag][keep])

                if len(x_parts["train"][0]) == 0:
                    print("    No valid train embeddings — skip."); continue

                x_tr, y_tr = x_parts["train"]
                x_te, y_te = x_parts["test"]
                x_mean = x_tr.mean(0);  x_std = x_tr.std(0) + 1e-8
                x_tr_n = (x_tr - x_mean) / x_std;  x_te_n = (x_te - x_mean) / x_std

                if spec.mutually_exclusive:
                    clf = build_classifier(x_tr.shape[1], len(ds_labels), args.classifier,
                                           mlp_hidden, args.mlp_style).to(device)
                    opt = torch.optim.Adam(clf.parameters(), lr=args.lr_mlp,
                                           weight_decay=args.weight_decay)
                    y_int = torch.from_numpy(y_tr.argmax(1)).long()
                    class_counts = torch.bincount(y_int, minlength=len(ds_labels)).float().clamp(min=1)
                    class_weights = (class_counts.sum() / (len(ds_labels) * class_counts)).to(device)
                    loss_fn = nn.CrossEntropyLoss(weight=class_weights)
                    ld = DataLoader(TensorDataset(torch.from_numpy(x_tr_n).float(), y_int),
                                    batch_size=args.batch_size, shuffle=True)
                    clf.train()
                    for ep in range(1, args.epochs_individual + 1):
                        for xb, yb in ld:
                            opt.zero_grad()
                            loss_fn(clf(xb.to(device)), yb.to(device)).backward()
                            opt.step()
                    probs = predict_probabilities_softmax(clf, x_te_n, args.batch_size, device)
                    preds = argmax_to_onehot(probs).astype(np.int64)
                    compute_f1_per_class(y_te, preds, f"{ds_name}/{emb_type}", ds_labels)
                    torch.save(clf.state_dict(), ds_out / f"clf_{emb_type.replace('+','_')}.pt")
                else:
                    clf = train_fused_classifier(
                        x_tr_n, y_tr, None, None, x_te_n, y_te, ds_labels,
                        args.classifier, mlp_hidden, args.mlp_style,
                        args.epochs_individual, args.batch_size, args.lr_mlp,
                        args.weight_decay, args.pred_threshold, device,
                    )
                    torch.save(clf.state_dict(), ds_out / f"clf_{emb_type.replace('+','_')}.pt")

        return  # multi-dataset finetune done
    # ── end multi-dataset social finetune ──────────────────────────────────────

    if args.dataset == "mabe":
        finetune_index = load_index(args.finetune_stage_dir)
        label_names = finetune_index.get("label_names") or []
        finetune_splits = load_splits(args.finetune_split_file)
        _calms21_split_data: Dict[str, Any] = {}
    else:
        _calms21_split_data = {
            "train": (calms21_train_kps, calms21_train_meta,
                      calms21_train_entries, calms21_train_labels),
            "test":  (calms21_test_kps,  calms21_test_meta,
                      calms21_test_entries,  calms21_test_labels),
        }
    print(f"Label names: {label_names}")

    mlp_hidden = tuple(int(x) for x in args.mlp_hidden.split(",") if x)
    num_tasks  = len(label_names)

    # Track best classifier for visualization (populated by Section 5, or loaded in Section 6)
    classifier:        Optional[nn.Module]   = None
    best_clf_emb_type: Optional[str]         = None
    best_clf_test_f1:  float                 = -1.0
    x_mean_cls_final:  Optional[np.ndarray]  = None
    x_std_cls_final:   Optional[np.ndarray]  = None

    all_fused_embs: Dict[str, np.ndarray] = {}

    if args.skip_downstream:
        print("\nSkipping downstream embedding extraction and classifier training (--skip-downstream).")
        if args.viz_emb_type is None:
            print("  WARNING: --viz-emb-type not set; GIF generation will be skipped unless a "
                  "classifier can be loaded.")
    else:
        # Storage for base embeddings and per-split bookkeeping (computed once)
        split_ind_base: Dict[str, torch.Tensor] = {}   # (N, M, W, D)
        split_soc_base: Dict[str, torch.Tensor] = {}   # (N, M, W, D)
        split_raw_x:    Dict[str, np.ndarray]   = {}   # (N_entries_valid, M*K*4)  raw baseline features
        split_meta:     Dict[str, Any] = {}
        split_entries_raw: Dict[str, list] = {}
        split_keep_mask:   Dict[str, np.ndarray] = {}
        split_valid_mask:  Dict[str, np.ndarray] = {}
        split_y:           Dict[str, np.ndarray] = {}   # (N_frames, C) sanitized labels
        split_entries_valid: Dict[str, list] = {}

        for split_name in ("train", "val", "test"):
            if args.dataset in ("calms21", "crim13", "mabe_json", "mouse_lockbox"):
                if split_name not in _calms21_split_data:
                    continue
                keypoints, meta, entries, label_array = _calms21_split_data[split_name]
            else:
                split_ids = finetune_splits.get(split_name, [])
                if not split_ids:
                    continue
                entries, _, label_array = _build_ethzoom_entries(finetune_cache_root, split_name)
                keypoints, meta = load_ethzoom_keypoints(
                    finetune_cache_root, split_name, split_ids,
                    limit_windows=args.limit_windows,
                    interpolate=True,
                )

            if len(entries) == 0:
                print(f"  No valid entries for {split_name}, skipping.")
                continue

            print(f"\nProcessing {split_name} split...")
            print(f"  Keypoints: {keypoints.shape}  |  per-frame entries: {len(entries)}")

            # Extract ind and soc base embeddings once
            ind_base, soc_base = extract_ind_soc_base(
                social_model, keypoints, num_mice, num_keypoints, device,
                batch_size=args.batch_size_inference,
            )
            split_ind_base[split_name] = ind_base
            split_soc_base[split_name] = soc_base
            split_meta[split_name]     = meta
            split_entries_raw[split_name] = entries

            # Also store ind+soc fused for visualization
            all_fused_embs[split_name] = fuse_embeddings(ind_base, soc_base, "ind+soc").numpy()

            # Compute keep_mask and valid_mask once (same for all emb types)
            dummy_embs = ind_base.mean(dim=1)   # (N, W, D) — shape sufficient for offset lookup
            _, keep_mask = build_embedding_matrix(dummy_embs, meta, entries)
            y_per_frame  = label_array[keep_mask]

            if keep_mask.sum() == 0:
                print(f"  No valid per-frame matches for {split_name}, skipping.")
                continue
            print(f"  Per-frame matched: {keep_mask.sum()} / {len(entries)}")

            y_clean, valid = sanitize_labels(y_per_frame, "any")
            split_keep_mask[split_name]    = keep_mask
            split_valid_mask[split_name]   = valid
            split_y[split_name]            = y_clean
            entries_kept = [entries[i] for i in np.where(keep_mask)[0]]
            split_entries_valid[split_name] = [entries_kept[i] for i in np.where(valid)[0]]
            print(f"  Valid frames for classifier: {valid.sum()} / {keep_mask.sum()}")

            # Raw baseline features: (N_entries_valid, M*K*4) — no encoder
            raw_mat, _ = build_raw_feature_matrix(
                keypoints, num_mice, num_keypoints,
                args.window_size, args.window_stride,
                meta, entries,
            )
            split_raw_x[split_name] = raw_mat[keep_mask][valid]

        # ==========================================================================
        # 5. Train Classifier for Each Embedding Configuration
        # ==========================================================================
        if "train" not in split_y:
            raise RuntimeError("No training data found for classifier.")

        y_train   = split_y["train"]
        num_tasks = y_train.shape[1]

        mlp_hidden = tuple(int(x) for x in args.mlp_hidden.split(",") if x)

        # Mouse lockbox is single-mouse: no social encoder, only individual embeddings
        if args.dataset == "mouse_lockbox":
            EMB_CONFIGS = ["raw", "ind_mean", "ind_cat"]
        else:
            EMB_CONFIGS = ["raw", "ind_mean", "ind_cat", "soc_mean", "soc_cat", "ind+soc_mean", "ind+soc_cat"]
        if args.emb_configs:
            _want = [e for e in EMB_CONFIGS if e in args.emb_configs]
            _drop = [e for e in args.emb_configs if e not in EMB_CONFIGS]
            if _drop:
                print(f"  [emb-configs] requested but unavailable here: {_drop}")
            if _want:
                EMB_CONFIGS = _want
                print(f"  [emb-configs] restricted to: {EMB_CONFIGS}")
        all_config_metrics: Dict[str, Dict[str, Any]] = {}  # emb_type -> split_name -> metrics

        # Track best classifier by test mean F1 for visualization
        classifier = None
        best_clf_emb_type: Optional[str]      = None
        best_clf_test_f1:  float              = -1.0
        x_mean_cls_final: Optional[np.ndarray] = None
        x_std_cls_final:  Optional[np.ndarray] = None

        from torch.utils.data import TensorDataset

        for emb_type in EMB_CONFIGS:
            print(f"\n{'='*60}")
            print(f"CLASSIFIER: emb_type={emb_type!r}  arch={args.classifier!r}")
            print(f"{'='*60}")

            # Build per-frame feature matrices for this emb type
            split_x: Dict[str, np.ndarray] = {}
            if emb_type == "raw":
                for sn in ("train", "val", "test"):
                    if sn in split_raw_x:
                        split_x[sn] = split_raw_x[sn]
            else:
                for sn in ("train", "val", "test"):
                    if sn not in split_ind_base:
                        continue
                    embs = fuse_embeddings(split_ind_base[sn], split_soc_base[sn], emb_type)
                    x_mat, _ = build_embedding_matrix(embs, split_meta[sn], split_entries_raw[sn])
                    km = split_keep_mask[sn]
                    vm = split_valid_mask[sn]
                    split_x[sn] = x_mat[km][vm]

            if "train" not in split_x:
                print("  No training features — skipping.")
                continue

            x_train = split_x["train"]
            feat_dim = x_train.shape[1]
            print(f"  Input dim: {feat_dim}  |  Training frames: {len(x_train)}")

            x_mean = x_train.mean(axis=0)
            x_std  = x_train.std(axis=0) + 1e-8
            x_train_norm = (x_train - x_mean) / x_std

            clf = build_classifier(feat_dim, num_tasks, args.classifier, mlp_hidden, args.mlp_style).to(device)
            opt = torch.optim.Adam(clf.parameters(), lr=args.lr_mlp, weight_decay=args.weight_decay_mlp)

            # CalMS21: mutually exclusive classes → CrossEntropyLoss on integer targets
            # MABe: independent binary tasks → BCEWithLogitsLoss with class weights
            if args.dataset == "mabe_json":
                mutually_exclusive = _json_mutually_exclusive
            else:
                mutually_exclusive = (args.dataset in ("calms21", "crim13"))

            # For mabe_json datasets with variable mouse counts: train one classifier per n_mice group
            if args.dataset == "mabe_json" and _has_variable_mice:
                # Build per-entry n_mice arrays aligned with split_x entries
                _per_n_mice_entry: Dict[str, np.ndarray] = {}
                for sn in ("train", "val", "test"):
                    if sn not in split_x:
                        continue
                    raw_nm = np.array(_train_entry_n_mice if sn == "train" else _test_entry_n_mice)
                    km = split_keep_mask.get(sn)
                    vm = split_valid_mask.get(sn)
                    if km is not None and vm is not None:
                        _per_n_mice_entry[sn] = raw_nm[km][vm]
                    elif km is not None:
                        _per_n_mice_entry[sn] = raw_nm[km]

                _unique_n = sorted(set(v for arr in _per_n_mice_entry.values() for v in arr.tolist()))
                clfs_by_n: Dict[int, Any] = {}
                for n_val in _unique_n:
                    tr_nm_mask = _per_n_mice_entry.get("train", np.array([])) == n_val
                    if not tr_nm_mask.any():
                        continue
                    x_tr_n = split_x["train"][tr_nm_mask]
                    y_tr_n = split_y["train"][tr_nm_mask]
                    x_mean_n = x_tr_n.mean(axis=0)
                    x_std_n  = x_tr_n.std(axis=0) + 1e-8
                    clf_n = build_classifier(feat_dim, num_tasks, args.classifier, mlp_hidden, args.mlp_style).to(device)
                    opt_n = torch.optim.Adam(clf_n.parameters(), lr=args.lr_mlp, weight_decay=args.weight_decay_mlp)
                    if mutually_exclusive:
                        loss_fn_n: nn.Module = nn.CrossEntropyLoss()
                        ds_n = TensorDataset(
                            torch.from_numpy((x_tr_n - x_mean_n) / x_std_n).float(),
                            torch.from_numpy(y_tr_n.argmax(axis=1)).long(),
                        )
                    else:
                        pc = y_tr_n.sum(axis=0).clip(1)
                        nc = (len(y_tr_n) - y_tr_n.sum(axis=0)).clip(1)
                        loss_fn_n = nn.BCEWithLogitsLoss(pos_weight=torch.from_numpy(nc / pc).float().to(device))
                        ds_n = TensorDataset(
                            torch.from_numpy((x_tr_n - x_mean_n) / x_std_n).float(),
                            torch.from_numpy(y_tr_n).float(),
                        )
                    ldr_n = DataLoader(ds_n, batch_size=args.batch_size_mlp, shuffle=True, drop_last=False)
                    clf_n.train()
                    for epoch in range(1, args.epochs_mlp + 1):
                        for xb, yb in ldr_n:
                            xb, yb = xb.to(device), yb.to(device)
                            opt_n.zero_grad()
                            loss_fn_n(clf_n(xb), yb).backward()
                            opt_n.step()
                    _clf_tag_n = emb_type.replace("+", "_")
                    torch.save(clf_n.state_dict(), args.out_dir / f"classifier_{_clf_tag_n}_n{n_val}.pt")
                    clfs_by_n[n_val] = (clf_n, x_mean_n, x_std_n)

                # Joint evaluation across all n_mice groups
                clf_n_config_metrics: Dict[str, Any] = {}
                for sn in ("train", "val", "test"):
                    if sn not in split_x:
                        continue
                    all_preds = np.zeros((len(split_x[sn]), num_tasks), dtype=np.int64)
                    for n_val, (clf_n, x_mean_n, x_std_n) in clfs_by_n.items():
                        nm_mask = _per_n_mice_entry.get(sn, np.array([])) == n_val
                        if not nm_mask.any():
                            continue
                        x_nm = (split_x[sn][nm_mask] - x_mean_n) / x_std_n
                        clf_n.eval()
                        if mutually_exclusive:
                            p = predict_probabilities_softmax(clf_n, x_nm, args.batch_size_mlp, device)
                            all_preds[nm_mask] = argmax_to_onehot(p)
                        else:
                            p = predict_probabilities(clf_n, x_nm, args.batch_size_mlp, device)
                            all_preds[nm_mask] = threshold_predictions(p, args.pred_threshold)
                    m = compute_f1_per_class(split_y[sn], all_preds, sn, label_names, verbose=False)
                    clf_n_config_metrics[sn] = {"mean_f1": m["mean_f1"], "confusion": m["confusion_per_class"]}

                    # Per-N breakdown: score each n_mice group on its own
                    # subset (the joint metric above pools all groups).
                    per_n = {}
                    for n_val in sorted(clfs_by_n):
                        nm = _per_n_mice_entry.get(sn, np.array([])) == n_val
                        if not nm.any():
                            continue
                        m_n = compute_f1_per_class(split_y[sn][nm], all_preds[nm],
                                                   f"{sn}_n{n_val}", label_names,
                                                   verbose=False)
                        per_n[f"n{n_val}"] = {"mean_f1": float(m_n["mean_f1"]),
                                              "n_windows": int(nm.sum())}
                        print(f"    [per-N] {emb_type:<14} {sn:<5} n_mice={n_val}  "
                              f"macro_F1={m_n['mean_f1']*100:6.2f}  "
                              f"({int(nm.sum()):,} windows)")
                    clf_n_config_metrics[sn]["per_n"] = per_n
                all_config_metrics[emb_type] = clf_n_config_metrics
                continue  # skip the single-classifier training below for this emb_type

            if mutually_exclusive:
                loss_fn = nn.CrossEntropyLoss()
                y_train_int = torch.from_numpy(y_train.argmax(axis=1)).long()
                train_ds_cls = TensorDataset(
                    torch.from_numpy(x_train_norm).float(),
                    y_train_int,
                )
            else:
                pos_counts = y_train.sum(axis=0).clip(1)
                neg_counts = (len(y_train) - y_train.sum(axis=0)).clip(1)
                pos_weight = torch.from_numpy(neg_counts / pos_counts).float().to(device)
                loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
                train_ds_cls = TensorDataset(
                    torch.from_numpy(x_train_norm).float(),
                    torch.from_numpy(y_train).float(),
                )

            train_ldr_cls = DataLoader(train_ds_cls, batch_size=args.batch_size_mlp, shuffle=True, drop_last=False)

            clf.train()
            for epoch in range(1, args.epochs_mlp + 1):
                _tloss, _cnt = 0.0, 0
                for xb, yb in train_ldr_cls:
                    xb, yb = xb.to(device), yb.to(device)
                    opt.zero_grad()
                    loss = loss_fn(clf(xb), yb)
                    loss.backward()
                    opt.step()
                    _tloss += loss.item() * xb.size(0)
                    _cnt   += xb.size(0)
                if epoch == 1 or epoch % 50 == 0 or epoch == args.epochs_mlp:
                    print(f"  [epoch {epoch:4d}] loss={_tloss / max(_cnt,1):.4f}")

            clf_tag = emb_type.replace("+", "_")
            torch.save(clf.state_dict(), args.out_dir / f"classifier_{clf_tag}.pt")
            np.savez(args.out_dir / f"classifier_{clf_tag}_norm.npz", x_mean=x_mean, x_std=x_std)

            clf.eval()
            config_metrics: Dict[str, Any] = {}
            for sn in ("train", "val", "test"):
                if sn not in split_x:
                    continue
                x_norm = (split_x[sn] - x_mean) / x_std
                if mutually_exclusive:
                    probs = predict_probabilities_softmax(clf, x_norm, args.batch_size_mlp, device)
                    preds = argmax_to_onehot(probs)
                else:
                    probs = predict_probabilities(clf, x_norm, args.batch_size_mlp, device)
                    preds = threshold_predictions(probs, args.pred_threshold)
                m = compute_f1_per_class(split_y[sn], preds, sn, label_names, verbose=False)
                config_metrics[sn] = {"mean_f1": m["mean_f1"], "confusion": m["confusion_per_class"]}

            all_config_metrics[emb_type] = config_metrics

            # Keep the classifier with the highest test mean F1 for visualization
            test_f1 = config_metrics.get("test", {}).get("mean_f1", -1.0)
            if test_f1 > best_clf_test_f1:
                best_clf_test_f1   = test_f1
                best_clf_emb_type  = emb_type
                classifier         = clf
                x_mean_cls_final   = x_mean
                x_std_cls_final    = x_std

        print(f"\nBest config for GIF visualization: {best_clf_emb_type!r}  (test mean F1={best_clf_test_f1:.4f})")

        # Write the metrics to disk.
        try:
            import json as _json
            _out = args.out_dir / "downstream_metrics.json"
            with open(_out, "w") as _f:
                _json.dump(all_config_metrics, _f, indent=2, default=float)
            print(f"[metrics] wrote {_out}")
        except Exception as _e:                                   # noqa: BLE001
            print(f"[metrics] WARNING: could not write metrics json: {_e}")

        # ==========================================================================
        # Final Results Table — all embedding configs
        # ==========================================================================
        print("\n" + "="*80)
        print("RESULTS TABLE — per embedding config, per-frame labels")
        print("="*80)

        _hdr = f"{'Config':<12} {'Task':<22} {'Split':<6} {'F1':>7}  {'TP':>6}  {'FP':>6}  {'TN':>6}  {'FN':>6}"
        print(_hdr)
        _sep = "-" * len(_hdr)

        for emb_type in EMB_CONFIGS:
            if emb_type not in all_config_metrics:
                continue
            print(_sep)
            config_metrics = all_config_metrics[emb_type]
            for task_name in label_names:
                for si, sn in enumerate(["train", "val", "test"]):
                    if sn not in config_metrics:
                        continue
                    _cm  = config_metrics[sn]["confusion"]
                    if task_name not in _cm:
                        continue
                    _m   = _cm[task_name]
                    _cfg = emb_type if (si == 0 and task_name == label_names[0]) else ""
                    _tsk = task_name if si == 0 else ""
                    print(f"{_cfg:<12} {_tsk:<22} {sn:<6} {_m.get('f1',0.0):>7.4f}  "
                          f"{_m['TP']:>6d}  {_m['FP']:>6d}  {_m['TN']:>6d}  {_m['FN']:>6d}")

            # Mean F1 summary row
            print(f"{'':12} {'mean F1':<22}", end="")
            for sn in ["train", "val", "test"]:
                if sn in config_metrics:
                    print(f" {sn}={config_metrics[sn]['mean_f1']:.4f}", end="")
            print()

        print(_sep)
        print("="*80)

    # ==========================================================================
    # 6. Visualization (Optional)
    # ==========================================================================
    if args.generate_gifs:
        print("\n" + "="*60)
        print("GENERATING VISUALIZATIONS")
        print("="*60)

        gif_out = args.gif_output_dir or (args.out_dir / "social_gifs")
        gif_out.mkdir(parents=True, exist_ok=True)

        if args.dataset in ("calms21", "crim13", "mabe_json", "mouse_lockbox"):
            # CalMS21/CRIM13/lockbox: always use test split; skeleton defined by keypoint order
            _CALMS21_SKELETON = [(0,1),(0,2),(1,3),(2,3),(3,4),(3,5),(4,6),(5,6)]
            viz_kps        = calms21_test_kps
            viz_entries    = calms21_test_entries
            viz_labels     = calms21_test_labels.astype(np.float32)
            viz_meta       = calms21_test_meta
            viz_skeleton   = _CALMS21_SKELETON
            print(f"Using {args.dataset.upper()} test split for visualization")
        else:
            _fused = all_fused_embs if not args.skip_downstream else {}
            viz_split    = "test" if ("test" in _fused or args.skip_downstream) else ("val" if "val" in _fused else "train")
            print(f"Using {viz_split} split for visualization")
            viz_kps, viz_meta = load_ethzoom_keypoints(
                finetune_cache_root, viz_split, finetune_splits.get(viz_split, []),
                limit_windows=args.limit_windows, interpolate=True,
            )
            viz_entries, _, viz_labels_raw = _build_ethzoom_entries(finetune_cache_root, viz_split)
            viz_labels, _ = sanitize_labels(viz_labels_raw, "all")
            viz_skeleton = None  # use default MABe skeleton

        # If --viz-emb-type is set, load that classifier from disk (overrides best-by-F1)
        if args.viz_emb_type is not None:
            viz_emb_type_use = args.viz_emb_type
            clf_tag = viz_emb_type_use.replace("+", "_")
            clf_ckpt   = args.out_dir / f"classifier_{clf_tag}.pt"
            norm_ckpt  = args.out_dir / f"classifier_{clf_tag}_norm.npz"
            if clf_ckpt.exists() and norm_ckpt.exists():
                print(f"Loading classifier for emb_type={viz_emb_type_use!r} from {clf_ckpt}")
                # Determine input dim from saved norm stats (x_mean shape = (feat_dim,))
                norm_data  = np.load(norm_ckpt)
                _feat_dim  = norm_data["x_mean"].shape[0]
                x_mean_cls_final = norm_data["x_mean"]
                x_std_cls_final  = norm_data["x_std"]
                classifier = build_classifier(_feat_dim, num_tasks, args.classifier, mlp_hidden, args.mlp_style).to(device)
                classifier.load_state_dict(torch.load(clf_ckpt, map_location=device))
                classifier.eval()
                best_clf_emb_type = viz_emb_type_use
            else:
                print(f"  WARNING: classifier files not found for {viz_emb_type_use!r} — falling back to best-by-F1.")

        if classifier is None:
            print("  No classifier available — skipping GIF generation.")
        else:
            # Load kp_recon_head if the checkpoint was saved during pretraining
            recon_kps_raw = None
            kp_recon_ckpt = args.out_dir / "kp_recon_head_best.pt"
            if kp_recon_ckpt.exists():
                print(f"Loading kp_recon_head from {kp_recon_ckpt} ...")
                concat_dim_viz = args.hidden_dim * args.num_stages
                kp_recon_head_viz = nn.Linear(
                    concat_dim_viz, args.window_size * num_keypoints * 2
                ).to(device)
                kp_recon_head_viz.load_state_dict(
                    torch.load(kp_recon_ckpt, map_location=device)
                )
                recon_kps_raw = _compute_recon_keypoints(
                    individual_encoder, kp_recon_head_viz, viz_kps,
                    num_mice, num_keypoints,
                    args.window_size, args.window_stride,
                    device, batch_size=args.batch_size_inference,
                )
                print(f"  Reconstructed keypoints: {recon_kps_raw.shape}")
            else:
                print("  kp_recon_head_best.pt not found — skipping reconstruction panel.")

            # Extract features for viz entries using the best config
            print(f"Extracting features for visualization (config={best_clf_emb_type!r})...")
            if best_clf_emb_type == "raw":
                viz_embs_mat, viz_keep = build_raw_feature_matrix(
                    viz_kps, num_mice, num_keypoints,
                    args.window_size, args.window_stride,
                    viz_meta, viz_entries,
                )
            else:
                viz_ind_base, viz_soc_base = extract_ind_soc_base(
                    social_model, viz_kps, num_mice, num_keypoints, device,
                    batch_size=args.batch_size_inference,
                )
                viz_embs = fuse_embeddings(viz_ind_base, viz_soc_base, best_clf_emb_type)
                viz_embs_mat, viz_keep = build_embedding_matrix(viz_embs, viz_meta, viz_entries)
            all_viz_probs = np.full((len(viz_entries), num_tasks), np.nan)
            if viz_keep.sum() > 0:
                x_viz_norm = (viz_embs_mat[viz_keep] - x_mean_cls_final) / x_std_cls_final
                if args.dataset in ("calms21", "crim13", "mabe_json", "mouse_lockbox"):
                    all_viz_probs[viz_keep] = predict_probabilities_softmax(
                        classifier, x_viz_norm, args.batch_size_mlp, device
                    )
                else:
                    all_viz_probs[viz_keep] = predict_probabilities(
                        classifier, x_viz_norm, args.batch_size_mlp, device
                    )

            # Convert probabilities to binary predictions matching the evaluation path,
            # so the GIF shows exactly the same labels that were scored.
            all_viz_preds = np.full((len(viz_entries), num_tasks), np.nan)
            valid = ~np.any(np.isnan(all_viz_probs), axis=1)
            if valid.any():
                if args.dataset in ("calms21", "crim13", "mabe_json", "mouse_lockbox"):
                    # Mutually exclusive: argmax always assigns exactly one label per frame
                    all_viz_preds[valid] = argmax_to_onehot(all_viz_probs[valid])
                else:
                    # Multi-label: independent threshold per class
                    all_viz_preds[valid] = (
                        all_viz_probs[valid] >= args.pred_threshold
                    ).astype(float)

            generate_social_visualization_gif(
                keypoints_raw  = viz_kps,
                entries        = viz_entries,
                label_array    = viz_labels,
                pred_probs     = all_viz_preds,
                meta           = viz_meta,
                label_names    = label_names,
                out_dir        = gif_out,
                num_mice       = num_mice,
                num_keypoints  = num_keypoints,
                fps            = args.gif_fps,
                max_frames     = seq_len,
                num_samples    = args.num_gif_samples,
                skeleton       = viz_skeleton,
                pred_threshold = 0.5,
                recon_kps_raw  = recon_kps_raw,
            )
            print(f"Saved visualizations to: {gif_out}")

    print("\n" + "="*60)
    print("TRAINING COMPLETE")
    print(f"Output directory: {args.out_dir}")
    print("="*60)

    WB.finish()


if __name__ == "__main__":
    main()