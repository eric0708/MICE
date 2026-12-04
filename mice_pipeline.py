#!/usr/bin/env python3
"""
Single-corpus data loading helpers and training pipeline for the
Progressive Attention Multi-Scale Model.

This model uses:
- Progressive windowed attention (local → medium → global across layers)
- Reconstruction using concatenated embeddings from layers 4, 8, 12
- Global HoA prediction on the last layer only

Includes both pretraining and finetuning phases. train_mice.py imports its
data loading, embedding and classifier utilities from this module.
"""

import argparse
import itertools
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import sys
import io

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, TensorDataset
from tqdm import tqdm
from sklearn.metrics import f1_score

# Visualization imports
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import imageio
import imageio.v3 as iio

# `bams` (github.com/nerdslab/bams) supplies KeypointsDataset, used only by the
# single-corpus path. It is optional: if it is not installed, a stub is bound
# that raises only when that path is used.
try:
    from bams.data import KeypointsDataset
except ImportError as _bams_err:                       # pragma: no cover
    _BAMS_IMPORT_ERROR = _bams_err

    class KeypointsDataset:                            # type: ignore[no-redef]
        """Placeholder raising at construction, not at import."""

        def __init__(self, *_a, **_k):
            raise ImportError(
                "bams.data.KeypointsDataset is required for the single-corpus "
                "legacy path (--dataset calms21 / mabe) but is not installed.\n"
                "  pip install git+https://github.com/nerdslab/bams.git\n"
                "MICE multi-corpus pretraining (--dataset multi) does NOT need "
                f"it.\nOriginal error: {_BAMS_IMPORT_ERROR}"
            )

from utils.utils import HoALoss

# Import Progressive Model
from model.progressive_attention_model import ProgressiveMultiScaleModel

# Multi-dataset support
from dataset.multi_dataset_loader import (
    add_multi_dataset_args, build_collection_from_args,
    MultiDatasetCollection, N_MAX as MD_N_MAX, K_MAX as MD_K_MAX,
)


# =============================================================================
# CalMS21 dataset support
# =============================================================================
_CALMS21_IMG_W = 1024.0
_CALMS21_IMG_H = 570.0
_CALMS21_LABEL_NAMES = ["attack", "investigation", "mount", "other"]
_CALMS21_NUM_MICE = 2
_CALMS21_NUM_KP   = 7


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
    """Load a CalMS21-format JSON file (works for CalMS21, CRIM13 MABe, etc.)."""
    print(f"  Loading JSON: {json_path}  (this may take a minute for large files)")
    with open(json_path, "r") as f:
        data = json.load(f)
    annotator_data = data["annotator-id_0"]
    first_seq = next(iter(annotator_data.values()))
    vocab: Dict[str, int] = first_seq["metadata"]["vocab"]
    n_mice_global: int = first_seq["metadata"].get("n_mice", 2)
    mutually_exclusive: bool = first_seq["metadata"].get("mutually_exclusive", True)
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


def _build_calms21_split(
    seq_names: List[str],
    mouse_data: Dict,
    labels_data: Dict,
    seq_len: int,
    window_size: int,
    window_stride: int,
    label_names=None,
    img_w=_CALMS21_IMG_W,
    img_h=_CALMS21_IMG_H,
    num_mice=_CALMS21_NUM_MICE,
    num_keypoints=_CALMS21_NUM_KP,
    actual_n_mice_map: Optional[Dict[str, int]] = None,
) -> Tuple[np.ndarray, np.ndarray, List[Dict], List[Dict], List[int]]:
    """Segment CalMS21 sequences into fixed-length chunks.

    Each sequence is cut into non-overlapping chunks of `seq_len` frames.
    Keypoints are normalised to [0, 1] using the original image dimensions.

    Returns:
        keypoints   : (N_chunks, seq_len, 2*7*2)  float32, NaN where missing
        label_array : (N_entries, 4)              float32 label at each window
        entries     : list of {cache_path, sample_idx, offset, ds_stride}
        meta        : list of {cache_path, sample_idx}
        entry_n_mice_list : list of int, actual n_mice per entry
    """
    if label_names is None:
        label_names = _CALMS21_LABEL_NAMES
    mid = window_size // 2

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
        labels_seq = np.zeros((T, len(label_names)), dtype=np.float32)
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
                f_mid = w * window_stride + mid
                entries.append({
                    "cache_path": seq_name,
                    "sample_idx": chunk_idx,
                    "offset":     w,
                    "ds_stride":  1,
                })
                entry_n_mice_list.append(seq_actual_n)
            chunk_idx += 1

    keypoints   = np.stack(chunks_kps)    # (N_chunks, seq_len, 28)
    lbl_chunks  = np.stack(chunks_labels) # (N_chunks, seq_len, 4)

    # One label per entry: mid-frame of that window
    label_array = np.zeros((len(entries), len(label_names)), dtype=np.float32)
    ei = 0
    for ci in range(len(chunks_kps)):
        W = (seq_len - window_size) // window_stride + 1
        for w in range(W):
            f_mid = w * window_stride + mid
            label_array[ei] = lbl_chunks[ci, f_mid]
            ei += 1

    return keypoints, label_array, entries, meta, entry_n_mice_list


def predict_probabilities_softmax(
    clf: nn.Module, x: np.ndarray, batch_size: int, device: torch.device
) -> np.ndarray:
    """Like predict_probabilities but applies softmax — for mutually exclusive classes."""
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


# -----------------------------------------------------------------------------
# Data Loading Utilities
# -----------------------------------------------------------------------------

def load_index(stage_dir: Path) -> Dict[str, Any]:
    index_path = stage_dir / "training_index.json"
    if not index_path.exists():
        raise FileNotFoundError(index_path)
    with open(index_path, "r") as f:
        return json.load(f)


def load_splits(split_file: Path) -> Dict[str, List[str]]:
    with open(split_file, "r") as f:
        data = json.load(f)
    splits = data.get("splits", data)
    if not isinstance(splits, dict):
        raise ValueError("Split file must contain a dict with train/val/test keys.")
    missing = [k for k in ("train", "val", "test") if k not in splits]
    if missing:
        raise ValueError(f"Split file missing keys: {missing}")
    return {k: list(splits.get(k, [])) for k in ("train", "val", "test")}


def collect_split_ids(splits: Dict[str, List[str]], split_name: str) -> List[str]:
    if split_name == "all":
        ids: List[str] = []
        for name in ("train", "val", "test"):
            ids.extend(splits.get(name, []))
        return ids
    if split_name not in splits:
        raise ValueError(f"Unknown split name: {split_name}")
    return splits[split_name]


def _apply_mask_to_keypoints(kps_frames: np.ndarray, mask) -> np.ndarray:
    if mask is None:
        return kps_frames
    if torch.is_tensor(mask):
        mask = mask.cpu().numpy()
    if mask.ndim == 2:
        if mask.shape[:2] == kps_frames.shape[:2]:
            mask_t = mask
        elif mask.T.shape[:2] == kps_frames.shape[:2]:
            mask_t = mask.T
        else:
            return kps_frames
    else:
        mask_t = mask
        if mask_t.shape[:2] != kps_frames.shape[:2]:
            return kps_frames
    if np.any(~mask_t):
        kps_frames = kps_frames.copy()
        kps_frames[~mask_t] = np.nan
    return kps_frames


def interpolate_missing_keypoints(kps: np.ndarray) -> np.ndarray:
    """
    Interpolate missing keypoints (frames where all keypoints are 0 or NaN).
    kps: (T, K*2) or (T, M, K, 2)
    """
    # If Input is (T, M, K, C), interpolate each mouse independently
    if kps.ndim == 4:
        T, M, K, C = kps.shape
        out = kps.copy()
        for m in range(M):
            # Extract data for this mouse: (T, K, C) -> Flatten to (T, K*C)
            m_data = kps[:, m].reshape(T, -1)
            
            # Identify invalid frames for THIS mouse
            is_nan = np.isnan(m_data).any(axis=1)
            is_zero = (np.abs(m_data).sum(axis=1) < 1e-6)
            invalid = is_nan | is_zero
            
            if not np.any(invalid):
                continue
                
            valid_idx = np.where(~invalid)[0]
            if len(valid_idx) == 0:
                continue
                
            # Interpolate
            x_all = np.arange(T)
            # Create a working copy for this mouse's flattened data
            out_m_flat = out[:, m].reshape(T, -1)
            
            for d in range(m_data.shape[1]):
                y_valid = m_data[valid_idx, d]
                out_m_flat[:, d] = np.interp(x_all, valid_idx, y_valid)
            
            # Assign back
            out[:, m] = out_m_flat.reshape(T, K, C)
        return out

    orig_shape = kps.shape
    T = kps.shape[0]
    
    # Flatten to (T, D)
    flat_kps = kps.reshape(T, -1)
    
    # Identify invalid frames: where all coordinates are 0 or NaN
    # We assume if the sum of absolute values is close to 0, it's missing (or if nan)
    is_nan = np.isnan(flat_kps).any(axis=1)
    is_zero = (np.abs(flat_kps).sum(axis=1) < 1e-6)
    invalid_mask = is_nan | is_zero
    
    if not np.any(invalid_mask):
        return kps
        
    flat_kps_out = flat_kps.copy()
    valid_indices = np.where(~invalid_mask)[0]
    
    if len(valid_indices) == 0:
        # All invalid, return zeros
        return np.zeros_like(kps)
        
    # Interpolate
    # We iterate over columns (dimensions)
    for dim in range(flat_kps.shape[1]):
        y = flat_kps[valid_indices, dim]
        flat_kps_out[:, dim] = np.interp(np.arange(T), valid_indices, y)
        
    return flat_kps_out.reshape(orig_shape)


def _resolve_cache_path(cache_root: Path, split_name: str, video_id: str) -> Optional[Path]:
    direct = cache_root / split_name / f"{video_id}.pt"
    if direct.exists():
        return direct
    fallback = cache_root / f"{video_id}.pt"
    if fallback.exists():
        return fallback
    for alt in ("train", "val", "test"):
        cand = cache_root / alt / f"{video_id}.pt"
        if cand.exists():
            return cand
    return None


def load_ethzoom_keypoints(
    cache_root: Path,
    split_name: str,
    video_ids: Sequence[str],
    limit_windows: Optional[int] = None,
    dlc_keypoints_root: Optional[Path] = None,
    apply_mask: bool = True,
    interpolate: bool = False,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    samples: List[np.ndarray] = []
    meta: List[Dict[str, Any]] = []
    max_len = 0
    num_feats = None
    missing = []

    print(f"\n{'='*60}")
    print(f"Loading dataset from: {cache_root} (split: {split_name})")
    print(f"{'='*60}")

    for vid in video_ids:
        cache_path = _resolve_cache_path(cache_root, split_name, vid)
        if cache_path is None:
            missing.append(vid)
            continue
        cached = torch.load(cache_path, map_location="cpu")

        mask = cached.get("mask")
        if mask is not None and torch.is_tensor(mask):
            mask = mask.cpu().numpy()
        if isinstance(mask, list):
            mask = np.array(mask)
        if mask is not None and mask.ndim == 2:
            mask = mask[None, ...]

        keypoints = cached.get("keypoints")
        if keypoints is None:
            continue
        if torch.is_tensor(keypoints):
            keypoints = keypoints.cpu().numpy()
        if isinstance(keypoints, list):
            keypoints = np.array(keypoints)
        if keypoints.ndim == 4:
            keypoints = keypoints[None, ...]

        for sample_idx in range(keypoints.shape[0]):
            kps = keypoints[sample_idx]
            if kps.ndim == 3:
                kps = kps[None, ...]
            kps_frames = np.transpose(kps[..., :2], (1, 0, 2, 3))
            mask_i = None
            if mask is not None:
                mask_i = mask[sample_idx] if mask.ndim >= 3 else mask
                if mask_i.ndim == 1:
                    mask_i = np.tile(mask_i[None, :], (kps_frames.shape[1], 1))
                while mask_i.ndim > 2:
                    mask_i = np.all(mask_i, axis=-1)
            if apply_mask:
                kps_frames = _apply_mask_to_keypoints(kps_frames, mask_i)

            # --- Interpolation (only during finetuning) ---
            if interpolate:
                kps_frames = interpolate_missing_keypoints(kps_frames)
            # -----------------------------------------------

            seq = kps_frames.reshape(kps_frames.shape[0], -1).astype(np.float32)
            if num_feats is None:
                num_feats = seq.shape[1]
            elif seq.shape[1] != num_feats:
                raise ValueError(f"Inconsistent feature dims: expected {num_feats}, got {seq.shape[1]}")
            max_len = max(max_len, seq.shape[0])
            samples.append(seq)
            meta.append({
                "cache_path": Path(cache_path),
                "sample_idx": int(sample_idx),
                "seq_len": int(seq.shape[0]),
            })
            if limit_windows is not None and len(samples) >= limit_windows:
                break
        if limit_windows is not None and len(samples) >= limit_windows:
            break

    if missing:
        print(f"[warn] missing cache files for {len(missing)} videos (first 5): {missing[:5]}")

    if not samples:
        raise RuntimeError("No keypoints loaded from cache.")

    # Summary
    seq_lens = [s.shape[0] for s in samples]
    print(f"\n  Summary: {len(samples)} samples, seq_len: min={min(seq_lens)}, max={max(seq_lens)}, mean={np.mean(seq_lens):.1f}")
    print(f"  Feature dimension: {num_feats}")
    print(f"{'='*60}\n")

    padded = np.full((len(samples), max_len, num_feats), np.nan, dtype=np.float32)
    for i, seq in enumerate(samples):
        padded[i, : seq.shape[0], :] = seq
    return padded, meta


def _build_ethzoom_entries(cache_root: Path, split: str) -> Tuple[List[Dict[str, Any]], List[Tuple[str, int, int, int]], np.ndarray]:
    cache_dir = cache_root / split
    if not cache_dir.exists():
        raise FileNotFoundError(f"Missing cache split dir: {cache_dir}")
    entries: List[Dict[str, Any]] = []
    frame_index: List[Tuple[str, int, int, int]] = []
    labels: List[np.ndarray] = []
    seen: set = set()

    print(f"\n{'='*60}")
    print(f"Loading entries from: {cache_dir}")
    print(f"{'='*60}")

    skipped_files = []
    for cache_path in sorted(cache_dir.glob("*.pt")):
        cached = torch.load(cache_path, map_location="cpu")
        metadata = cached.get("metadata") or []
        # Accept either frame_labels_majority or frame_labels (use 'is not None' to avoid tensor boolean ambiguity)
        labels_tensor = cached.get("frame_labels_majority")
        if labels_tensor is None:
            labels_tensor = cached.get("frame_labels")
        masks_tensor = cached.get("frame_mask_majority")
        if masks_tensor is None:
            masks_tensor = cached.get("frame_mask")
        if labels_tensor is None or masks_tensor is None:
            skipped_files.append((cache_path.name, list(cached.keys())))
            continue
        ds_stride = int(cached.get("ds_stride", 1))

        # Print label array for every sample in this file
        lbl_np = labels_tensor.detach().cpu().numpy() if torch.is_tensor(labels_tensor) else np.array(labels_tensor)
        print(f"\n  {cache_path.name}  labels shape={lbl_np.shape}")
        for si in range(lbl_np.shape[0]):
            row = lbl_np[si]  # (W, C)
            print(f"    sample {si:2d}: {row.tolist()}")

        for sample_idx, meta in enumerate(metadata):
            if not isinstance(meta, dict):
                continue
            video_id = meta.get("video_id") or cached.get("video_id")
            start = meta.get("start_frame")
            real_len = meta.get("original_length")
            if video_id is None or start is None or real_len is None:
                continue
            labels_i = labels_tensor[sample_idx]
            mask_i = masks_tensor[sample_idx] if masks_tensor is not None else (labels_i != -1).any(dim=-1)
            for offset in range(labels_i.shape[0]):
                if not bool(mask_i[offset]):
                    continue
                frame_id = int(start) + int(offset) * ds_stride
                key = (str(video_id), int(frame_id))
                if key in seen:
                    continue
                seen.add(key)
                frame_index.append((str(video_id), int(start), int(real_len), int(offset)))
                labels.append(labels_i[offset].detach().cpu().numpy())
                entries.append({
                    "video_id": str(video_id),
                    "start": int(start),
                    "real_len": int(real_len),
                    "offset": int(offset),
                    "frame_id": int(frame_id),
                    "ds_stride": ds_stride,
                    "cache_path": cache_path,
                    "sample_idx": int(sample_idx),
                })

    label_array = np.stack(labels, axis=0) if labels else np.zeros((0, 0), dtype=np.float32)

    # Print summary
    num_files = len(list(cache_dir.glob("*.pt")))
    unique_videos = len(set(e["video_id"] for e in entries))
    print(f"\n  Summary: {num_files} files, {len(entries)} entries, {unique_videos} videos")
    print(f"  Label shape: {label_array.shape}")

    # Debug: show skipped files if entries are empty
    if len(entries) == 0 and skipped_files:
        print(f"\n  [DEBUG] Skipped {len(skipped_files)} files due to missing frame_labels/frame_mask:")
        for fname, keys in skipped_files[:3]:  # Show first 3
            print(f"    {fname}: keys={keys}")
        if len(skipped_files) > 3:
            print(f"    ... and {len(skipped_files) - 3} more")

    print(f"{'='*60}\n")

    return entries, frame_index, label_array


def build_loader(data: np.ndarray, batch_size: int, shuffle: bool = True):
    tensor = torch.from_numpy(data).float()
    dataset = TensorDataset(tensor)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=False,
                      pin_memory=True)


def _precompute_progressive_targets(
    data_np: np.ndarray,  # (N, T, K*2) keypoints
    bins: int,
    horizon: int = 5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute HoA targets for the full dataset once before training.

    Matches the per-batch computation in train_epoch: a causal (past-inclusive)
    window of length `horizon`, equivalent to conv1d with kernel=[1]*horizon,
    padding=horizon-1, sliced to [:T].

    Returns:
        inp     : (N, T, K*2) float32 tensor
        targets : (N, T, K*2, bins) float32 tensor (row-normalized)
    """
    N, T, D = data_np.shape
    data = data_np.astype(np.float32)

    # Velocity — matches torch: data[t+1]-data[t], replicate last frame
    vel = np.empty_like(data)
    vel[:, :-1, :] = data[:, 1:, :] - data[:, :-1, :]
    vel[:, -1, :] = vel[:, -2, :]

    # Bucketize — matches torch linspace(-1,1,bins+1), clamp to [0, bins-1]
    edges = np.linspace(-1.0, 1.0, bins + 1)
    binned = np.digitize(vel, edges) - 1
    binned = np.clip(binned, 0, bins - 1).astype(np.int32)

    # Build causal HoA histograms: hist[n, t, k] = histogram over binned[n, t-H+1:t+1, k]
    # Each shift s in [-(H-1)..0]: hist[n, t, k] accumulates binned[n, t+s, k] for t+s >= 0
    hists = np.zeros((N, T, D, bins), dtype=np.float32)
    n_idx = np.arange(N)[:, None]
    for s in range(-(horizon - 1), 1):   # s = -4,-3,-2,-1,0 for horizon=5
        t_start = -s                      # first valid destination frame index
        T_valid = T - t_start
        if T_valid <= 0:
            continue
        t_dst = np.arange(T_valid)[None, :] + t_start  # (1, T_valid) → (N, T_valid) via broadcast
        for k in range(D):
            src = binned[:, :T_valid, k]  # (N, T_valid)  — source bin index at frame t+s
            hists[n_idx, t_dst, k, src] += 1.0

    # Normalize each histogram to sum to 1 (handles boundary frames with fewer contributions)
    row_sums = hists.sum(axis=-1, keepdims=True)
    hists /= np.where(row_sums < 1e-8, 1.0, row_sums)

    return torch.from_numpy(data), torch.from_numpy(hists)


class HoAOnTheFlyDataset(Dataset):
    """Stores raw keypoints (N, T, D); computes HoA histogram targets per sample.

    Use instead of _precompute_progressive_targets when the precomputed targets
    tensor (N, T, D, bins) would exceed available RAM (e.g. multi-dataset with
    D=216, bins=32: 3.6 TB for 2M samples).
    """

    def __init__(self, data_np: np.ndarray, bins: int = 32, horizon: int = 5):
        self.data    = data_np.astype(np.float32)   # (N, T, D) — kept in RAM
        self.bins    = bins
        self.horizon = horizon
        self.edges   = np.linspace(-1.0, 1.0, bins + 1, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int):
        x = self.data[idx]          # (T, D)
        T, D = x.shape

        # Velocity (matches _precompute_progressive_targets)
        vel = np.empty_like(x)
        vel[:-1] = x[1:] - x[:-1]
        vel[-1]  = vel[-2]

        # Bucketize → (T, D) int
        binned = np.digitize(vel, self.edges) - 1
        binned = np.clip(binned, 0, self.bins - 1).astype(np.int32)

        # One-hot encode → (T, D, bins)
        one_hot = np.zeros((T, D, self.bins), dtype=np.float32)
        one_hot[np.arange(T)[:, None], np.arange(D)[None, :], binned] = 1.0

        # Causal HoA: hists[t] = sum of one_hot[t-H+1..t] (past H frames)
        hists = np.zeros((T, D, self.bins), dtype=np.float32)
        for shift in range(self.horizon):   # shift = 0,1,2,3,4
            T_valid = T - shift
            if T_valid <= 0:
                break
            hists[shift:] += one_hot[:T_valid]

        # Row-normalize
        row_sums = hists.sum(axis=-1, keepdims=True)
        hists /= np.where(row_sums < 1e-8, 1.0, row_sums)

        return torch.from_numpy(x), torch.from_numpy(hists)


_HOA_TARGET_RAM_LIMIT_GB = 32.0  # switch to on-the-fly above this threshold


def _make_pretrain_loader(
    train_data: np.ndarray,
    batch_size: int,
    hoa_bins: int,
    horizon: int = 5,
    num_workers: int = 4,
) -> DataLoader:
    """Build a DataLoader that yields (inp, hoa_targets).

    Uses on-the-fly computation when the precomputed targets tensor would
    exceed _HOA_TARGET_RAM_LIMIT_GB to avoid OOM on large multi-dataset runs.
    """
    N, T, D = train_data.shape
    targets_gb = N * T * D * hoa_bins * 4 / 1e9
    if targets_gb > _HOA_TARGET_RAM_LIMIT_GB:
        print(f"[pretrain] HoA targets would be {targets_gb:.1f} GB — "
              f"using on-the-fly computation (threshold={_HOA_TARGET_RAM_LIMIT_GB} GB).",
              flush=True)
        dataset = HoAOnTheFlyDataset(train_data, bins=hoa_bins, horizon=horizon)
    else:
        print(f"[pretrain] Precomputing HoA targets ({targets_gb:.1f} GB)...", flush=True)
        _inp_t, _tgt_t = _precompute_progressive_targets(train_data, bins=hoa_bins,
                                                          horizon=horizon)
        dataset = TensorDataset(_inp_t, _tgt_t)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True,
                      drop_last=False, pin_memory=True, num_workers=num_workers)


# -----------------------------------------------------------------------------
# Visualization Utilities
# -----------------------------------------------------------------------------

# Colors and connections for skeleton plotting
M1_COLOR = 'lawngreen'
M2_COLOR = 'skyblue'
M3_COLOR = 'tomato'
MOUSE_COLORS = [M1_COLOR, M2_COLOR, M3_COLOR]

PLOT_MOUSE_START_END = [(0, 1), (1, 3), (3, 2), (2, 0),  # head
                        (3, 6), (6, 9),  # midline
                        (9, 10), (10, 11),  # tail
                        (4, 5), (5, 8), (8, 9), (9, 7), (7, 4)  # legs
                        ]

def plot_single_mouse_keypoints(ax, keypoints, color):
    """Plot a single mouse skeleton."""
    num_kps = keypoints.shape[0]
    for j in range(num_kps):
        ax.plot(keypoints[j, 0], keypoints[j, 1], 'o', color=color, markersize=3)
    for pair in PLOT_MOUSE_START_END:
        if pair[0] < num_kps and pair[1] < num_kps:
            line = keypoints[list(pair), :]
            ax.plot(line[:, 0], line[:, 1], color=color, linewidth=1)

def cosine_self_similarity(X):
    """Compute cosine self-similarity matrix (T, T)."""
    X = np.nan_to_num(X, nan=0.0)
    norm = np.linalg.norm(X, axis=1, keepdims=True) + 1e-8
    Xn = X / norm
    return Xn @ Xn.T

def save_all_layer_similarity_maps(layer_embeddings: Dict[int, np.ndarray], save_dir: Path, sample_id: str):
    """Save static images of similarity maps for all extracted layers."""
    save_dir.mkdir(parents=True, exist_ok=True)
    sorted_layers = sorted(layer_embeddings.keys())
    if not sorted_layers:
        return

    # Calculate grid size
    n = len(sorted_layers)
    cols = 4
    rows = (n + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 4))
    axes = axes.flatten()
    
    for i, ax in enumerate(axes):
        if i < n:
            layer_idx = sorted_layers[i]
            sim = cosine_self_similarity(layer_embeddings[layer_idx])
            im = ax.imshow(sim, aspect='equal', interpolation='nearest', vmin=0, vmax=1, cmap='viridis')
            ax.set_title(f"Layer {layer_idx}")
            ax.axis('off')
        else:
            ax.axis('off')
            
    plt.tight_layout()
    plt.savefig(save_dir / f"{sample_id}_all_layers_sim.png", dpi=100)
    plt.close(fig)

def generate_finetune_visualization_gif(
    keypoints_raw: np.ndarray,
    layer_embeddings: Dict[int, np.ndarray],
    gt_labels: Optional[np.ndarray],
    pred_labels: Optional[np.ndarray],
    label_names: List[str],
    sample_indices: List[int],
    out_dir: Path,
    num_mice: int = 3,
    num_keypoints: int = 12,
    fps: int = 10,
    max_frames: int = 64
):
    """
    Generate GIFs showing keypoints, layer similarity maps, and frame-level labels.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    
    # Select layers to visualize in GIF timeline (e.g., 4, 8, 12)
    available_layers = sorted(layer_embeddings.keys())
    viz_layers = [l for l in [4, 8, 12] if l in available_layers]
    if not viz_layers and available_layers:
        viz_layers = available_layers[:3]

    num_tasks = len(label_names) if label_names else (gt_labels.shape[2] if gt_labels is not None and gt_labels.ndim == 3 else 4)
    # Task colors for visualization
    task_colors_gt = ['green', 'gold', 'cyan', 'magenta', 'lime', 'orange'][:num_tasks]
    task_colors_pred = ['blue', 'orange', 'purple', 'red', 'teal', 'brown'][:num_tasks]

    for sample_idx in tqdm(sample_indices, desc="Generating GIFs"):
        sample_id = f"sample_{sample_idx}"
        
        # Keypoints
        kps_flat = keypoints_raw[sample_idx]
        T = min(kps_flat.shape[0], max_frames)
        # Reshape (T, num_mice, num_kps, 2)
        total_dim = kps_flat.shape[1]
        inferred_mice = total_dim // (num_keypoints * 2)
        if inferred_mice < 1: inferred_mice = 1
        
        try:
            kps = kps_flat[:T].reshape(T, inferred_mice, num_keypoints, 2)
        except ValueError:
            continue

        # --- Ensure interpolation of missing frames (zeros/NaNs) for visualization ---
        # Avoids visual artifacts when frames are dropped or zeroed out
        if 'interpolate_missing_keypoints' in globals():
            kps = interpolate_missing_keypoints(kps)
        # -----------------------------------------------------------------------------
            
        # Layers
        sample_layer_embs = {}
        valid_sample = True
        for l in viz_layers:
            if layer_embeddings[l] is not None and len(layer_embeddings[l]) > sample_idx:
                 emb = layer_embeddings[l][sample_idx, :T]
                 if emb.shape[0] < T:
                     # Pad if shorter
                     pad = np.zeros((T - emb.shape[0], emb.shape[1]), dtype=emb.dtype)
                     emb = np.concatenate([emb, pad], axis=0)
                 sample_layer_embs[l] = emb
            else:
                 valid_sample = False
        
        if not valid_sample: 
            continue
        
        # Save static map of all layers first
        all_layers_sample = {}
        for l_idx, embs_full in layer_embeddings.items():
            if embs_full is not None and len(embs_full) > sample_idx:
                all_layers_sample[l_idx] = embs_full[sample_idx, :T]
        save_all_layer_similarity_maps(all_layers_sample, out_dir, sample_id)

        # Labels
        gt_sample = gt_labels[sample_idx, :T] if gt_labels is not None else None
        pred_sample = pred_labels[sample_idx, :T] if pred_labels is not None else None

        # Precompute similarity for GIF layers
        ss_matrices = {l: cosine_self_similarity(emb) for l, emb in sample_layer_embs.items()}

        frames = []
        for t in range(T):
            fig = plt.figure(figsize=(20, 8))
            gs = fig.add_gridspec(2, 4, height_ratios=[4, 1], hspace=0.3)

            # 1. Skeleton
            ax_kp = fig.add_subplot(gs[0, 0])
            ax_kp.set_xlim(0, 1)
            ax_kp.set_ylim(1, 0)
            ax_kp.set_aspect('equal')
            ax_kp.set_title(f'Keypoints - Frame {t}')
            ax_kp.axis('off')
            for m in range(min(inferred_mice, len(MOUSE_COLORS))):
                plot_single_mouse_keypoints(ax_kp, kps[t, m], MOUSE_COLORS[m])

            # 2. Similarity layers
            for i, l_idx in enumerate(viz_layers[:3]):
                ax_ss = fig.add_subplot(gs[0, i + 1])
                im = ax_ss.imshow(ss_matrices[l_idx], aspect='equal', interpolation='nearest', vmin=0, vmax=1, cmap='viridis')
                ax_ss.axvline(x=t, color='red', linewidth=2)
                ax_ss.axhline(y=t, color='red', linewidth=2)
                ax_ss.set_title(f'Layer {l_idx} Similarity')
                ax_ss.set_xlabel('Frame')
                ax_ss.set_ylabel('Frame')
            
            # 3. Timeline
            ax_labels = fig.add_subplot(gs[1, :])
            ax_labels.set_xlim(0, T)
            ax_labels.axvline(x=t, color='red', linewidth=2, linestyle='--', alpha=0.7)
            
            if gt_sample is not None or pred_sample is not None:
                ax_labels.set_ylim(-0.5, num_tasks + 0.5)
                ax_labels.set_xlabel('Frame')
                ax_labels.set_yticks(range(num_tasks))
                ax_labels.set_yticklabels(label_names[:num_tasks] if label_names else [f'Task {i}' for i in range(num_tasks)])
                ax_labels.set_title('Ground Truth (solid) vs Predicted (hatched) - Timeline', fontsize=10)

                bar_height = 0.35
                for task_idx in range(num_tasks):
                    # GT (bottom)
                    if gt_sample is not None and task_idx < gt_sample.shape[1]:
                        gt_task = gt_sample[:, task_idx]
                        for frame_i in range(len(gt_task)):
                            if gt_task[frame_i] > 0.5:
                                ax_labels.barh(task_idx - bar_height/2, 1, left=frame_i, height=bar_height,
                                              color=task_colors_gt[task_idx%len(task_colors_gt)], alpha=0.7)
                
                    # Pred (top)
                    if pred_sample is not None and task_idx < pred_sample.shape[1]:
                        pred_task = pred_sample[:, task_idx]
                        for frame_i in range(len(pred_task)):
                            if pred_task[frame_i] > 0.5:
                                ax_labels.barh(task_idx + bar_height/2, 1, left=frame_i, height=bar_height,
                                              color=task_colors_pred[task_idx%len(task_colors_pred)], alpha=0.7, hatch='///')

                # Status Text
                status_parts = []
                gt_frame = gt_sample[t] if gt_sample is not None and t < len(gt_sample) else None
                pred_frame = pred_sample[t] if pred_sample is not None and t < len(pred_sample) else None

                if gt_frame is not None:
                    active_gt = [label_names[i] if i < len(label_names) else f'Task{i}'
                                for i in range(min(num_tasks, len(gt_frame))) if gt_frame[i] > 0.5]
                    if active_gt:
                        status_parts.append(f"GT: {', '.join(active_gt)}")
                if pred_frame is not None:
                    active_pred = [label_names[i] if i < len(label_names) else f'Task{i}'
                                  for i in range(min(num_tasks, len(pred_frame))) if pred_frame[i] > 0.5]
                    if active_pred:
                        status_parts.append(f"Pred: {', '.join(active_pred)}")

                if status_parts:
                    ax_labels.text(T/2, num_tasks + 0.3, f'Frame {t}: ' + ' | '.join(status_parts),
                                  ha='center', va='bottom', fontsize=9,
                                  bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
                else:
                    ax_labels.text(T/2, num_tasks + 0.3, f'Frame {t}: No active labels',
                                  ha='center', va='bottom', fontsize=9,
                                  bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
            else:
                ax_labels.set_ylim(0, 1)
                ax_labels.text(T/2, 0.5, 'No labels available', ha='center', va='center')

            # Buffer
            buf = io.BytesIO()
            fig.savefig(buf, format='png', dpi=80, bbox_inches='tight')
            plt.close(fig)
            buf.seek(0)
            frames.append(iio.imread(buf))
            buf.close()

        imageio.mimsave(out_dir / f"{sample_id}.gif", frames, fps=fps, loop=0)


# -----------------------------------------------------------------------------
# Classifier & Utilities
# -----------------------------------------------------------------------------

class MLPHead(nn.Module):
    def __init__(self, dim_in: int, num_classes: int, hidden_dim: Optional[int] = None, dropout: float = 0.1):
        super().__init__()
        hidden = hidden_dim or dim_in
        self.net = nn.Sequential(
            nn.LayerNorm(dim_in),
            nn.Linear(dim_in, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_classifier(input_dim: int, output_dim: int, classifier: str, mlp_hidden: Sequence[int], mlp_style: str) -> nn.Module:
    if classifier == "mlp":
        if mlp_style == "legacy":
            layers = []
            prev = input_dim
            for hidden in mlp_hidden:
                layers.append(nn.Linear(prev, hidden))
                layers.append(nn.ReLU())
                prev = hidden
            layers.append(nn.Linear(prev, output_dim))
            return nn.Sequential(*layers)
        else:
            return MLPHead(input_dim, output_dim, hidden_dim=mlp_hidden[0] if mlp_hidden else input_dim)
    else:
        return nn.Linear(input_dim, output_dim)


def sanitize_labels(y: np.ndarray, mode: str = "all") -> Tuple[np.ndarray, np.ndarray]:
    y = np.nan_to_num(y, nan=-1.0)
    if mode == "all":
        valid = (y >= 0).all(axis=1)
    elif mode == "any":
        valid = (y >= 0).any(axis=1)
    else:
        valid = np.ones(len(y), dtype=bool)
    y_clean = np.clip(y, 0, 1)
    return y_clean, valid


def print_label_distribution(y: np.ndarray, label_names: List[str], split_name: str) -> None:
    """Print the distribution of positive/negative samples per class."""
    num_samples = y.shape[0]
    num_classes = y.shape[1]
    print(f"\n[{split_name}] Label distribution (N={num_samples}):")
    for c in range(num_classes):
        name = label_names[c] if c < len(label_names) else f"class_{c}"
        pos = int((y[:, c] > 0.5).sum())
        neg = num_samples - pos
        ratio = pos / num_samples if num_samples > 0 else 0
        print(f"  {name:25s}: Pos={pos:5d} ({ratio*100:5.1f}%) | Neg={neg:5d} ({(1-ratio)*100:5.1f}%)")


def print_probability_stats(probs: np.ndarray, label_names: List[str], split_name: str) -> None:
    """Print statistics about predicted probabilities."""
    num_classes = probs.shape[1]
    print(f"\n[{split_name}] Probability statistics:")
    for c in range(num_classes):
        name = label_names[c] if c < len(label_names) else f"class_{c}"
        p = probs[:, c]
        above_50 = int((p > 0.5).sum())
        above_30 = int((p > 0.3).sum())
        above_10 = int((p > 0.1).sum())
        print(f"  {name:25s}: min={p.min():.4f} max={p.max():.4f} mean={p.mean():.4f} | "
              f">0.5: {above_50:4d} >0.3: {above_30:4d} >0.1: {above_10:4d}")


def compute_f1_per_class(y_true: np.ndarray, y_pred: np.ndarray, split_name: str, label_names: List[str], verbose: bool = True) -> Dict[str, Any]:
    """
    Compute F1 scores and confusion matrix metrics per class.

    Returns:
        Dict with F1 scores, TP, TN, FP, FN per class
    """
    num_classes = y_true.shape[1]
    f1s = []
    results = {"f1_per_class": {}, "confusion_per_class": {}}

    for c in range(num_classes):
        y_t = y_true[:, c]
        y_p = y_pred[:, c]

        # Compute confusion matrix elements
        tp = int(((y_t == 1) & (y_p == 1)).sum())
        tn = int(((y_t == 0) & (y_p == 0)).sum())
        fp = int(((y_t == 0) & (y_p == 1)).sum())
        fn = int(((y_t == 1) & (y_p == 0)).sum())

        # Compute precision, recall, F1
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        f1s.append(f1)

        name = label_names[c] if c < len(label_names) else f"class_{c}"
        results["f1_per_class"][name] = f1
        results["confusion_per_class"][name] = {
            "TP": tp, "TN": tn, "FP": fp, "FN": fn,
            "precision": precision, "recall": recall, "f1": f1,
            "support": tp + fn,  # Total positive samples in ground truth
            "pred_positive": tp + fp,  # Total positive predictions
        }

    mean_f1 = np.mean(f1s)
    results["mean_f1"] = mean_f1

    if verbose:
        # Print summary line
        label_strs = []
        for i, f1 in enumerate(f1s):
            name = label_names[i] if i < len(label_names) else f"class_{i}"
            label_strs.append(f"{name}={f1:.3f}")
        print(f"[{split_name}] F1: mean={mean_f1:.3f} | " + ", ".join(label_strs))

        # Print detailed confusion matrix
        print(f"[{split_name}] Detailed metrics:")
        for c in range(num_classes):
            name = label_names[c] if c < len(label_names) else f"class_{c}"
            cm = results["confusion_per_class"][name]
            print(f"  {name:25s}: TP={cm['TP']:4d} TN={cm['TN']:4d} FP={cm['FP']:4d} FN={cm['FN']:4d} | "
                  f"Prec={cm['precision']:.3f} Rec={cm['recall']:.3f} F1={cm['f1']:.3f} | "
                  f"Support={cm['support']:4d} Pred+={cm['pred_positive']:4d}")

    return results


def predict_probabilities(model: nn.Module, x: np.ndarray, batch_size: int, device: torch.device) -> np.ndarray:
    dataset = TensorDataset(torch.from_numpy(x).float())
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False)
    outputs = []
    model.eval()
    with torch.no_grad():
        for (xb,) in loader:
            xb = xb.to(device)
            logits = model(xb).cpu().numpy()
            probs = 1.0 / (1.0 + np.exp(-logits))
            outputs.append(probs)
    return np.concatenate(outputs, axis=0) if outputs else np.zeros((0, 0), dtype=np.float32)


def threshold_predictions(probs: np.ndarray, threshold: float) -> np.ndarray:
    return (probs >= float(threshold)).astype(np.int64)


def train_multilabel_classifier(
    x_train: np.ndarray, y_train: np.ndarray,
    x_val: Optional[np.ndarray], y_val: Optional[np.ndarray],
    x_test: Optional[np.ndarray], y_test: Optional[np.ndarray],
    label_names: List[str],
    classifier: str, mlp_hidden: Tuple[int, ...], mlp_style: str,
    epochs: int, batch_size: int, lr: float, weight_decay: float,
    threshold: float, device: torch.device
) -> nn.Module:
    input_dim = x_train.shape[1]
    output_dim = y_train.shape[1]
    model = build_classifier(input_dim, output_dim, classifier, mlp_hidden, mlp_style).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()

    dataset = TensorDataset(torch.from_numpy(x_train).float(), torch.from_numpy(y_train).float())
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)

    model.train()
    for epoch in range(1, epochs + 1):
        total = 0.0
        count = 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            optimizer.step()
            total += float(loss.item()) * xb.size(0)
            count += xb.size(0)

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            avg = total / max(1, count)
            print(f"[classifier train] epoch={epoch} loss={avg:.4f}")

        if epoch == 1 or epoch % 100 == 0 or epoch == epochs:
            model.eval()
            print(f"\n--- Classifier Evaluation (Epoch {epoch}) ---")

            train_probs = predict_probabilities(model, x_train, batch_size, device)
            train_preds = threshold_predictions(train_probs, threshold)
            compute_f1_per_class(y_train, train_preds, f"train_ep{epoch}", label_names)

            if x_val is not None and y_val is not None:
                val_probs = predict_probabilities(model, x_val, batch_size, device)
                val_preds = threshold_predictions(val_probs, threshold)
                compute_f1_per_class(y_val, val_preds, f"val_ep{epoch}", label_names)

            if x_test is not None and y_test is not None:
                test_probs = predict_probabilities(model, x_test, batch_size, device)
                test_preds = threshold_predictions(test_probs, threshold)
                compute_f1_per_class(y_test, test_preds, f"test_ep{epoch}", label_names)

            model.train()

    return model


def train_per_task_classifiers(
    x_train: np.ndarray, y_train: np.ndarray,
    x_val: Optional[np.ndarray], y_val: Optional[np.ndarray],
    x_test: Optional[np.ndarray], y_test: Optional[np.ndarray],
    label_names: List[str],
    classifier: str, mlp_hidden: Tuple[int, ...], mlp_style: str,
    epochs: int, batch_size: int, lr: float, weight_decay: float,
    threshold: float, device: torch.device
) -> Dict[str, nn.Module]:
    """
    Train separate MLP classifiers for each task.
    Returns a dictionary mapping task names to trained models.
    """
    input_dim = x_train.shape[1]
    num_tasks = y_train.shape[1]
    models = {}

    for task_idx in range(num_tasks):
        task_name = label_names[task_idx] if task_idx < len(label_names) else f"task_{task_idx}"
        print(f"\n{'='*60}")
        print(f"Training classifier for task: {task_name} ({task_idx+1}/{num_tasks})")
        print(f"{'='*60}")

        # Extract single-task labels
        y_train_task = y_train[:, task_idx:task_idx+1]
        y_val_task = y_val[:, task_idx:task_idx+1] if y_val is not None else None
        y_test_task = y_test[:, task_idx:task_idx+1] if y_test is not None else None

        # Build single-output classifier
        model = build_classifier(input_dim, 1, classifier, mlp_hidden, mlp_style).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        loss_fn = nn.BCEWithLogitsLoss()

        dataset = TensorDataset(torch.from_numpy(x_train).float(), torch.from_numpy(y_train_task).float())
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)

        model.train()
        for epoch in range(1, epochs + 1):
            total = 0.0
            count = 0
            for xb, yb in loader:
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()
                logits = model(xb)
                loss = loss_fn(logits, yb)
                loss.backward()
                optimizer.step()
                total += float(loss.item()) * xb.size(0)
                count += xb.size(0)

            if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
                avg = total / max(1, count)
                print(f"[{task_name}] epoch={epoch} loss={avg:.4f}")

            if epoch == epochs:
                model.eval()
                # Evaluate on train
                train_probs = predict_probabilities(model, x_train, batch_size, device)
                train_preds = threshold_predictions(train_probs, threshold)
                train_f1 = f1_score(y_train_task.flatten(), train_preds.flatten(), zero_division=0)
                print(f"[{task_name}] train F1={train_f1:.3f}")

                # Evaluate on val
                if x_val is not None and y_val_task is not None:
                    val_probs = predict_probabilities(model, x_val, batch_size, device)
                    val_preds = threshold_predictions(val_probs, threshold)
                    val_f1 = f1_score(y_val_task.flatten(), val_preds.flatten(), zero_division=0)
                    print(f"[{task_name}] val F1={val_f1:.3f}")

                # Evaluate on test
                if x_test is not None and y_test_task is not None:
                    test_probs = predict_probabilities(model, x_test, batch_size, device)
                    test_preds = threshold_predictions(test_probs, threshold)
                    test_f1 = f1_score(y_test_task.flatten(), test_preds.flatten(), zero_division=0)
                    print(f"[{task_name}] test F1={test_f1:.3f}")

                model.train()

        models[task_name] = model

    # Print combined results
    print(f"\n{'='*60}")
    print("Combined Per-Task Evaluation")
    print(f"{'='*60}")
    _evaluate_per_task_models(models, label_names, x_train, y_train, x_val, y_val, x_test, y_test, batch_size, threshold, device)

    return models


def predict_probabilities_per_task(
    models: Dict[str, nn.Module],
    label_names: List[str],
    x: np.ndarray,
    batch_size: int,
    device: torch.device
) -> np.ndarray:
    """
    Run inference using separate per-task models.
    Returns combined probability matrix of shape (N, num_tasks).
    """
    num_tasks = len(label_names)
    all_probs = np.zeros((x.shape[0], num_tasks), dtype=np.float32)

    for task_idx in range(num_tasks):
        task_name = label_names[task_idx] if task_idx < len(label_names) else f"task_{task_idx}"
        model = models.get(task_name)
        if model is None:
            print(f"[warn] No model found for task: {task_name}")
            continue
        probs = predict_probabilities(model, x, batch_size, device)
        all_probs[:, task_idx] = probs.flatten()

    return all_probs


def _evaluate_per_task_models(
    models: Dict[str, nn.Module],
    label_names: List[str],
    x_train: np.ndarray, y_train: np.ndarray,
    x_val: Optional[np.ndarray], y_val: Optional[np.ndarray],
    x_test: Optional[np.ndarray], y_test: Optional[np.ndarray],
    batch_size: int, threshold: float, device: torch.device
) -> None:
    """Evaluate all per-task models and print combined metrics."""
    num_tasks = len(label_names)

    # Train
    train_probs = predict_probabilities_per_task(models, label_names, x_train, batch_size, device)
    train_preds = threshold_predictions(train_probs, threshold)
    compute_f1_per_class(y_train, train_preds, "train_combined", label_names)

    # Val
    if x_val is not None and y_val is not None:
        val_probs = predict_probabilities_per_task(models, label_names, x_val, batch_size, device)
        val_preds = threshold_predictions(val_probs, threshold)
        compute_f1_per_class(y_val, val_preds, "val_combined", label_names)

    # Test
    if x_test is not None and y_test is not None:
        test_probs = predict_probabilities_per_task(models, label_names, x_test, batch_size, device)
        test_preds = threshold_predictions(test_probs, threshold)
        compute_f1_per_class(y_test, test_preds, "test_combined", label_names)


# -----------------------------------------------------------------------------
# Representation Extraction
# -----------------------------------------------------------------------------

def build_embedding_matrix(
    embs: torch.Tensor,
    meta,    # List[Dict] or None when entries is already a tuple of arrays
    entries, # List[Dict]  OR  (sample_idx_arr, offset_arr) pre-extracted numpy arrays
) -> Tuple[np.ndarray, np.ndarray]:
    """
    embs: (NumSamples, SeqLen, FeatDim) tensor of extracted embeddings.
    Vectorized via numpy advanced indexing.
    Pass entries=(sample_idx_arr, offset_arr) to skip all dict overhead entirely.
    """
    full = embs.cpu().numpy()  # (N, T, D)

    if isinstance(entries, tuple) and isinstance(entries[0], np.ndarray):
        sample_idx_arr, offset_arr = entries
        row_idx = sample_idx_arr  # caller guarantees sequential meta
    else:
        sample_idx_arr = np.array([e["sample_idx"] for e in entries], dtype=np.int64)
        offset_arr     = np.array([e["offset"]     for e in entries], dtype=np.int64)
        meta_sidx = np.array([m["sample_idx"] for m in meta], dtype=np.int64)
        if np.array_equal(meta_sidx, np.arange(len(meta), dtype=np.int64)):
            row_idx = sample_idx_arr
        else:
            idx_map = {int(m["sample_idx"]): i for i, m in enumerate(meta)}
            row_idx = np.array([idx_map.get(int(s), -1) for s in sample_idx_arr], dtype=np.int64)

    N_entries = len(sample_idx_arr)
    valid = (row_idx >= 0) & (row_idx < full.shape[0]) & (offset_arr < full.shape[1])
    out = np.zeros((N_entries, full.shape[2]), dtype=np.float32)
    out[valid] = full[row_idx[valid], offset_arr[valid]]
    keep_mask = valid

    missing = int((~keep_mask).sum())
    if missing:
        print(f"[warn] missing embeddings for {missing} entries.", flush=True)
    return out, keep_mask


def compute_representations(
    model: ProgressiveMultiScaleModel,
    dataset: KeypointsDataset,
    device: torch.device,
    batch_size: int,
    embed_type: str = "concat"
) -> torch.Tensor:
    """
    Extract representations from the model.

    embed_type:
        - "last": use final layer embeddings
        - "concat": use concatenated embeddings from extract_layers (4, 8, 12)
    """
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    model.eval()
    all_out = []

    with torch.no_grad():
        for data in tqdm(loader, desc="Computing Representations"):
            inp = data["input"].float().to(device)  # (B, T, K*4)

            # Split into keypoints and features
            k_dim_flat = inp.shape[-1] // 2
            inp_kps = inp[..., :k_dim_flat]  # (B, T, K*2)
            inp_feats = inp[..., k_dim_flat:]  # (B, T, K*2)

            B, T, K2 = inp_kps.shape
            K = K2 // 2
            inp_kps = inp_kps.view(B, T, K, 2)

            # Forward
            out = model(inp_kps, features=inp_feats)

            if embed_type == "last":
                emb = out["embeddings"]
            elif embed_type == "concat":
                emb = out["concat_embeddings"]
            else:
                emb = out["embeddings"]

            all_out.append(emb.cpu())

    return torch.cat(all_out, dim=0)


def compute_layer_embeddings_for_viz(
    model: ProgressiveMultiScaleModel,
    dataset: KeypointsDataset,
    device: torch.device,
    batch_size: int,
    layer_indices: List[int]
) -> Dict[int, torch.Tensor]:
    """Extract embeddings from specific layers for visualization."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
    model.eval()
    layer_outputs = {idx: [] for idx in layer_indices}

    with torch.no_grad():
        for data in tqdm(loader, desc="Extracting Layer Embeddings"):
            inp = data["input"].float().to(device)
            k_dim_flat = inp.shape[-1] // 2
            inp_kps = inp[..., :k_dim_flat]
            inp_feats = inp[..., k_dim_flat:]

            B, T, K2 = inp_kps.shape
            K = K2 // 2
            inp_kps = inp_kps.view(B, T, K, 2)

            out = model(inp_kps, features=inp_feats)
            all_hidden = out["all_hidden_states"]

            for layer_idx in layer_indices:
                idx = min(layer_idx, len(all_hidden) - 1)
                layer_outputs[layer_idx].append(all_hidden[idx].cpu())

    return {k: torch.cat(v, dim=0) for k, v in layer_outputs.items()}


# -----------------------------------------------------------------------------
# Loss Functions
# -----------------------------------------------------------------------------

def reconstruction_loss(pred_seq, target_seq, mask=None):
    """MSE reconstruction loss with optional masking."""
    if mask is None:
        mask = ~torch.isnan(target_seq)
    else:
        mask = mask & ~torch.isnan(target_seq)

    if mask.sum() == 0:
        return torch.tensor(0.0, device=pred_seq.device)

    diff = (pred_seq - target_seq) ** 2
    diff = torch.where(mask, diff, torch.zeros_like(diff))
    return diff.sum() / mask.sum()


def compute_global_hoa_target(
    actions_feats: torch.Tensor,
    bins: int = 32,
    vmin: float = -1.0,
    vmax: float = 1.0,
    device: torch.device = None,
) -> torch.Tensor:
    """Compute global HoA target using the entire sequence."""
    if device is None:
        device = actions_feats.device

    edges = torch.linspace(vmin, vmax, steps=bins + 1, device=device)
    binned = torch.bucketize(actions_feats, edges) - 1
    binned = binned.clamp(0, bins - 1)

    one_hot = F.one_hot(binned.long(), num_classes=bins).float()
    B, T, N, Bins = one_hot.shape

    global_hist = one_hot.sum(dim=1, keepdim=True)
    global_hist = global_hist.expand(-1, T, -1, -1)
    target_hist = global_hist / global_hist.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    return target_hist


# -----------------------------------------------------------------------------
# Training Loop
# -----------------------------------------------------------------------------

def train_epoch(
    model: ProgressiveMultiScaleModel,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    args,
    epoch: int,
    subsample: float = 1.0,
) -> Dict[str, float]:
    model.train()
    total_loss = 0.0
    recon_loss_sum = 0.0
    hoa_loss_sum = 0.0
    num_batches = 0

    hoa_criterion = HoALoss()

    n_batches = max(1, int(len(loader) * subsample))
    pbar = tqdm(itertools.islice(loader, n_batches), total=n_batches, desc=f"Epoch {epoch}")
    for batch_idx, (batch, target_hoa_recon) in enumerate(pbar):
        batch = batch.to(device)
        target_hoa_recon = target_hoa_recon.to(device)  # (B, T, K*2, bins) — precomputed
        B, T, D = batch.shape
        bins = args.hoa_bins

        K = args.num_keypoints
        keypoint_data = batch.view(B, T, K, 2)
        keypoint_data = torch.nan_to_num(keypoint_data, nan=0.0)

        optimizer.zero_grad()
        
        outputs = model(keypoint_data)

        # 1. HoA Reconstruction Loss (from concat layer embeddings)
        recon_pred = outputs["recon_seq"] # (B, W, OutDim)
        
        # Determine slicing based on window transformer behavior (W <= T)
        # We match the target to the pred window
        W = recon_pred.shape[1]
        
        # Align target (center crop typical for window transformer reconstruction)
        offset = (T - W) // 2
        target_recon_sliced = target_hoa_recon[:, offset:offset+W]
        
        # Reshape pred to (B, W, N, Bins)
        N_target = target_recon_sliced.shape[2] # This is N_hoa_features
        
        # Ensure dimensions align before view
        expected_size = B * W * N_target * bins
        if recon_pred.numel() != expected_size:
            # Raise if the model's output_dim does not match the HoA target size
            raise RuntimeError(f"Shape mismatch: Recon pred {recon_pred.shape} (size {recon_pred.numel()}) vs "
                               f"Target {target_recon_sliced.shape} flattened (size {expected_size}). "
                               f"Ensure model output_dim is {N_target * bins}.")

        recon_pred = recon_pred.view(B, W, N_target, bins)
        
        r_loss = hoa_criterion(recon_pred, target_recon_sliced)
        recon_loss_sum += r_loss.item()
        
        loss = r_loss * args.recon_weight

        # 2. Keypoints/Global HoA Loss (Normal HoA prediction)
        if model.hoa_enable and outputs["hoa_global"] is not None:
            hoa_pred = outputs["hoa_global"] # (B, W', N, Bins)

            # The global head uses the same HoA target as the reconstruction
            # loss, centre-cropped to the head's output length.

            target_slice_start = (T - hoa_pred.shape[1]) // 2
            target_global_sliced = target_hoa_recon[:, target_slice_start : target_slice_start + hoa_pred.shape[1]]
            
            h_loss = hoa_criterion(hoa_pred, target_global_sliced)
            hoa_loss_sum += h_loss.item()
            loss = loss + h_loss * args.hoa_weight

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1

        pbar.set_postfix({"loss": f"{loss.item():.4f}", "recon_hoa": f"{r_loss.item():.4f}"})

    return {
        "total_loss": total_loss / max(num_batches, 1),
        "recon_loss": recon_loss_sum / max(num_batches, 1),
        "hoa_loss": hoa_loss_sum / max(num_batches, 1),
    }


def validate(
    model: ProgressiveMultiScaleModel,
    loader: DataLoader,
    device: torch.device,
    args,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    recon_loss_sum = 0.0
    num_batches = 0
    hoa_criterion = HoALoss()

    with torch.no_grad():
        for batch_idx, (batch, target_hoa) in enumerate(loader):
            batch = batch.to(device)
            target_hoa = target_hoa.to(device)  # (B, T, K*2, bins) — precomputed
            B, T, D = batch.shape
            bins = args.hoa_bins
            K = args.num_keypoints
            keypoint_data = batch.view(B, T, K, 2)
            keypoint_data = torch.nan_to_num(keypoint_data, nan=0.0)

            outputs = model(keypoint_data)
            recon_seq = outputs["recon_seq"]
            
            W = recon_seq.shape[1]
            offset = (T - W) // 2
            target_sliced = target_hoa[:, offset:offset+W]
            
            # Reshape pred
            N_target = target_sliced.shape[2]
            recon_seq = recon_seq.view(B, W, N_target, bins)

            r_loss = hoa_criterion(recon_seq, target_sliced)
            recon_loss_sum += r_loss.item()
            total_loss += r_loss.item()
            num_batches += 1

    return {
        "val_loss": total_loss / max(num_batches, 1),
        "val_recon_loss": recon_loss_sum / max(num_batches, 1),
    }


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train Progressive Attention Model with Pretraining and Finetuning")

    # Stage directories (cached MABe22 layout)
    parser.add_argument("--pretrain-stage-dir", type=Path, default=None,
                        help="Directory containing pretrain training_index.json")
    parser.add_argument("--finetune-stage-dir", type=Path, default=None,
                        help="Directory containing finetune training_index.json")
    parser.add_argument("--pretrain-split-file", type=Path, default=None,
                        help="JSON file with pretrain train/val/test splits")
    parser.add_argument("--finetune-split-file", type=Path, default=None,
                        help="JSON file with finetune train/val/test splits")
    parser.add_argument("--pretrain-split", type=str, default="train",
                        choices=["train", "val", "test", "all"])
    parser.add_argument("--dataset", type=str, default="mabe", choices=["mabe", "calms21", "crim13", "mabe_json", "mouse_lockbox", "multi"],
                        help="Dataset to use: mabe (cached MABe22 layout), calms21, crim13, mabe_json, mouse_lockbox, or multi")
    parser.add_argument("--calms21-train-json", type=Path, default=None,
                        help="Path to calms21_task1_train.json")
    parser.add_argument("--calms21-test-json", type=Path, default=None,
                        help="Path to calms21_task1_test.json")
    parser.add_argument("--calms21-data", type=Path, default=None,
                        help="Path to CalMS21 .npy file (legacy, use --calms21-train-json instead)")
    parser.add_argument("--seq-len", type=int, default=64,
                        help="Sequence length for CalMS21 chunking")
    parser.add_argument("--ethzoom-cache-root", type=Path, default=None,
                        help="Root of the cached MABe22 layout (defaults to <pretrain-stage-dir parent>/ethzoom_mabe_cache)")
    parser.add_argument("--dlc-keypoints-root", type=Path, default=None)
    parser.add_argument("--keep-raw-keypoints", action="store_true")

    # Model architecture
    parser.add_argument("--window_size", type=int, default=3)
    parser.add_argument("--window_stride", type=int, default=1)
    parser.add_argument("--hidden_dim", type=int, default=64)
    parser.add_argument("--token_dim", type=int, default=64)
    parser.add_argument("--output_dim", type=int, default=64)
    parser.add_argument("--albert_heads", type=int, default=8)

    # Multi-stage architecture (3 independent 4-layer ALBERTs)
    parser.add_argument("--num-stages", type=int, default=3,
                        help="Number of independent ALBERT stages")
    parser.add_argument("--layers-per-stage", type=int, default=4,
                        help="Number of layers per ALBERT stage")

    # Progressive attention windows (one per stage)
    parser.add_argument("--local-window", type=int, default=3,
                        help="Attention window for stage 1 (local), or start window for linear schedule")
    parser.add_argument("--medium-window", type=int, default=11,
                        help="Attention window for stage 2 (medium) - ignored if --linear-window-schedule is set")
    parser.add_argument("--global-window", type=int, default=32,
                        help="Attention window for stage 3 (global), or end window for linear schedule")
    parser.add_argument("--linear-window-schedule", action="store_true",
                        help="Use linearly increasing window sizes across all layers instead of per-stage fixed windows")

    # Training settings
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=4e-5)
    parser.add_argument("--hoa-bins", type=int, default=32)
    parser.add_argument("--hoa-window", type=int, default=5)
    parser.add_argument("--hoa-weight", type=float, default=1.0)
    parser.add_argument("--recon-weight", type=float, default=1.0)
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--start-epoch", type=int, default=1,
                        help="Resume pretraining from this epoch (use with --pretrain-ckpt)")
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--pretrain-subsample", type=float, default=1.0,
                        help="Fraction of pretrain batches to use per epoch (0 < x ≤ 1).")

    # Checkpointing
    parser.add_argument("--pretrain-ckpt", type=Path, default=None,
                        help="Path to pretrained checkpoint to load")
    parser.add_argument("--skip-pretrain", action="store_true")
    parser.add_argument("--skip-finetune", action="store_true")
    parser.add_argument("--limit-windows", type=int, default=None)
    parser.add_argument("--rep-batch-size", type=int, default=8)

    # Classifier settings
    parser.add_argument("--classifier", type=str, default="mlp", choices=["linear", "mlp"])
    parser.add_argument("--mlp-style", type=str, default="legacy")
    parser.add_argument("--mlp-hidden", type=str, default="256,256")
    parser.add_argument("--epochs-mlp", type=int, default=500)
    parser.add_argument("--batch-size-mlp", type=int, default=2048)
    parser.add_argument("--lr-mlp", type=float, default=1e-4)
    parser.add_argument("--weight-decay-mlp", type=float, default=1e-2)
    parser.add_argument("--pred-threshold", type=float, default=0.5)
    parser.add_argument("--label-valid-mode", type=str, default="all")
    parser.add_argument("--per-task-mlp", action="store_true",
                        help="Train separate MLP classifiers for each task instead of a single multi-label MLP")

    # Output
    parser.add_argument("--out-dir", type=Path, default=Path("./progressive_hoa_runs"))

    # Visualization
    parser.add_argument("--generate-gifs", action="store_true")
    parser.add_argument("--gif-output-dir", type=Path, default=None,
                        help="Folder to save GIFs and similarity maps (defaults to out-dir/gifs)")
    parser.add_argument("--num-gif-samples", type=int, default=10)
    parser.add_argument("--gif-fps", type=int, default=3)

    add_multi_dataset_args(parser)
    args = parser.parse_args()

    if args.dataset == "mabe":
        missing = [(n, v) for n, v in [
            ("--pretrain-stage-dir", args.pretrain_stage_dir),
            ("--finetune-stage-dir", args.finetune_stage_dir),
            ("--pretrain-split-file", args.pretrain_split_file),
            ("--finetune-split-file", args.finetune_split_file),
        ] if v is None]
        if missing:
            parser.error(f"MABe dataset requires: {', '.join(n for n, _ in missing)}")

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

    args.out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    print(f"Using device: {device}")

    # Resolve cache roots (cached MABe22 layout: <root>/pretrain, <root>/finetune)
    if args.ethzoom_cache_root is None and args.pretrain_stage_dir is not None:
        args.ethzoom_cache_root = args.pretrain_stage_dir.parent / "ethzoom_mabe_cache"

    pretrain_cache_root = args.ethzoom_cache_root / "pretrain" if args.ethzoom_cache_root else None
    finetune_cache_root = args.ethzoom_cache_root / "finetune" if args.ethzoom_cache_root else None

    print(f"Pretrain cache root: {pretrain_cache_root}")
    print(f"Finetune cache root: {finetune_cache_root}")

    # ==========================================================================
    # CalMS21 data loading
    # ==========================================================================
    calms21_train_kps = calms21_train_lbl = calms21_train_entries = calms21_train_meta = None
    calms21_test_kps  = calms21_test_lbl  = calms21_test_entries  = calms21_test_meta  = None
    _train_entry_n_mice: List[int] = []
    _test_entry_n_mice:  List[int] = []
    _json_mutually_exclusive: bool = True
    _has_variable_mice: bool = False

    # =========================================================================
    # Multi-dataset loading (--dataset multi)
    # =========================================================================
    multi_collection: Optional[MultiDatasetCollection] = None
    if args.dataset == "multi":
        multi_collection = build_collection_from_args(
            args, args.seq_len, args.window_size, args.window_stride
        )

    if args.dataset in ("calms21", "crim13", "mabe_json", "mouse_lockbox"):
        is_crim13 = args.dataset == "crim13"
        print(f"\nLoading {'CRIM13' if is_crim13 else ('Mouse Lockbox' if args.dataset == 'mouse_lockbox' else ('MABe JSON' if args.dataset == 'mabe_json' else 'CalMS21'))} dataset...")
        use_json = args.calms21_train_json is not None and args.calms21_test_json is not None
        if use_json:
            train_seq_names, calms21_train_mouse, calms21_train_labels, _label_names, _train_n_mice_map, _json_meta = \
                load_calms21_task1_json(args.calms21_train_json)
            test_seq_names, calms21_test_mouse, calms21_test_labels, _, _test_n_mice_map, _ = \
                load_calms21_task1_json(args.calms21_test_json, label_names=_label_names)
        else:
            all_seq_names, _mouse_data, _labels_data = load_calms21_raw(args.calms21_data)
            _label_names = _CALMS21_LABEL_NAMES
            train_seq_names = all_seq_names[:56]
            test_seq_names  = all_seq_names[56:]
            calms21_train_mouse = calms21_test_mouse = _mouse_data
            calms21_train_labels = calms21_test_labels = _labels_data
            _train_n_mice_map = {}
            _test_n_mice_map  = {}
            _json_meta = {"n_mice": _CALMS21_NUM_MICE, "mutually_exclusive": True, "vocab": {}}
        _img_w = 1.0 if (is_crim13 or args.dataset in ("mabe_json", "mouse_lockbox")) else _CALMS21_IMG_W
        _img_h = 1.0 if (is_crim13 or args.dataset in ("mabe_json", "mouse_lockbox")) else _CALMS21_IMG_H
        _sample_kp = next(iter(calms21_train_mouse["mouse_0"].values()))
        _num_kp = _sample_kp.shape[1]
        calms21_train_kps, calms21_train_lbl, calms21_train_entries, calms21_train_meta, _train_entry_n_mice = \
            _build_calms21_split(train_seq_names, calms21_train_mouse, calms21_train_labels,
                                 args.seq_len, args.window_size, args.window_stride,
                                 label_names=_label_names, img_w=_img_w, img_h=_img_h,
                                 num_mice=_json_meta["n_mice"], num_keypoints=_num_kp,
                                 actual_n_mice_map=_train_n_mice_map)
        calms21_test_kps, calms21_test_lbl, calms21_test_entries, calms21_test_meta, _test_entry_n_mice = \
            _build_calms21_split(test_seq_names, calms21_test_mouse, calms21_test_labels,
                                 args.seq_len, args.window_size, args.window_stride,
                                 label_names=_label_names, img_w=_img_w, img_h=_img_h,
                                 num_mice=_json_meta["n_mice"], num_keypoints=_num_kp,
                                 actual_n_mice_map=_test_n_mice_map)
        label_names = _label_names
        _json_mutually_exclusive = _json_meta["mutually_exclusive"]
        _unique_n_mice = sorted(set(_train_n_mice_map.values()) | set(_test_n_mice_map.values()))
        _has_variable_mice = len(_unique_n_mice) > 1
        if _has_variable_mice:
            print(f"  Variable mouse count detected: {_unique_n_mice} (will train separate classifiers per group)")
        print(f"  Train chunks: {calms21_train_kps.shape}  entries: {len(calms21_train_entries)}")
        print(f"  Test  chunks: {calms21_test_kps.shape}   entries: {len(calms21_test_entries)}")

    # =========================================================================
    # 1. PRETRAINING
    # =========================================================================
    pretrain_model = None

    if not args.skip_pretrain:
        print("\n" + "="*60)
        print("PRETRAINING PHASE")
        print("="*60)

        if multi_collection is not None:
            pretrain_kps, _ds_ids, _vmasks = multi_collection.pretrain_data()
            # (N, seq_len, N_MAX, K_MAX, 2) → (N, seq_len, N_MAX*K_MAX*2)
            train_data = pretrain_kps.reshape(
                len(pretrain_kps), pretrain_kps.shape[1], MD_N_MAX * MD_K_MAX * 2
            )
            train_meta = {}
            print(f"[multi] Pretrain: {len(train_data)} chunks across "
                  f"{len(multi_collection.dataset_names())} datasets: "
                  f"{multi_collection.dataset_names()}")
        elif args.dataset in ("calms21", "crim13", "mabe_json", "mouse_lockbox"):
            train_data = calms21_train_kps  # (N, seq_len, M*K*2)
            train_meta = calms21_train_meta
        else:
            pretrain_splits = load_splits(args.pretrain_split_file)
            pretrain_ids = collect_split_ids(pretrain_splits, args.pretrain_split)
            print(f"Pretrain videos: {len(pretrain_ids)}")

            train_data, train_meta = load_ethzoom_keypoints(
                pretrain_cache_root, "train", pretrain_ids,
                limit_windows=args.limit_windows,
                dlc_keypoints_root=args.dlc_keypoints_root,
                apply_mask=not args.keep_raw_keypoints,
            )

        # Determine num_keypoints from data
        num_keypoints = train_data.shape[-1] // 2
        args.num_keypoints = num_keypoints
        
        # The HoA target is a histogram of per-coordinate velocities, so there
        # is one feature per input coordinate (train_data is (N, T, M*K*2)) and
        # the model's output_dim is overridden to N_hoa_features * hoa_bins.
        N_hoa_features = train_data.shape[-1] 
        req_output_dim = N_hoa_features * args.hoa_bins
        
        print(f"[Info] Setting model output_dim to {req_output_dim} (Features={N_hoa_features} * Bins={args.hoa_bins}) for HoA Reconstruction.")
        
        # output_dim sizes the reconstruction head only; the backbone uses
        # token_dim / hidden_dim from args.

        # Build stage windows (one per stage, not per layer)
        # Only used if --linear-window-schedule is not set
        stage_windows = [args.local_window, args.medium_window, args.global_window]
        if args.linear_window_schedule:
            total_layers = args.num_stages * args.layers_per_stage
            print(f"Using LINEAR window schedule: {args.local_window} -> {args.global_window} across {total_layers} layers")
        else:
            print(f"Stage windows (3 independent 4-layer ALBERTs): {stage_windows}")

        # Create model with 3 independent ALBERT stages
        pretrain_model = ProgressiveMultiScaleModel(
            seq_len=train_data.shape[1],
            num_keypoints=num_keypoints,
            window_size=args.window_size,
            window_stride=args.window_stride,
            hidden_dim=args.hidden_dim, # Backbone internal dim
            token_dim=args.token_dim,
            output_dim=req_output_dim,  # HoA flattened size (N_hoa_features * hoa_bins)
            num_stages=args.num_stages,
            layers_per_stage=args.layers_per_stage,
            albert_heads=args.albert_heads,
            stage_windows=stage_windows,
            linear_window_schedule=args.linear_window_schedule,
            local_window=args.local_window,
            global_window=args.global_window,
            hoa_enable=True,
            hoa_bins=args.hoa_bins,
            hoa_from="keypoints",
        ).to(device)

        print(f"\nModel created with {sum(p.numel() for p in pretrain_model.parameters()):,} parameters")

        # Load checkpoint if provided
        if args.pretrain_ckpt and args.pretrain_ckpt.exists():
            state = torch.load(args.pretrain_ckpt, map_location=device)
            if isinstance(state, dict) and "model_state_dict" in state:
                pretrain_model.load_state_dict(state["model_state_dict"], strict=False)
            else:
                pretrain_model.load_state_dict(state, strict=False)
            print(f"Loaded checkpoint from {args.pretrain_ckpt}")

        # Build loader — switches to on-the-fly HoA when targets would exceed RAM
        train_loader = _make_pretrain_loader(
            train_data, batch_size=args.batch_size,
            hoa_bins=args.hoa_bins, horizon=5,
            num_workers=getattr(args, "num_workers", 4),
        )

        # Optimizer with warmup
        optimizer = torch.optim.AdamW(
            pretrain_model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )

        def warmup_lambda(epoch):
            if epoch < args.warmup_epochs:
                return (epoch + 1) / args.warmup_epochs
            return 1.0

        last_epoch_val = args.start_epoch - 2 if args.start_epoch > 1 else -1
        if last_epoch_val >= 0:
            for pg in optimizer.param_groups:
                pg.setdefault("initial_lr", pg["lr"])

        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, warmup_lambda, last_epoch=last_epoch_val,
        )

        # Training loop
        best_loss = float('inf')
        for epoch in range(args.start_epoch, args.epochs + 1):
            metrics = train_epoch(pretrain_model, train_loader, optimizer, device, args, epoch,
                                  subsample=args.pretrain_subsample)
            scheduler.step()

            print(f"Epoch {epoch}: loss={metrics['total_loss']:.4f}, "
                  f"recon={metrics['recon_loss']:.4f}, hoa={metrics['hoa_loss']:.4f}")

            if metrics['total_loss'] < best_loss:
                best_loss = metrics['total_loss']
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': pretrain_model.state_dict(),
                    'stage_windows': stage_windows,
                    'args': vars(args),
                }, args.out_dir / "progressive_pretrain_best.pt")

            if epoch % args.save_every == 0:
                torch.save(pretrain_model.state_dict(),
                           args.out_dir / f"progressive_pretrain_epoch{epoch}.pt")

        # Save final
        torch.save(pretrain_model.state_dict(), args.out_dir / "progressive_pretrain_final.pt")

    if args.skip_finetune:
        print("Skipping finetuning.")
        return

    # =========================================================================
    # 2. FINETUNING
    # =========================================================================
    print("\n" + "="*60)
    print("FINETUNING PHASE")
    print("="*60)

    # ── Multi-dataset per-dataset finetune ─────────────────────────────────────
    if multi_collection is not None:
        mlp_hidden = tuple(int(x) for x in args.mlp_hidden.split(",") if x)

        # Initialise encoder if pretrain was skipped
        if pretrain_model is None:
            N_hoa_features = MD_N_MAX * MD_K_MAX * 2
            req_output_dim  = N_hoa_features * args.hoa_bins
            stage_windows   = [args.local_window, args.medium_window, args.global_window]
            pretrain_model  = ProgressiveMultiScaleModel(
                seq_len=args.seq_len,
                num_keypoints=MD_N_MAX * MD_K_MAX,
                window_size=args.window_size,
                window_stride=args.window_stride,
                hidden_dim=args.hidden_dim,
                token_dim=args.token_dim,
                output_dim=req_output_dim,
                num_stages=args.num_stages,
                layers_per_stage=args.layers_per_stage,
                albert_heads=args.albert_heads,
                stage_windows=stage_windows,
                linear_window_schedule=args.linear_window_schedule,
                local_window=args.local_window,
                global_window=args.global_window,
                hoa_enable=True,
                hoa_bins=args.hoa_bins,
                hoa_from="keypoints",
            ).to(device)
            if args.pretrain_ckpt and args.pretrain_ckpt.exists():
                state = torch.load(args.pretrain_ckpt, map_location=device)
                ckpt_sd = state["model_state_dict"] if isinstance(state, dict) and "model_state_dict" in state else state
                pretrain_model.load_state_dict(ckpt_sd, strict=False)
                print(f"[multi] Loaded checkpoint {args.pretrain_ckpt}")

        for ds_name, tr_kps, tr_ann, tr_entries, te_kps, te_ann, te_entries, spec \
                in multi_collection.finetune_splits():
            print(f"\n{'='*60}")
            print(f"DATASET: {ds_name}  "
                  f"(n_mice={spec.n_mice}, n_kp_matched={spec.n_kp}, "
                  f"labels={spec.label_names})")
            print("="*60)

            ds_out = args.out_dir / f"finetune_{ds_name}"
            ds_out.mkdir(parents=True, exist_ok=True)

            def _prep_split(kps_uni, ann, raw_entries):
                N_c = len(kps_uni)
                kps_flat = kps_uni.reshape(N_c, kps_uni.shape[1], MD_N_MAX * MD_K_MAX * 2)
                raw = np.array(raw_entries, dtype=np.int64)  # (N_entries, 3)
                sidx = raw[:, 0];  off = raw[:, 2]
                return kps_flat, sidx, off, ann

            tr_flat, tr_sidx, tr_off, tr_ann_w = _prep_split(tr_kps, tr_ann, tr_entries)
            te_flat, te_sidx, te_off, te_ann_w = _prep_split(te_kps, te_ann, te_entries)

            if len(tr_flat) == 0 or len(te_flat) == 0:
                print(f"  [skip] {ds_name}: empty train or test split.")
                continue

            ds_tr = KeypointsDataset(keypoints=tr_flat, hoa_bins=args.hoa_bins,
                                     hoa_window=args.hoa_window,
                                     cache_path=str(ds_out / "tr_kps_cache"),
                                     cache=False)
            ds_te = KeypointsDataset(keypoints=te_flat, hoa_bins=args.hoa_bins,
                                     hoa_window=args.hoa_window,
                                     cache_path=str(ds_out / "te_kps_cache"),
                                     cache=False)

            embs_tr = compute_representations(pretrain_model, ds_tr, device, args.rep_batch_size, "concat")
            embs_te = compute_representations(pretrain_model, ds_te, device, args.rep_batch_size, "concat")

            x_tr_raw, keep_tr = build_embedding_matrix(embs_tr, None, (tr_sidx, tr_off))
            x_te_raw, keep_te = build_embedding_matrix(embs_te, None, (te_sidx, te_off))

            x_tr = x_tr_raw[keep_tr];  y_tr = tr_ann_w[keep_tr]
            x_te = x_te_raw[keep_te];  y_te = te_ann_w[keep_te]

            if len(x_tr) == 0:
                print(f"  [skip] {ds_name}: no valid training embeddings.")
                continue

            x_mean = x_tr.mean(axis=0);  x_std = x_tr.std(axis=0) + 1e-8
            x_tr_n = (x_tr - x_mean) / x_std
            x_te_n = (x_te - x_mean) / x_std

            ds_labels = spec.label_names or [f"label_{i}" for i in range(y_tr.shape[1])]
            print_label_distribution(y_tr, ds_labels, f"{ds_name}/train")
            print_label_distribution(y_te, ds_labels, f"{ds_name}/test")

            if spec.mutually_exclusive:
                clf = build_classifier(x_tr.shape[1], len(ds_labels), args.classifier,
                                       mlp_hidden, args.mlp_style).to(device)
                opt = torch.optim.Adam(clf.parameters(), lr=args.lr_mlp,
                                       weight_decay=args.weight_decay_mlp)
                loss_fn = nn.CrossEntropyLoss()
                y_tr_int = torch.from_numpy(y_tr.argmax(axis=1)).long()
                tr_ld = DataLoader(TensorDataset(torch.from_numpy(x_tr_n).float(), y_tr_int),
                                   batch_size=args.batch_size_mlp, shuffle=True, drop_last=False)
                clf.train()
                for ep in range(1, args.epochs_mlp + 1):
                    for xb, yb in tr_ld:
                        opt.zero_grad()
                        loss_fn(clf(xb.to(device)), yb.to(device)).backward()
                        opt.step()
                    if ep == 1 or ep % 50 == 0 or ep == args.epochs_mlp:
                        print(f"  [clf/{ds_name}] epoch={ep}")
                torch.save(clf.state_dict(), ds_out / "classifier_final.pt")
                np.savez(ds_out / "norm.npz", x_mean=x_mean, x_std=x_std)
                for sn, xs_n, ys in [("train", x_tr_n, y_tr), ("test", x_te_n, y_te)]:
                    probs = predict_probabilities_softmax(clf, xs_n, args.batch_size_mlp, device)
                    preds = argmax_to_onehot(probs).astype(np.int64)
                    compute_f1_per_class(ys, preds, sn, ds_labels)
            else:
                clf = train_multilabel_classifier(
                    x_tr_n, y_tr, None, None, x_te_n, y_te, ds_labels,
                    args.classifier, mlp_hidden, args.mlp_style,
                    args.epochs_mlp, args.batch_size_mlp, args.lr_mlp,
                    args.weight_decay_mlp, args.pred_threshold, device,
                )
                torch.save(clf.state_dict(), ds_out / "classifier_final.pt")
                np.savez(ds_out / "norm.npz", x_mean=x_mean, x_std=x_std)
                te_probs = predict_probabilities(clf, x_te_n, args.batch_size_mlp, device)
                te_preds = threshold_predictions(te_probs, args.pred_threshold)
                compute_f1_per_class(y_te, te_preds, "test", ds_labels)

        return  # multi-dataset finetune complete — skip single-dataset path below
    # ── end multi-dataset finetune ─────────────────────────────────────────────

    if args.dataset in ("calms21", "crim13", "mabe_json", "mouse_lockbox"):
        _calms21_splits = {
            "train": (calms21_train_kps, calms21_train_lbl, calms21_train_entries, calms21_train_meta),
            "test":  (calms21_test_kps,  calms21_test_lbl,  calms21_test_entries,  calms21_test_meta),
        }
        finetune_splits = None
    else:
        finetune_index = load_index(args.finetune_stage_dir)
        label_names = finetune_index.get("label_names") or []
        print(f"Label names: {label_names}")
        finetune_splits = load_splits(args.finetune_split_file)

    x_splits, y_splits, mask_splits = {}, {}, {}
    keypoints_splits = {}
    layer_embs_splits = {}
    datasets_splits = {}

    for split_name in ("train", "val", "test"):
        if args.dataset in ("calms21", "crim13", "mabe_json", "mouse_lockbox"):
            if split_name not in _calms21_splits:
                continue
            keypoints, y_all, entries, meta = _calms21_splits[split_name]
        else:
            split_ids = finetune_splits.get(split_name, [])
            if not split_ids:
                continue
            keypoints, meta = load_ethzoom_keypoints(
                finetune_cache_root, split_name, split_ids,
                limit_windows=args.limit_windows,
                dlc_keypoints_root=args.dlc_keypoints_root,
                apply_mask=not args.keep_raw_keypoints,
                interpolate=True,
            )
            entries, _, y_all = _build_ethzoom_entries(finetune_cache_root, split_name)

        # Create dataset for extraction
        dataset = KeypointsDataset(
            keypoints=keypoints,
            hoa_bins=args.hoa_bins,
            hoa_window=args.hoa_window,
            cache_path=str(args.out_dir / f"finetune_{split_name}_cache"),
            cache=False,
        )

        # Initialize model if needed
        if pretrain_model is None:
            total_input_dim = dataset.input_size
            num_keypoints = total_input_dim // 4
            args.num_keypoints = num_keypoints
            
            # --- Finetuning model init ---
            # The dataset returns K*4 features per frame: keypoints (K*2)
            # followed by action features (K*2). N_hoa_features is K*2.
            N_hoa_features = total_input_dim // 2 
            req_output_dim = N_hoa_features * args.hoa_bins

            stage_windows = [args.local_window, args.medium_window, args.global_window]
            # Compute extract_layers as stage boundaries (end of each stage)
            extract_layers = [args.layers_per_stage * (i + 1) for i in range(args.num_stages)]

            pretrain_model = ProgressiveMultiScaleModel(
                seq_len=dataset.input_feats.shape[1],
                num_keypoints=num_keypoints,
                window_size=args.window_size,
                window_stride=args.window_stride,
                hidden_dim=args.hidden_dim, # Params match pretraining
                token_dim=args.token_dim,
                output_dim=req_output_dim,  # matches pretraining output dim
                num_stages=args.num_stages,
                layers_per_stage=args.layers_per_stage,
                albert_heads=args.albert_heads,
                stage_windows=stage_windows,
                linear_window_schedule=args.linear_window_schedule,
                local_window=args.local_window,
                global_window=args.global_window,
                hoa_enable=True,
                hoa_bins=args.hoa_bins,
                hoa_from="keypoints",
            ).to(device)

            if args.pretrain_ckpt and args.pretrain_ckpt.exists():
                state = torch.load(args.pretrain_ckpt, map_location=device)
                if isinstance(state, dict) and "model_state_dict" in state:
                    pretrain_model.load_state_dict(state["model_state_dict"], strict=False)
                else:
                    pretrain_model.load_state_dict(state, strict=False)

        # Extract representations (using concatenated embeddings from layers 4, 8, 12)
        embs = compute_representations(
            pretrain_model, dataset, device, args.rep_batch_size, embed_type="concat"
        )

        # Align with labels
        x_all, keep_mask = build_embedding_matrix(embs, meta, entries)

        y_all = y_all[keep_mask]
        x_all = x_all[keep_mask]

        # Debug: print label statistics before sanitization
        print(f"[DEBUG] {split_name}: y_all shape={y_all.shape}")
        if y_all.size > 0:
            print(f"[DEBUG] {split_name}: y_all has NaN: {np.isnan(y_all).any()}, NaN count: {np.isnan(y_all).sum()}")
            print(f"[DEBUG] {split_name}: y_all min={np.nanmin(y_all):.3f}, max={np.nanmax(y_all):.3f}")
            print(f"[DEBUG] {split_name}: samples with all labels >= 0: {(y_all >= 0).all(axis=1).sum()}")
            print(f"[DEBUG] {split_name}: samples with any label >= 0: {(y_all >= 0).any(axis=1).sum()}")
        else:
            print(f"[DEBUG] {split_name}: y_all is EMPTY! No entries loaded from finetune cache.")
            print(f"[DEBUG] {split_name}: Check that .pt files have 'frame_labels' field")

        y_clean, valid_mask = sanitize_labels(y_all, args.label_valid_mode)

        print(f"[DEBUG] {split_name}: valid_mask sum={valid_mask.sum()} / {len(valid_mask)} (mode={args.label_valid_mode})")

        x_splits[split_name] = x_all
        y_splits[split_name] = y_clean
        mask_splits[split_name] = valid_mask

        # Store for visualization
        if args.generate_gifs:
            keypoints_splits[split_name] = keypoints
            datasets_splits[split_name] = dataset
            # Extract ALL layers for visualization (1..12)
            total_layers = args.layers_per_stage * args.num_stages
            viz_extract_layers = list(range(1, total_layers + 1))
            
            layer_embs = compute_layer_embeddings_for_viz(
                pretrain_model, dataset, device, args.rep_batch_size,
                layer_indices=viz_extract_layers
            )
            # Convert tensors to numpy
            layer_embs = {k: v.numpy() for k, v in layer_embs.items()}
            layer_embs_splits[split_name] = layer_embs
            datasets_splits[f"{split_name}_meta"] = meta
            datasets_splits[f"{split_name}_entries"] = entries

    # =========================================================================
    # 3. TRAIN CLASSIFIER
    # =========================================================================
    print("\n" + "="*60)
    print("TRAINING CLASSIFIER")
    print("="*60)

    x_train = x_splits["train"][mask_splits["train"]]
    y_train = y_splits["train"][mask_splits["train"]]

    if len(x_train) == 0:
        print(f"\n[ERROR] No valid training samples after label sanitization!")
        print(f"[ERROR] Total samples before mask: {len(x_splits['train'])}")
        print(f"[ERROR] Valid samples (mask_splits['train'].sum()): {mask_splits['train'].sum()}")
        print(f"[ERROR] Current --label-valid-mode: {args.label_valid_mode}")
        print(f"[ERROR] Try using --label-valid-mode any or --label-valid-mode none")
        raise ValueError("No valid training samples. Check labels or use --label-valid-mode any")

    x_val = x_splits.get("val")
    y_val = y_splits.get("val")
    if x_val is not None:
        x_val = x_val[mask_splits["val"]]
        y_val = y_val[mask_splits["val"]]

    x_test = x_splits.get("test")
    y_test = y_splits.get("test")
    if x_test is not None:
        x_test = x_test[mask_splits["test"]]
        y_test = y_test[mask_splits["test"]]

    mlp_hidden = tuple(int(x) for x in args.mlp_hidden.split(",") if x)
    if args.dataset == "mabe_json":
        mutually_exclusive = _json_mutually_exclusive
    else:
        mutually_exclusive = (args.dataset in ("calms21", "crim13"))

    # For mabe_json datasets with variable mouse counts: determine per-split entry n_mice
    _entry_n_mice_splits: Dict[str, np.ndarray] = {}
    if args.dataset == "mabe_json" and _has_variable_mice:
        # Map each valid training/test entry back to its actual n_mice
        # _train_entry_n_mice and _test_entry_n_mice are parallel to the raw entries arrays
        # After mask_splits filtering, we need the same-length arrays
        for sn, raw_nm_list in [("train", _train_entry_n_mice), ("test", _test_entry_n_mice)]:
            if sn in mask_splits:
                raw_nm = np.array(raw_nm_list)
                _entry_n_mice_splits[sn] = raw_nm[mask_splits[sn]]

    if mutually_exclusive:
        # CalMS21: 4 mutually exclusive classes → CrossEntropyLoss
        # Normalize embeddings (z-score)
        x_mean = x_train.mean(axis=0)
        x_std  = x_train.std(axis=0) + 1e-8
        x_train_norm = (x_train - x_mean) / x_std

        clf = build_classifier(x_train.shape[1], len(label_names), args.classifier, mlp_hidden, args.mlp_style).to(device)
        opt = torch.optim.Adam(clf.parameters(), lr=args.lr_mlp, weight_decay=args.weight_decay_mlp)
        loss_fn = nn.CrossEntropyLoss()
        y_train_int = torch.from_numpy(y_train.argmax(axis=1)).long()
        train_ds_cls = TensorDataset(torch.from_numpy(x_train_norm).float(), y_train_int)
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
                _tloss += loss.item() * xb.size(0); _cnt += xb.size(0)
            if epoch == 1 or epoch % 50 == 0 or epoch == args.epochs_mlp:
                print(f"[train] epoch={epoch} loss={_tloss / max(_cnt,1):.4f}")
        torch.save(clf.state_dict(), args.out_dir / "classifier_final.pt")
        np.savez(args.out_dir / "classifier_final_norm.npz", x_mean=x_mean, x_std=x_std)

        print("\n--- Final Evaluation ---")
        for _sn, _xs, _ys in [("train", x_train, y_train),
                               ("val",   x_val,   y_val),
                               ("test",  x_test,  y_test)]:
            if _xs is None or _ys is None:
                continue
            _xs_norm = (_xs - x_mean) / x_std
            probs = predict_probabilities_softmax(clf, _xs_norm, args.batch_size_mlp, device)
            preds = argmax_to_onehot(probs).astype(np.int64)
            compute_f1_per_class(_ys, preds, _sn, label_names)
        return

    elif args.per_task_mlp:
        # Train separate MLPs for each task
        per_task_models = train_per_task_classifiers(
            x_train, y_train, x_val, y_val,
            x_test, y_test, label_names,
            args.classifier, mlp_hidden, args.mlp_style,
            args.epochs_mlp, args.batch_size_mlp, args.lr_mlp, args.weight_decay_mlp,
            args.pred_threshold, device
        )

        # Final evaluation on the test split
        print("\n--- Final Evaluation (Per-Task MLPs) ---")
        if x_test is not None and y_test is not None:
            test_probs = predict_probabilities_per_task(per_task_models, label_names, x_test, args.batch_size_mlp, device)
            test_preds = threshold_predictions(test_probs, args.pred_threshold)
            compute_f1_per_class(y_test, test_preds, "test_final", label_names)

        # Save per-task classifiers
        classifiers_dir = args.out_dir / "classifiers_per_task"
        classifiers_dir.mkdir(parents=True, exist_ok=True)
        for task_name, model in per_task_models.items():
            torch.save(model.state_dict(), classifiers_dir / f"classifier_{task_name}.pt")
        print(f"Saved {len(per_task_models)} per-task classifiers to: {classifiers_dir}")

        # For visualization compatibility, wrap the per-task models
        classifier_model = None  # Will use per_task_models instead
    else:
        per_task_models = None
        if _has_variable_mice and args.dataset == "mabe_json":
            # Train one multi-label classifier per unique actual n_mice group, then evaluate jointly
            _unique_n = sorted(set(int(v) for v in _entry_n_mice_splits.get("train", np.array([]))))
            _clfs_by_n: Dict[int, Any] = {}
            for n_val in _unique_n:
                _tr_nm_mask = _entry_n_mice_splits.get("train", np.array([])) == n_val
                if not _tr_nm_mask.any():
                    continue
                x_tr_n = x_train[_tr_nm_mask]
                y_tr_n = y_train[_tr_nm_mask]
                x_mean_n = x_tr_n.mean(axis=0)
                x_std_n  = x_tr_n.std(axis=0) + 1e-8
                print(f"\n--- Training multi-label classifier for n_mice={n_val} ({_tr_nm_mask.sum()} samples) ---")
                pc_n = y_tr_n.sum(axis=0).clip(1)
                nc_n = (len(y_tr_n) - y_tr_n.sum(axis=0)).clip(1)
                pw_n = torch.from_numpy(nc_n / pc_n).float().to(device)
                clf_n = build_classifier(x_tr_n.shape[1], y_tr_n.shape[1], args.classifier, mlp_hidden, args.mlp_style).to(device)
                opt_n = torch.optim.AdamW(clf_n.parameters(), lr=args.lr_mlp, weight_decay=args.weight_decay_mlp)
                loss_fn_n = nn.BCEWithLogitsLoss(pos_weight=pw_n)
                ds_n = TensorDataset(torch.from_numpy((x_tr_n - x_mean_n) / x_std_n).float(),
                                     torch.from_numpy(y_tr_n).float())
                ldr_n = DataLoader(ds_n, batch_size=args.batch_size_mlp, shuffle=True, drop_last=False)
                clf_n.train()
                for epoch in range(1, args.epochs_mlp + 1):
                    for xb, yb in ldr_n:
                        xb, yb = xb.to(device), yb.to(device)
                        opt_n.zero_grad()
                        loss_fn_n(clf_n(xb), yb).backward()
                        opt_n.step()
                torch.save(clf_n.state_dict(), args.out_dir / f"classifier_n{n_val}.pt")
                _clfs_by_n[n_val] = (clf_n, x_mean_n, x_std_n)

            # Joint evaluation across all n_mice groups
            print("\n--- Final Evaluation (joint per-n_mice) ---")
            for _sn, _xs, _ys in [("train", x_train, y_train), ("val", x_val, y_val), ("test", x_test, y_test)]:
                if _xs is None or _ys is None:
                    continue
                _nm_arr = _entry_n_mice_splits.get(_sn, np.array([]))
                all_preds = np.zeros((_xs.shape[0], len(label_names)), dtype=np.int64)
                for n_val, (clf_n, x_mean_n, x_std_n) in _clfs_by_n.items():
                    nm_mask = _nm_arr == n_val
                    if not nm_mask.any():
                        continue
                    x_nm = (_xs[nm_mask] - x_mean_n) / x_std_n
                    clf_n.eval()
                    p = predict_probabilities(clf_n, x_nm, args.batch_size_mlp, device)
                    all_preds[nm_mask] = threshold_predictions(p, args.pred_threshold)
                compute_f1_per_class(_ys, all_preds, _sn, label_names)
            classifier_model = None
        else:
            # Train a single multi-label MLP
            classifier_model = train_multilabel_classifier(
                x_train, y_train, x_val, y_val,
                x_test, y_test, label_names,
                args.classifier, mlp_hidden, args.mlp_style,
                args.epochs_mlp, args.batch_size_mlp, args.lr_mlp, args.weight_decay_mlp,
                args.pred_threshold, device
            )

            # Final evaluation
            print("\n--- Final Evaluation ---")
            if x_test is not None and y_test is not None:
                test_probs = predict_probabilities(classifier_model, x_test, args.batch_size_mlp, device)
                test_preds = threshold_predictions(test_probs, args.pred_threshold)
                compute_f1_per_class(y_test, test_preds, "test_final", label_names)

            # Save classifier
            torch.save(classifier_model.state_dict(), args.out_dir / "classifier_final.pt")

    # =========================================================================
    # 4. VISUALIZATION
    # =========================================================================
    if args.generate_gifs:
        print("\n" + "="*60)
        print("VISUALIZATION PHASE")
        print("="*60)
        
        gif_out = args.gif_output_dir or (args.out_dir / "gifs")
        gif_out.mkdir(parents=True, exist_ok=True)
        print(f"Saving visualizations to: {gif_out}")
        
        # Determine split (prefer test)
        viz_split = "test" if "test" in keypoints_splits else ("val" if "val" in keypoints_splits else "train")
        
        if viz_split in keypoints_splits:
            viz_kps = keypoints_splits[viz_split]
            viz_embs = layer_embs_splits[viz_split]
            viz_meta = datasets_splits[f"{viz_split}_meta"]
            viz_entries = datasets_splits[f"{viz_split}_entries"]
            
            num_samples = viz_kps.shape[0]
            seq_len = viz_kps.shape[1]
            num_tasks = y_splits[viz_split].shape[1] if viz_split in y_splits else len(label_names)
            
            # Reconstruct GT labels for visualization (sample-level)
            gt_labels_vis = np.full((num_samples, seq_len, num_tasks), -1, dtype=np.float32)
            
            # Re-fetch raw labels
            if args.dataset in ("calms21", "crim13", "mabe_json", "mouse_lockbox"):
                label_array_raw = _calms21_splits[viz_split][1]  # y_all for that split
            else:
                _, _, label_array_raw = _build_ethzoom_entries(finetune_cache_root, viz_split)

            idx_map = {(Path(m["cache_path"]), int(m["sample_idx"])): i for i, m in enumerate(viz_meta)}

            for i, entry in enumerate(viz_entries):
                key = (Path(entry["cache_path"]), int(entry["sample_idx"]))
                s_idx = idx_map.get(key)
                if s_idx is not None:
                    off = entry["offset"]
                    if off < seq_len and i < len(label_array_raw):
                        gt_labels_vis[s_idx, off] = label_array_raw[i][:num_tasks]
            
            # Generate Predictions
            concat_indices = [args.layers_per_stage * (stage+1) for stage in range(args.num_stages)]
            valid_concat_indices = [l for l in concat_indices if l in viz_embs]
            
            pred_labels_vis = np.full((num_samples, seq_len, num_tasks), -1, dtype=np.float32)

            if valid_concat_indices:
                cat_emb = np.concatenate([viz_embs[l] for l in valid_concat_indices], axis=-1)

                bs_idx = 0
                while bs_idx < num_samples:
                    be_idx = min(bs_idx + args.rep_batch_size, num_samples)
                    chunk = cat_emb[bs_idx:be_idx]
                    B_c, T_c, D_c = chunk.shape

                    flat = chunk.reshape(-1, D_c)
                    if args.per_task_mlp and per_task_models is not None:
                        probs = predict_probabilities_per_task(per_task_models, label_names, flat, args.batch_size_mlp, device)
                    else:
                        probs = predict_probabilities(classifier_model, flat, args.batch_size_mlp, device)
                    preds = threshold_predictions(probs, args.pred_threshold)

                    pred_labels_vis[bs_idx:be_idx] = preds.reshape(B_c, T_c, -1)
                    bs_idx = be_idx
            
            # --- Sample selection using a diversity score ---
            diversity_scores = np.zeros(num_samples, dtype=np.float32)

            for sample_i in range(num_samples):
                sample_gt = gt_labels_vis[sample_i]  # (T, num_tasks)

                # Count labeled frames (where label >= 0)
                labeled_mask = (sample_gt >= 0)
                num_labeled_frames = labeled_mask.any(axis=1).sum()

                if num_labeled_frames == 0:
                    continue

                # Count tasks that have at least one positive label
                tasks_with_positives = 0
                temporal_variation = 0

                for task_idx in range(num_tasks):
                    task_labels = sample_gt[:, task_idx]
                    valid_labels = task_labels[task_labels >= 0]

                    if len(valid_labels) > 0:
                        has_positive = (valid_labels > 0.5).any()
                        has_negative = (valid_labels < 0.5).any()

                        if has_positive:
                            tasks_with_positives += 1

                        # Reward temporal variation
                        if has_positive and has_negative:
                            temporal_variation += 1

                # Diversity score
                diversity_scores[sample_i] = (
                    tasks_with_positives * 10 +
                    temporal_variation * 5 +    
                    min(num_labeled_frames, seq_len) * 0.1 
                )

            # Sort by diversity score
            sorted_indices = np.argsort(-diversity_scores)
            valid_indices = [i for i in sorted_indices if diversity_scores[i] > 0]
            sample_indices = valid_indices[:args.num_gif_samples]

            if len(sample_indices) < args.num_gif_samples:
                labeled_frame_counts = (gt_labels_vis >= 0).any(axis=2).sum(axis=1)
                fallback_indices = np.argsort(-labeled_frame_counts)
                for idx in fallback_indices:
                    if idx not in sample_indices:
                        sample_indices.append(idx)
                    if len(sample_indices) >= args.num_gif_samples:
                        break
            
            print(f"Generating {len(sample_indices)} GIFs from {viz_split} split.")
            print(f"  Selected scores: {[f'{diversity_scores[i]:.1f}' for i in sample_indices[:5]]}")

            generate_finetune_visualization_gif(
                keypoints_raw=viz_kps,
                layer_embeddings=viz_embs,
                gt_labels=gt_labels_vis,
                pred_labels=pred_labels_vis,
                label_names=label_names,
                sample_indices=sample_indices,
                out_dir=gif_out,
                fps=args.gif_fps
            )

    print("\n" + "="*60)
    print("TRAINING COMPLETE")
    print(f"Output directory: {args.out_dir}")
    print("="*60)


if __name__ == "__main__":
    main()
