"""
Visualization utilities for multi-animal social training.

Functions:
    generate_social_visualization_gif  - Animated GIF: keypoints skeleton + GT/pred task bars
    save_social_comparison_image       - Static PNG grid of all individual encoder layers
    save_confusion_matrix_summary      - Grid of per-class 2×2 confusion matrices
    select_diverse_samples             - Stratified sample selection for visualization
    select_samples_for_visualization   - Select samples with GT diversity + match/mismatch diversity
"""

import io
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import imageio
import imageio.v3 as iio
import seaborn as sns
from tqdm import tqdm

from mice_pipeline import (
    cosine_self_similarity,
    MOUSE_COLORS,
    PLOT_MOUSE_START_END,
    interpolate_missing_keypoints,
)

_GT_COLOR   = "black"
_PRED_COLOR = "#d62728"  # red


def _draw_mouse(ax, kps_m: np.ndarray, color: str,
                skeleton: Optional[List[Tuple[int, int]]] = None) -> None:
    """Plot one mouse's keypoints + skeleton lines at one frame."""
    K = kps_m.shape[0]
    for j in range(K):
        ax.plot(kps_m[j, 0], kps_m[j, 1], "o", color=color, markersize=3)
    if skeleton is None:
        skeleton = PLOT_MOUSE_START_END
    for a, b in skeleton:
        if a < K and b < K:
            ax.plot([kps_m[a, 0], kps_m[b, 0]],
                    [kps_m[a, 1], kps_m[b, 1]], color=color, linewidth=1)


def _select_gif_samples(
    sample_data: Dict, num_samples: int, num_tasks: int
) -> List[Any]:
    """Round-robin GT-diversity sample selection."""
    scored = []
    for key, tl in sample_data.items():
        gt = tl["gt"]
        if gt.ndim == 2 and gt.shape[0] > 0:
            bucket = frozenset(
                j for j in range(min(gt.shape[1], num_tasks))
                if (gt[:, j] > 0.5).any()
            )
        else:
            bucket = frozenset()
        scored.append((key, bucket))

    buckets: Dict[Any, List] = defaultdict(list)
    for key, bucket in scored:
        buckets[bucket].append(key)

    bucket_order = sorted(buckets.keys(), key=lambda b: len(buckets[b]))
    pointers = {b: 0 for b in bucket_order}
    selected: List = []
    seen: set = set()
    while len(selected) < num_samples:
        advanced = False
        for b in bucket_order:
            if len(selected) >= num_samples:
                break
            idx = pointers[b]
            if idx < len(buckets[b]):
                key = buckets[b][idx]
                pointers[b] += 1
                if key not in seen:
                    selected.append(key)
                    seen.add(key)
                    advanced = True
        if not advanced:
            break
    return selected


def _render_single_gif(
    kps_flat: np.ndarray,
    timeline: dict,
    label_names: List[str],
    out_path: Path,
    num_mice: int,
    num_keypoints: int,
    fps: int,
    max_frames: int,
    skeleton: Optional[List[Tuple[int, int]]],
    pred_threshold: float,
    recon_kps_flat: Optional[np.ndarray] = None,
) -> None:
    """
    Render one GIF.

    Layout without reconstruction:
      left col (full height) : GT keypoint skeleton
      right col              : broken-barh task strips (GT + Pred rows)

    Layout with reconstruction:
      upper-left : GT keypoint skeleton
      lower-left : reconstructed keypoint skeleton (from kp_recon_head)
      right col  : broken-barh task strips (GT + Pred rows)
    """
    T = min(kps_flat.shape[0], max_frames)
    offsets  = timeline["offsets"]
    gt_arr   = timeline["gt"]    # (W, C)
    pred_arr = timeline["pred"]  # (W, C)
    num_tasks = len(label_names)

    if T == 0 or len(offsets) == 0:
        return

    # Reshape & interpolate GT keypoints
    M, K = num_mice, num_keypoints
    if M * K * 2 != kps_flat.shape[1]:
        M = max(1, kps_flat.shape[1] // (K * 2))
    try:
        kps = kps_flat[:T].reshape(T, M, K, 2)
    except ValueError:
        return
    try:
        kps = interpolate_missing_keypoints(kps)
    except Exception:
        pass

    # Reshape reconstructed keypoints (NaN where not covered)
    recon_kps = None
    if recon_kps_flat is not None:
        try:
            recon_kps = recon_kps_flat[:T].reshape(T, M, K, 2)
        except Exception:
            recon_kps = None

    # Build T-length frame arrays (one slot per frame index)
    gt_frames   = np.zeros((T, num_tasks), dtype=float)
    pred_frames = np.zeros((T, num_tasks), dtype=float)
    for i, off in enumerate(offsets):
        t_idx = int(off)
        if 0 <= t_idx < T:
            gt_frames[t_idx] = np.maximum(gt_arr[i], 0)
            p = pred_arr[i]
            if not np.any(np.isnan(p)):
                pred_frames[t_idx] = (p > pred_threshold).astype(float)

    # Precompute broken_barh spans once
    series = [("GT", gt_frames, _GT_COLOR), ("Pred", pred_frames, _PRED_COLOR)]
    n_series = len(series)
    precomputed_bars: List[List] = []
    for j in range(num_tasks):
        row_bars = []
        for _, arr, _ in series:
            row_bars.append(
                [(float(t), 1.0) for t in range(T) if arr[t, j] > 0.5]
            )
        precomputed_bars.append(row_bars)

    # Figure layout
    strip_h       = max(0.5 * n_series, 1.0)
    fig_h         = max(1.5 + strip_h * num_tasks, 6.0)
    height_ratios = [1] + [n_series] * num_tasks
    n_rows        = num_tasks + 1
    # Left column split point: upper half → GT, lower half → Recon
    split_row     = (n_rows + 1) // 2   # ceiling half

    mouse_patches = [
        mpatches.Patch(color=MOUSE_COLORS[m % len(MOUSE_COLORS)], label=f"Mouse {m+1}")
        for m in range(M)
    ]

    frames_out = []
    for t in tqdm(range(T), desc=f"Rendering {out_path.name}", leave=False):
        fig = plt.figure(figsize=(16, fig_h))
        gs  = fig.add_gridspec(
            n_rows, 2,
            width_ratios=[1, 2],
            height_ratios=height_ratios,
            hspace=0.4, wspace=0.25,
        )

        # ── GT keypoint skeleton ───────────────────────────────────────────
        if recon_kps is not None:
            ax_kp = fig.add_subplot(gs[:split_row, 0])   # upper-left
        else:
            ax_kp = fig.add_subplot(gs[:, 0])             # full left col
        ax_kp.set_xlim(0, 1); ax_kp.set_ylim(1, 0)
        ax_kp.set_aspect("equal"); ax_kp.axis("off")
        ax_kp.set_title(f"GT  (frame {t}/{T-1})", fontsize=9)
        for m in range(M):
            _draw_mouse(ax_kp, kps[t, m], MOUSE_COLORS[m % len(MOUSE_COLORS)], skeleton)
        ax_kp.legend(handles=mouse_patches, fontsize=7, loc="lower right")

        # ── Reconstructed keypoints — lower-left (only when available) ────
        if recon_kps is not None:
            ax_rc = fig.add_subplot(gs[split_row:, 0])
            ax_rc.set_xlim(0, 1); ax_rc.set_ylim(1, 0)
            ax_rc.set_aspect("equal"); ax_rc.axis("off")
            ax_rc.set_title("Recon", fontsize=9)
            for m in range(M):
                frame_kps = recon_kps[t, m]
                # Skip if all NaN (frame not covered by any window midpoint)
                if not np.all(np.isnan(frame_kps)):
                    _draw_mouse(ax_rc, np.nan_to_num(frame_kps, nan=0.0),
                                MOUSE_COLORS[m % len(MOUSE_COLORS)], skeleton)

        # ── Color legend (top of task col) ────────────────────────────────
        ax_leg = fig.add_subplot(gs[0, 1])
        ax_leg.axis("off")
        ax_leg.legend(
            handles=[mpatches.Patch(color=c, label=n) for n, _, c in series],
            loc="center", fontsize=9, ncol=2, frameon=False,
        )
        ax_leg.set_title("Ground Truth vs Prediction", fontsize=10, fontweight="bold")

        # ── Task bar strips (task col, one row per task) ───────────────────
        for j, task_name in enumerate(label_names):
            ax = fig.add_subplot(gs[j + 1, 1])
            ax.set_xlim(0, float(T)); ax.set_ylim(0, n_series)
            ax.set_title(task_name, fontsize=8, loc="left", pad=2)
            ax.set_xlabel("Frame" if j == num_tasks - 1 else "", fontsize=7)
            ax.tick_params(axis="x", labelsize=7)

            for row_idx, (_, _, color) in enumerate(series):
                bars = precomputed_bars[j][row_idx]
                if bars:
                    ax.broken_barh(bars, (row_idx + 0.08, 0.84),
                                   facecolors=color, alpha=0.85, linewidth=0)
                ax.axhline(y=row_idx, color="lightgray", linewidth=0.4, zorder=0)

            ax.set_yticks([i + 0.5 for i in range(n_series)])
            ax.set_yticklabels([n for n, _, _ in series], fontsize=7)
            ax.tick_params(axis="y", length=0)
            ax.axvline(x=float(t), color="red", linewidth=1.5, alpha=0.85, zorder=5)

        plt.tight_layout()
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=80)
        plt.close(fig)
        buf.seek(0)
        frames_out.append(iio.imread(buf))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    iio.imwrite(str(out_path), frames_out, fps=fps, loop=0)
    print(f"  Saved: {out_path}")


def generate_social_visualization_gif(
    keypoints_raw: np.ndarray,
    entries: list,
    label_array: np.ndarray,
    pred_probs: np.ndarray,
    meta: list,
    label_names: List[str],
    out_dir: Path,
    num_mice: int = 2,
    num_keypoints: int = 7,
    fps: int = 5,
    max_frames: int = 64,
    num_samples: int = 10,
    skeleton: Optional[List[Tuple[int, int]]] = None,
    pred_threshold: float = 0.5,
    recon_kps_raw: Optional[np.ndarray] = None,
):
    """
    Generate GIFs comparing GT vs model predictions.

    Layout without reconstruction:
      left  : GT skeleton (full height)
      right : broken-barh task strips (GT row + Pred row per task)

    Layout with reconstruction (recon_kps_raw provided):
      upper-left : GT skeleton
      lower-left : reconstructed skeleton from kp_recon_head
      right      : broken-barh task strips

    Args:
        keypoints_raw  : (N_chunks, T, M*K*2) normalised keypoints
        entries        : list of {cache_path, sample_idx, offset} dicts (per window)
        label_array    : (N_entries, C) GT labels, one row per entry
        pred_probs     : (N_entries, C) predicted probabilities (NaN = invalid entry)
        meta           : list of {cache_path, sample_idx} dicts (per chunk)
        label_names    : task names
        out_dir        : output directory for GIF files
        num_mice       : number of animals
        num_keypoints  : keypoints per animal
        fps            : GIF frame rate
        max_frames     : cap on frames rendered per GIF
        num_samples    : how many GIFs to generate (GT-diversity round-robin)
        skeleton       : list of (i, j) keypoint index pairs to draw as lines;
                         None → use MABe PLOT_MOUSE_START_END
        pred_threshold : probability threshold for classifying a window as positive
        recon_kps_raw  : (N_chunks, T, M*K*2) reconstructed keypoints from
                         kp_recon_head; NaN at frames not covered by any window midpoint;
                         None to omit the reconstruction panel
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    num_tasks = len(label_names)

    # Index: (cache_path str, sample_idx int) → position in keypoints_raw / meta
    idx_map = {
        (str(m["cache_path"]), int(m["sample_idx"])): i
        for i, m in enumerate(meta)
    }

    # Group entries by sample
    sample_data: Dict = defaultdict(lambda: {"offsets": [], "gt": [], "pred": []})
    for ei, e in enumerate(entries):
        key = (str(e["cache_path"]), int(e["sample_idx"]))
        sample_data[key]["offsets"].append(int(e["offset"]))
        gt_vec   = label_array[ei] if ei < len(label_array) else np.zeros(num_tasks)
        pred_vec = pred_probs[ei]  if ei < len(pred_probs)  else np.full(num_tasks, np.nan)
        sample_data[key]["gt"].append(gt_vec)
        sample_data[key]["pred"].append(pred_vec)

    # Sort windows by offset within each sample
    for v in sample_data.values():
        order   = np.argsort(v["offsets"])
        v["offsets"] = [v["offsets"][i] for i in order]
        v["gt"]   = np.stack([v["gt"][i]   for i in order])   # (W, C)
        v["pred"] = np.stack([v["pred"][i] for i in order])   # (W, C)

    selected_keys = _select_gif_samples(sample_data, num_samples, num_tasks)
    print(f"  Selected {len(selected_keys)} samples for GIF generation")

    for key in tqdm(selected_keys, desc="Generating GIFs"):
        si = idx_map.get(key)
        if si is None or si >= len(keypoints_raw):
            continue
        seq_name = f"{Path(key[0]).stem}_s{key[1]}"
        recon_flat = recon_kps_raw[si] if (recon_kps_raw is not None and si < len(recon_kps_raw)) else None
        _render_single_gif(
            kps_flat       = keypoints_raw[si],
            timeline       = sample_data[key],
            label_names    = label_names,
            out_path       = out_dir / f"{seq_name}.gif",
            num_mice       = num_mice,
            num_keypoints  = num_keypoints,
            fps            = fps,
            max_frames     = max_frames,
            skeleton       = skeleton,
            pred_threshold = pred_threshold,
            recon_kps_flat = recon_flat,
        )


def save_social_comparison_image(
    all_layer_sims: List[np.ndarray],
    save_dir: Path,
    sample_id: str,
):
    """Save static comparison showing all individual encoder layers."""
    num_layers = len(all_layer_sims)
    if num_layers == 0:
        return

    cols = 4
    rows = (num_layers + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    axes = axes.flatten()

    for i in range(num_layers):
        ax = axes[i]
        ax.imshow(all_layer_sims[i], aspect='equal', vmin=0, vmax=1, cmap='viridis')
        label = f'Layer {i}' if num_layers > 12 else f'Layer {i+1}'
        ax.set_title(label)
        ax.set_xticks([])
        ax.set_yticks([])

    # Hide unused
    for i in range(num_layers, len(axes)):
        axes[i].axis('off')

    plt.suptitle(f'{sample_id}: Individual Encoder Layers')
    plt.tight_layout()
    plt.savefig(save_dir / f"{sample_id}_layers.png", dpi=100)
    plt.close(fig)


def save_confusion_matrix_summary(
    confusion_data: Dict[str, Dict[str, Any]],
    label_names: List[str],
    config_name: str,
    save_dir: Path,
):
    """
    Save a grid of confusion matrices (one per class) as an image.
    confusion_data: Dict mapping class_name -> {'TP': ..., 'TN': ..., 'FP': ..., 'FN': ...}
    """
    save_dir.mkdir(parents=True, exist_ok=True)

    # Classes including None
    sorted_keys = label_names + ["None"]
    valid_keys = [k for k in sorted_keys if k in confusion_data]

    if not valid_keys:
        return

    num_classes = len(valid_keys)
    cols = min(4, num_classes)
    rows = (num_classes + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4 * rows))
    if num_classes == 1:
        axes = [axes]
    else:
        axes = axes.flatten()

    for i, cls_name in enumerate(valid_keys):
        ax = axes[i]
        metrics = confusion_data[cls_name]

        # 2x2 Matrix: [[TN, FP], [FN, TP]]
        # Row 0: True Neg, Row 1: True Pos
        # Col 0: Pred Neg, Col 1: Pred Pos
        matrix = np.array([
            [metrics['TN'], metrics['FP']],
            [metrics['FN'], metrics['TP']]
        ])

        # Normalize for color mapping
        total = matrix.sum()
        norm_matrix = matrix / total if total > 0 else matrix

        ax.imshow(norm_matrix, cmap='Blues', vmin=0, vmax=1)

        # Add text annotations
        for r in range(2):
            for c in range(2):
                val = matrix[r, c]
                color = "white" if norm_matrix[r, c] > 0.5 else "black"
                ax.text(c, r, str(int(val)), ha="center", va="center", color=color, fontsize=12, fontweight='bold')

        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(['Pred 0', 'Pred 1'])
        ax.set_yticklabels(['True 0', 'True 1'])
        ax.set_title(f"{cls_name}\nF1={metrics['f1']:.3f}")

    # Hide unused axes
    for i in range(num_classes, len(axes)):
        axes[i].axis('off')

    plt.suptitle(f"Confusion Matrices: {config_name}", fontsize=16)
    plt.tight_layout()
    plt.savefig(save_dir / f"confusion_matrix_{config_name}.png", dpi=100)
    plt.close(fig)


def select_diverse_samples(
    labels: np.ndarray,
    num_samples: int,
    label_names: List[str],
) -> List[int]:
    """
    Select samples with diverse label patterns for visualization.
    Prioritizes samples with multiple active behaviors and temporal variation.
    """
    num_total = len(labels)
    # Handle window-level labels (N, num_tasks) or frame-level (N, T, num_tasks)
    if labels.ndim == 2:
        labels = labels[:, None, :]

    num_tasks = labels.shape[-1]
    T = labels.shape[1]

    diversity_scores = np.zeros(num_total, dtype=np.float32)

    for sample_i in range(num_total):
        sample_labels = labels[sample_i]  # (T, num_tasks)

        labeled_mask = (sample_labels >= 0)
        num_labeled_frames = labeled_mask.any(axis=1).sum() if labeled_mask.ndim > 1 else labeled_mask.sum()

        if num_labeled_frames == 0:
            continue

        tasks_with_positives = 0
        temporal_variation = 0

        for task_idx in range(num_tasks):
            task_labels = sample_labels[:, task_idx]
            valid_labels = task_labels[task_labels >= 0]

            if len(valid_labels) > 0:
                has_positive = (valid_labels > 0.5).any()
                has_negative = (valid_labels < 0.5).any()

                if has_positive:
                    tasks_with_positives += 1

                if has_positive and has_negative:
                    temporal_variation += 1

        diversity_scores[sample_i] = (
            tasks_with_positives * 10.0 +
            temporal_variation * 5.0 +
            min(num_labeled_frames, 100) * 0.1
        )

    # Sort and select top candidates
    sorted_indices = np.argsort(-diversity_scores)
    candidate_indices = [i for i in sorted_indices if diversity_scores[i] > 0]

    # Stratified selection to ensure different primary behaviors are represented
    selected_indices = []
    seen_behaviors = set()

    # First pass: try to get one sample for each behavior type (if present)
    for idx in candidate_indices:
        sample_labels = labels[idx]  # (T, num_tasks)
        active_behaviors = []
        for task_idx in range(num_tasks):
            if (sample_labels[:, task_idx] > 0.5).any():
                active_behaviors.append(task_idx)

        # If this sample introduces a new behavior, take it
        is_novel = any(b not in seen_behaviors for b in active_behaviors)
        seen_behaviors.update(active_behaviors)

        if is_novel and len(selected_indices) < num_samples:
            selected_indices.append(idx)

    # Second pass: fill remaining slots with highest diversity scores
    if len(selected_indices) < num_samples:
        for idx in candidate_indices:
            if idx not in selected_indices:
                selected_indices.append(idx)
                if len(selected_indices) >= num_samples:
                    break

    return sorted(list(set(selected_indices)))[:num_samples]


def select_samples_for_visualization(
    gt_labels: np.ndarray,    # (N, num_tasks) — per-sample GT labels (0/1)
    pred_labels: np.ndarray,  # (N, num_tasks) — per-sample predicted labels (0/1)
    num_samples: int,
    label_names: List[str],
) -> List[int]:
    """
    Select samples for GIF visualization with two simultaneous goals:
      1. GT label diversity — different behavior combinations across selected samples.
      2. Prediction quality diversity — roughly half samples where the model predicts
         well (high agreement with GT) and half where it predicts poorly (low agreement),
         so the viewer sees both success and failure cases.

    Returns indices sorted in ascending order.
    """
    N = len(gt_labels)
    if N == 0 or num_samples == 0:
        return []

    # Per-sample agreement: fraction of classes where GT == pred
    agree = (gt_labels == pred_labels).mean(axis=1)   # (N,) in [0, 1]

    # GT activity count (how many behaviors are positive)
    gt_n_active = gt_labels.sum(axis=1)               # (N,)

    # GT behavioral signature for diversity enforcement
    gt_sig = [tuple(gt_labels[i].astype(int).tolist()) for i in range(N)]

    AGREE_THR = 0.7   # threshold separating "good" from "bad" match

    # Sort good-match pool: prefer high GT activity, then high agreement
    good_pool = sorted(
        [i for i in range(N) if agree[i] >= AGREE_THR],
        key=lambda i: (-gt_n_active[i], -agree[i]),
    )
    # Sort bad-match pool: prefer high GT activity, then lowest agreement (clearest failures)
    bad_pool = sorted(
        [i for i in range(N) if agree[i] < AGREE_THR],
        key=lambda i: (-gt_n_active[i], agree[i]),
    )

    n_good_want = max(1, num_samples // 2)
    n_bad_want  = num_samples - n_good_want

    def _greedy_diverse(pool: List[int], n_want: int, seen_sigs: set):
        """Pick up to n_want samples from pool, preferring unseen GT signatures."""
        chosen: List[int] = []
        seen = set(seen_sigs)
        # First pass: only take samples that introduce a new GT signature
        for idx in pool:
            if len(chosen) >= n_want:
                break
            sig = gt_sig[idx]
            if sig not in seen:
                chosen.append(idx)
                seen.add(sig)
        # Second pass: fill remaining slots with any unused index
        if len(chosen) < n_want:
            taken = set(chosen)
            for idx in pool:
                if len(chosen) >= n_want:
                    break
                if idx not in taken:
                    chosen.append(idx)
                    taken.add(idx)
        return chosen, seen

    selected_good, seen_sigs = _greedy_diverse(good_pool, n_good_want, set())
    selected_bad,  seen_sigs = _greedy_diverse(bad_pool,  n_bad_want,  seen_sigs)
    selected = selected_good + selected_bad

    # Fill any remaining slots from either pool (prefer diversity in GT activity)
    if len(selected) < num_samples:
        taken = set(selected)
        remaining = sorted(
            [i for i in range(N) if i not in taken],
            key=lambda i: (-gt_n_active[i], -agree[i]),
        )
        for idx in remaining:
            selected.append(idx)
            if len(selected) >= num_samples:
                break

    return sorted(selected[:num_samples])
