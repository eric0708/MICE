"""
Dataset and data-loading utilities for multi-animal social training.

Classes:
    MultiAnimalDataset          - Dataset generating variable animal count scenarios
    GroupByAnimalCountSampler   - Sampler grouping samples by animal count

Functions:
    collate_same_n              - Collate function for same-N batches
    load_window_level_labels    - Load per-window labels from the cached MABe22 layout
"""

from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from mice_pipeline import _resolve_cache_path, interpolate_missing_keypoints


# =============================================================================
# Multi-Animal Dataset and Sampler
# =============================================================================

class MultiAnimalDataset(Dataset):
    """
    Dataset for multi-animal social training.

    Each sample uses all of its actual animals (no subset generation).
    Samples from different datasets may have different animal counts;
    GroupByAnimalCountSampler ensures same-N batches.
    """

    def __init__(
        self,
        keypoints: np.ndarray,  # (num_samples, T, M*K*2) flattened
        labels: Optional[np.ndarray] = None,
        num_keypoints: int = 12,
        num_mice: int = 3,
        animal_scenarios: List[int] = [1, 2, 3],  # kept for API compatibility, ignored
        samples_per_scenario: Optional[int] = None,  # kept for API compatibility, ignored
        interpolate: bool = False,
        per_sample_n_mice: Optional[np.ndarray] = None,
        per_sample_present: Optional[np.ndarray] = None,
        min_animals: int = 1,
    ):
        """
        Args:
            keypoints: Raw keypoint data (num_samples, T, M*K*2)
            labels: Optional labels (num_samples, T, num_classes) or (num_samples, num_classes)
            num_keypoints: Number of keypoints per mouse
            num_mice: Number of mice in original data (max across all samples)
            animal_scenarios: Ignored — each sample uses its full actual animal count.
            samples_per_scenario: Ignored.
            interpolate: Whether to interpolate missing keypoints
            per_sample_n_mice: (num_samples,) int array; sample i uses the first
                per_sample_n_mice[i] mouse slots. Ignored when per_sample_present
                is given.
            per_sample_present: (num_samples, num_mice) bool — which mouse slots
                carry data in each sample. Supersedes per_sample_n_mice.
            min_animals: drop samples with fewer than this many present animals
                (applies only with per_sample_present). Use 2 for stage-2 social
                training (the objective is pairwise); 1 keeps every sample.
        """
        self.num_keypoints = num_keypoints
        self.num_mice = num_mice
        self.animal_scenarios = animal_scenarios
        self.interpolate = interpolate

        # Reshape keypoints to (num_samples, T, M, K, 2)
        num_samples, T, D = keypoints.shape
        assert D == num_mice * num_keypoints * 2, \
            f"Expected {num_mice * num_keypoints * 2} features, got {D}"

        self.keypoints = keypoints.reshape(num_samples, T, num_mice, num_keypoints, 2)
        self.labels = labels
        self.T = T

        # One entry per sample — use all present mice, no subset enumeration.
        # per_sample_present[i, m] says whether mouse m carries data in sample i
        # and may select any subset of slots; per_sample_n_mice selects a prefix.
        self.index_map = []
        self.n_dropped = 0
        if per_sample_present is not None:
            pres = np.asarray(per_sample_present, dtype=bool)
            if pres.shape != (num_samples, num_mice):
                raise ValueError(
                    f"per_sample_present must have shape "
                    f"{(num_samples, num_mice)}, got {pres.shape}")
            for sample_idx in range(num_samples):
                sel = np.flatnonzero(pres[sample_idx]).tolist()
                if len(sel) < min_animals:
                    continue
                self.index_map.append({
                    'sample_idx': sample_idx,
                    'n_animals': len(sel),
                    'selected_mice': sel,
                })
            self.n_dropped = num_samples - len(self.index_map)
        else:
            if per_sample_n_mice is not None:
                _sample_cap = np.asarray(per_sample_n_mice, dtype=np.int32)
            else:
                _sample_cap = np.full(num_samples, num_mice, dtype=np.int32)
            for sample_idx in range(num_samples):
                actual_n = int(_sample_cap[sample_idx])
                self.index_map.append({
                    'sample_idx': sample_idx,
                    'n_animals': actual_n,
                    'selected_mice': list(range(actual_n)),
                })

        # Build n_animals -> indices mapping for GroupByAnimalCountSampler
        self.n_animals_to_indices = defaultdict(list)
        for idx, info in enumerate(self.index_map):
            self.n_animals_to_indices[info['n_animals']].append(idx)

    def __len__(self):
        return len(self.index_map)

    def get_num_animals(self, idx: int) -> int:
        return self.index_map[idx]['n_animals']

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        info = self.index_map[idx]
        sample_idx = info['sample_idx']
        selected_mice = info['selected_mice']
        n_animals = info['n_animals']

        # Extract keypoints for selected mice: (T, n_animals, K, 2)
        kps = self.keypoints[sample_idx][:, selected_mice, :, :]

        # Interpolate missing keypoints only if requested
        if self.interpolate:
            kps = interpolate_missing_keypoints(kps)

        result = {
            'keypoints': torch.from_numpy(kps).float(),  # (T, N, K, 2)
            'n_animals': n_animals,
            'sample_idx': sample_idx,
            'selected_mice': selected_mice,
        }

        if self.labels is not None:
            # Labels are typically per-sample, not per-mouse
            result['labels'] = torch.from_numpy(self.labels[sample_idx]).float()

        return result


class GroupByAnimalCountSampler(Sampler):
    """Sampler that groups samples by number of animals for efficient batching."""

    def __init__(self, dataset: MultiAnimalDataset, batch_size: int, shuffle: bool = True,
                 rank: int = 0, world_size: int = 1, seed: int = 0):
        """
        rank/world_size shard whole BATCHES across DDP ranks.

        Every batch must hold a single animal count for collate_same_n, so
        sharding is done per batch rather than per sample: each rank builds the
        identical batch list and takes a disjoint stride of it.

        The batch list is shuffled with a private RNG seeded by (seed + epoch),
        so all ranks shuffle identically and partition the same list.
        """
        import random
        self._random = random.Random(seed)
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.rank = rank
        self.world_size = max(1, world_size)
        self.seed = seed
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def _all_batches(self):
        import random
        rng = random.Random(self.seed + self._epoch)
        all_batches = []
        # Sort the groups so every rank enumerates them in the same order.
        for n_animals in sorted(self.dataset.n_animals_to_indices):
            indices = list(self.dataset.n_animals_to_indices[n_animals])
            if self.shuffle:
                rng.shuffle(indices)
            for i in range(0, len(indices), self.batch_size):
                all_batches.append(indices[i:i + self.batch_size])
        if self.shuffle:
            rng.shuffle(all_batches)
        return all_batches

    def __iter__(self):
        all_batches = self._all_batches()
        if self.world_size > 1:
            # Drop the ragged tail so every rank runs the same number of
            # steps (an uneven count would stall the gradient all-reduce).
            n = (len(all_batches) // self.world_size) * self.world_size
            all_batches = all_batches[self.rank:n:self.world_size]
        self._epoch += 1
        for batch in all_batches:
            yield batch

    def __len__(self):
        total = 0
        for indices in self.dataset.n_animals_to_indices.values():
            total += (len(indices) + self.batch_size - 1) // self.batch_size
        if self.world_size > 1:
            return (total // self.world_size)
        return total


def collate_same_n(batch: List[Dict]) -> Dict[str, Any]:
    """Collate function for batches with same N animals."""
    # All samples in batch have same N, so we can stack directly
    keypoints = torch.stack([sample['keypoints'] for sample in batch])  # (B, T, N, K, 2)
    # Permute to (B, N, T, K, 2)
    keypoints = keypoints.permute(0, 2, 1, 3, 4)

    result = {
        'keypoints': keypoints,
        'n_animals': batch[0]['n_animals'],
    }

    if 'labels' in batch[0]:
        result['labels'] = torch.stack([sample['labels'] for sample in batch])

    return result


# =============================================================================
# Window-Level Label Loading
# =============================================================================

def load_window_level_labels(
    cache_root: Path,
    split_name: str,
    video_ids: Sequence[str],
    aggregation: str = "majority",
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """
    Load labels at the WINDOW level from the cached MABe22 layout
    (aligned with load_ethzoom_keypoints).

    Mirrors load_ethzoom_keypoints but extracts labels instead of keypoints.
    Each window gets a single label vector (aggregated across frames).

    Args:
        cache_root: Path to cache directory
        split_name: 'train', 'val', or 'test'
        video_ids: List of video IDs to load
        aggregation: How to aggregate frame labels to window label
            - 'majority': Use most common label per class
            - 'any': 1 if any frame has label, 0 otherwise
            - 'mean': Average across frames

    Returns:
        labels: (num_windows, num_classes) array
        meta: List of metadata dicts per window
    """
    all_labels = []
    all_meta = []
    num_classes = None

    print(f"\n{'='*60}")
    print(f"Loading window-level labels from: {cache_root} (split: {split_name})")
    print(f"Aggregation method: {aggregation}")
    print(f"{'='*60}")

    for vid in video_ids:
        cache_path = _resolve_cache_path(cache_root, split_name, vid)
        if cache_path is None:
            continue

        cached = torch.load(cache_path, map_location="cpu")

        # Get labels tensor - shape: (num_windows, T, num_classes)
        labels_tensor = cached.get("frame_labels_majority")
        if labels_tensor is None:
            labels_tensor = cached.get("frame_labels")
        if labels_tensor is None:
            print(f"  {vid}: No labels found, skipping")
            continue

        # Get mask tensor - shape: (num_windows, T)
        mask_tensor = cached.get("frame_mask_majority")
        if mask_tensor is None:
            mask_tensor = cached.get("frame_mask")

        if torch.is_tensor(labels_tensor):
            labels_np = labels_tensor.cpu().numpy()
        else:
            labels_np = np.array(labels_tensor)

        if torch.is_tensor(mask_tensor):
            mask_np = mask_tensor.cpu().numpy()
        else:
            mask_np = np.array(mask_tensor) if mask_tensor is not None else None

        # Handle different shapes
        if labels_np.ndim == 2:
            # (T, num_classes) - single window
            labels_np = labels_np[None, ...]
        if mask_np is not None and mask_np.ndim == 1:
            mask_np = mask_np[None, ...]

        num_windows = labels_np.shape[0]
        if num_classes is None:
            num_classes = labels_np.shape[-1]

        print(f"  {vid}: {num_windows} windows, labels shape {labels_np.shape}")

        # Aggregate per window
        for window_idx in range(num_windows):
            window_labels = labels_np[window_idx]  # (T, num_classes)
            window_mask = mask_np[window_idx] if mask_np is not None else np.ones(window_labels.shape[0], dtype=bool)

            # Only consider frames with valid labels
            valid_frames = window_mask.astype(bool)
            if not valid_frames.any():
                # No valid labels - use zeros
                window_label = np.zeros(num_classes, dtype=np.float32)
            else:
                valid_labels = window_labels[valid_frames]  # (num_valid, num_classes)

                if aggregation == "majority":
                    # Most common value per class
                    window_label = (valid_labels.mean(axis=0) > 0.5).astype(np.float32)
                elif aggregation == "any":
                    # 1 if any frame has the label
                    window_label = (valid_labels.max(axis=0) > 0.5).astype(np.float32)
                elif aggregation == "mean":
                    # Average probability
                    window_label = valid_labels.mean(axis=0).astype(np.float32)
                else:
                    raise ValueError(f"Unknown aggregation: {aggregation}")

            all_labels.append(window_label)
            all_meta.append({
                "video_id": vid,
                "window_idx": window_idx,
                "num_valid_frames": int(valid_frames.sum()),
            })

    if not all_labels:
        raise RuntimeError("No labels loaded from cache.")

    labels_array = np.stack(all_labels)  # (num_windows, num_classes)

    print(f"\n  Summary: {len(all_labels)} windows, {num_classes} classes")
    print(f"  Label distribution (per class):")
    for c in range(num_classes):
        pos = (labels_array[:, c] > 0.5).sum()
        print(f"    Class {c}: {pos}/{len(labels_array)} positive ({100*pos/len(labels_array):.1f}%)")
    print(f"{'='*60}\n")

    return labels_array, all_meta
