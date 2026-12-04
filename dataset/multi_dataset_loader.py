"""
dataset/multi_dataset_loader.py
================================
Shared utilities for multi-dataset pretraining across:
    calms21, crim13, adaptablesnail, niftygoldfinch, mabe (MABe22), mouse_lockbox

Design
------
- Universal keypoint space: K_max = 12 (the MABe22 mouse skeleton)
  Keypoints are placed at their canonical universal index based on body-part identity.
  If a dataset uses a different name for the same body part, a synonym table maps it.
  If no exact match exists, the closest-meaning keypoint is used (e.g. neck→head_midpoint,
  left_hip→left_hindpaw, left_shoulder→left_forepaw, lateral_left→left_hindpaw).
  Keypoints with no reasonable universal match are dropped (with a warning).
  mouse_lockbox (27 kp) is projected onto the 12 universal slots; unmatched
  keypoints are dropped.
- Universal mice space: N_max = 4 (maximum mice across all datasets)
  Missing mice slots are zero-padded.
- Validity mask (N_max, K_max) is returned alongside every chunk so that
  reconstruction / HoA losses are only computed on actually-present entries.

Keypoint Counts by Dataset
---------------------------
  calms21       :  7 kp  (nose, r_ear, l_ear, neck, r_body, l_body, tail_base)    → 7/7
  crim13        :  7 kp  (ear_left, ear_right, hip_left, hip_right, neck, nose, tail_base) → 7/7
  mabe (MABe22) : 12 kp  (MABe 2022 mouse skeleton)                                → 12/12
  mouse_lockbox : 27 kp  (DLC superanimal_topviewmouse — projected to 12 slots)
  adaptablesnail: 10 kp  (body_center, ear_left/right, lateral_left/right, neck,   → 10/10
                           nose, tail_base, tail_midpoint, tail_tip)
  niftygoldfinch: dynamic (read from JSON bodypart_names field)

Universal vocabulary (K_max=12) is defined by MABe's keypoint set.
Approximate synonym mappings used:
  neck           → head_midpoint
  left_shoulder  → left_forepaw   (front-left limb attachment)
  right_shoulder → right_forepaw
  left_hip       → left_hindpaw   (rear-left limb attachment)
  right_hip      → right_hindpaw
  l_body/lateral_left/left_midside  → left_hindpaw   (body-side approximate)
  r_body/lateral_right/right_midside → right_hindpaw
  tail_midpoint  → mid_backend    (mid tail/body region)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

# ── Global constants ──────────────────────────────────────────────────────────

N_MAX: int = 4   # maximum number of animals across all datasets
K_MAX: int = 12  # universal keypoint space size (defined by the MABe22 skeleton)

# Known static keypoint counts per dataset name (raw counts before universal projection)
_STATIC_N_KP: Dict[str, int] = {
    "calms21":      7,
    "crim13":       7,
    "mabe":        12,
    "mouse_lockbox": 27,  # raw 27; projected to 12 via kp_mapping
    "mabe_json":    None,  # dynamic — read from JSON
}

_STATIC_N_MICE: Dict[str, int] = {
    "calms21":      2,
    "crim13":       2,
    "mabe":         1,
    "mouse_lockbox": 1,
    "mabe_json":    None,  # dynamic — read from JSON
}


# ── Universal keypoint vocabulary (MABe22 — 12 kp) ────────────────────────────
# Defined by the MABe22 mouse skeleton.
# All other datasets map to this space; approximate synonyms handle imperfect matches.
# mouse_lockbox (27 kp) is projected onto these 12 slots.

UNIVERSAL_KP_NAMES: List[str] = [
    "nose",           # 0
    "left_ear",       # 1
    "right_ear",      # 2
    "head_midpoint",  # 3  (neck maps here as closest head/neck analogue)
    "left_forepaw",   # 4  (left_shoulder maps here)
    "right_forepaw",  # 5  (right_shoulder maps here)
    "mouse_center",   # 6  (body_center, center, centroid)
    "left_hindpaw",   # 7  (left_hip, l_body, lateral_left, left_midside map here)
    "right_hindpaw",  # 8  (right_hip, r_body, lateral_right, right_midside map here)
    "tail_base",      # 9
    "mid_backend",    # 10 (tail_midpoint maps here as closest)
    "tail_end",       # 11 (tail_tip)
]
assert len(UNIVERSAL_KP_NAMES) == K_MAX

_UNIVERSAL_KP_IDX: Dict[str, int] = {n: i for i, n in enumerate(UNIVERSAL_KP_NAMES)}

# Synonym table: maps variant spellings / dataset-specific names to canonical universal names.
# All values must appear in UNIVERSAL_KP_NAMES.
# Approximate mappings (closest-meaning) are used where no exact match exists.
KP_SYNONYMS: Dict[str, str] = {
    # ears — different left/right orderings
    "l_ear":           "left_ear",
    "r_ear":           "right_ear",
    "ear_left":        "left_ear",
    "ear_right":       "right_ear",
    # neck/head → head_midpoint (neck is closest to head_midpoint in the 12-kp vocab)
    "neck":            "head_midpoint",
    # centroid aliases → mouse_center
    "center":          "mouse_center",
    "centroid":        "mouse_center",
    "body_center":     "mouse_center",
    # shoulders → forepaws (front-limb attachment point, closest front limb)
    "left_shoulder":   "left_forepaw",
    "right_shoulder":  "right_forepaw",
    "shoulder_left":   "left_forepaw",
    "shoulder_right":  "right_forepaw",
    # hips → hindpaws (rear-limb attachment point, closest rear limb)
    "left_hip":        "left_hindpaw",
    "right_hip":       "right_hindpaw",
    "hip_left":        "left_hindpaw",
    "hip_right":       "right_hindpaw",
    # body sides → hindpaw (approximate: lateral/midside points are in the rear body half)
    "l_body":          "left_hindpaw",
    "r_body":          "right_hindpaw",
    "lateral_left":    "left_hindpaw",
    "lateral_right":   "right_hindpaw",
    "left_midside":    "left_hindpaw",
    "right_midside":   "right_hindpaw",
    # tail
    "tail_tip":        "tail_end",
    "tail_end":        "tail_end",
    # tail midpoint / mid-body → mid_backend (closest)
    "tail_midpoint":   "mid_backend",
}


def _canonical_name(raw: str) -> Optional[str]:
    """
    Return the canonical universal keypoint name for *raw*, or None if unmatched.

    Lookup order:
      1. Exact match in UNIVERSAL_KP_NAMES
      2. Synonym table (case-insensitive on raw)
      3. Case-insensitive exact match in UNIVERSAL_KP_NAMES
    """
    # 1. Exact match
    if raw in _UNIVERSAL_KP_IDX:
        return raw
    # 2. Synonym table
    syn = KP_SYNONYMS.get(raw) or KP_SYNONYMS.get(raw.lower())
    if syn is not None:
        return syn
    # 3. Case-insensitive exact match
    raw_lower = raw.lower()
    for name in UNIVERSAL_KP_NAMES:
        if name.lower() == raw_lower:
            return name
    return None


def build_kp_mapping(kp_names: List[str], dataset_name: str = "") -> List[int]:
    """
    Map a dataset's local keypoint list to universal indices.

    Returns
    -------
    mapping : list of length len(kp_names)
        mapping[i] = universal index (0 .. K_MAX-1) for local keypoint i,
        or -1 if this keypoint has no universal match.

    Prints a summary of matched / unmatched keypoints.
    """
    mapping: List[int] = []
    unmatched: List[str] = []

    for i, raw in enumerate(kp_names):
        canon = _canonical_name(raw)
        if canon is not None:
            mapping.append(_UNIVERSAL_KP_IDX[canon])
        else:
            mapping.append(-1)
            unmatched.append(raw)

    matched = [n for n, idx in zip(kp_names, mapping) if idx >= 0]
    tag = f"[{dataset_name}] " if dataset_name else ""
    print(f"  {tag}kp mapping: {len(matched)}/{len(kp_names)} matched to universal space"
          + (f", unmatched (dropped): {unmatched}" if unmatched else ""))
    return mapping


# ── Per-dataset metadata ───────────────────────────────────────────────────────

class DatasetSpec:
    """Immutable description of one dataset's keypoint / animal layout."""

    def __init__(
        self,
        name: str,
        n_mice: int,
        n_kp: int,
        kp_names: Optional[List[str]] = None,
        mutually_exclusive: bool = True,
        label_names: Optional[List[str]] = None,
        macro_exclude: Optional[List[str]] = None,
    ):
        self.name = name
        self.n_mice = min(n_mice, N_MAX)
        self.mutually_exclusive = mutually_exclusive
        self.label_names = label_names or []
        # Labels that are not behaviours (e.g. a background class). The probe
        # drops frames that carry only these labels; see utils/periodic_probe.py.
        self.macro_exclude = list(macro_exclude or [])

        raw_names: List[str] = kp_names or [f"kp_{i}" for i in range(n_kp)]

        if n_mice > N_MAX:
            print(f"[multi_dataset] {name}: n_mice={n_mice} > N_MAX={N_MAX}, "
                  f"clamping to {N_MAX}")

        # Build semantic keypoint mapping: local index → universal index (or -1)
        self.kp_names: List[str] = raw_names
        self.kp_mapping: List[int] = build_kp_mapping(raw_names, dataset_name=name)

        # n_kp = number of local keypoints actually mapped to universal space
        self.n_kp = sum(1 for idx in self.kp_mapping if idx >= 0)

        if n_kp > K_MAX and self.n_kp == 0:
            print(f"[multi_dataset] {name}: n_kp={n_kp} > K_MAX={K_MAX} and "
                  f"no keypoints matched universal space — all dropped!")

    @property
    def validity_mask(self) -> np.ndarray:
        """(N_MAX, K_MAX) bool array — True where (mouse, kp) is real data."""
        m = np.zeros((N_MAX, K_MAX), dtype=bool)
        for uni_idx in self.kp_mapping:
            if uni_idx >= 0:
                m[: self.n_mice, uni_idx] = True
        return m

    @property
    def flat_validity_mask(self) -> np.ndarray:
        """(N_MAX * K_MAX * 2,) bool — True for valid coordinate values."""
        return np.repeat(self.validity_mask.reshape(-1), 2)

    def __repr__(self) -> str:
        return (f"DatasetSpec(name={self.name!r}, n_mice={self.n_mice}, "
                f"n_kp_matched={self.n_kp}, n_labels={len(self.label_names)})")


# ── JSON loading helper ────────────────────────────────────────────────────────

def load_calms21_json_spec(json_path: Path, dataset_name: str) -> Tuple[
    Dict,   # seq_name → {"kps": (T, n_mice, n_kp, 2), "annot": (T, n_labels)}
    DatasetSpec,
]:
    """
    Load a CalMS21-format JSON (calms21 / crim13 / mabe_json / mouse_lockbox).

    Returns a dict of sequences and a DatasetSpec inferred from the data.

    JSON format expected:
        {"annotator-id_0": {
            "<seq_id>": {
                "keypoints": (T, n_mice, 2, n_kp),   # or (T, n_mice, n_kp, 2)
                "annotations": (T,) or (T, n_labels),
                "metadata": {"vocab": {...}, "n_mice": int, "keypoint_names": [...],
                             "mutually_exclusive": bool, "macro_exclude": [...]}
            }
        }}
    """
    print(f"  [multi_dataset] Loading {json_path.name} …")
    with open(json_path) as f:
        raw = json.load(f)

    annotator_key = next(iter(raw))
    seqs_raw = raw[annotator_key]
    first = next(iter(seqs_raw.values()))
    meta  = first.get("metadata", {})

    kp_names_raw: List[str] = meta.get("keypoint_names", meta.get("bodypart_names", []))
    vocab: Dict[str, int] = meta.get("vocab", {})
    label_names = [k for k, _ in sorted(vocab.items(), key=lambda x: x[1])]
    mutually_exclusive = bool(meta.get("mutually_exclusive", True))

    # Infer n_kp from data shape
    kps_example = np.array(first["keypoints"])  # may be (T, n_mice, 2, K) or (T, n_mice, K, 2)

    # Infer n_mice: prefer metadata, then static lookup, then actual data shape
    _n_mice_from_shape = kps_example.shape[1]
    n_mice = int(meta.get(
        "n_mice",
        _STATIC_N_MICE.get(dataset_name) or _n_mice_from_shape
    ))
    if kps_example.ndim == 4:
        # Detect axis ordering: if axis 2 == 2 it's (T, M, 2, K); else (T, M, K, 2)
        if kps_example.shape[2] == 2 and kps_example.shape[3] != 2:
            # (T, M, 2, K) → transpose to (T, M, K, 2)
            _needs_transpose = True
            n_kp = kps_example.shape[3]
        else:
            _needs_transpose = False
            n_kp = kps_example.shape[2]
    else:
        raise ValueError(f"Unexpected keypoints shape {kps_example.shape}")

    # Fall back to known keypoint names for datasets that don't embed them in metadata
    _MOUSE_LOCKBOX_KP_NAMES: List[str] = [
        # Full DLC superanimal_topviewmouse 27-kp skeleton.
        # Projected to the 12-kp universal space via build_kp_mapping / KP_SYNONYMS.
        # Names that map to the same universal slot (e.g. neck and head_midpoint)
        # are written in list order, so the later name wins that slot.
        "nose", "left_ear", "right_ear", "left_ear_tip", "right_ear_tip",
        "left_eye", "right_eye", "neck", "mid_back", "mouse_center",
        "mid_backend", "mid_backend2", "mid_backend3", "tail_base", "tail1",
        "tail2", "tail3", "tail4", "tail5", "left_shoulder",
        "left_midside", "left_hip", "right_shoulder", "right_midside",
        "right_hip", "tail_end", "head_midpoint",
    ]
    _KNOWN_KP_NAMES: Dict[str, List[str]] = {
        "calms21":  ["nose", "r_ear", "l_ear", "neck", "r_body", "l_body", "tail_base"],
        "crim13":   ["ear_left", "ear_right", "hip_left", "hip_right", "neck", "nose", "tail_base"],
        # MABe22 12-kp mouse skeleton
        "mabe":     ["nose", "left_ear", "right_ear", "head_midpoint",
                     "left_forepaw", "right_forepaw", "mouse_center",
                     "left_hindpaw", "right_hindpaw", "tail_base", "mid_backend", "tail_end"],
        "mabe_json": ["nose", "left_ear", "right_ear", "head_midpoint",
                      "left_forepaw", "right_forepaw", "mouse_center",
                      "left_hindpaw", "right_hindpaw", "tail_base", "mid_backend", "tail_end"],
        "mouse_lockbox": _MOUSE_LOCKBOX_KP_NAMES,
    }
    if not kp_names_raw and dataset_name in _KNOWN_KP_NAMES:
        known = _KNOWN_KP_NAMES[dataset_name]
        if len(known) == n_kp:
            kp_names_raw = known
        else:
            # Partial match — take as many as we have keypoints
            kp_names_raw = known[:n_kp] if len(known) >= n_kp else known + [f"kp_{i}" for i in range(len(known), n_kp)]
    if not kp_names_raw:
        kp_names_raw = [f"kp_{i}" for i in range(n_kp)]

    spec = DatasetSpec(
        name=dataset_name,
        n_mice=n_mice,
        n_kp=n_kp,
        kp_names=kp_names_raw,   # pass all names; build_kp_mapping drops unmatched ones
        mutually_exclusive=mutually_exclusive,
        label_names=label_names,
        macro_exclude=meta.get("macro_exclude", []),
    )

    seqs: Dict[str, Dict] = {}
    for seq_id, seq_data in seqs_raw.items():
        kps_raw = np.array(seq_data["keypoints"], dtype=np.float32)  # (T, M, {2,K}, {K,2})
        if _needs_transpose:
            kps_raw = kps_raw.transpose(0, 1, 3, 2)  # → (T, M, K, 2)

        annot = np.array(seq_data["annotations"], dtype=np.float32)
        if annot.ndim == 1:
            annot = annot[:, None]  # (T,) → (T, 1)

        kps_raw = normalise_coords(kps_raw, dataset_name)
        seqs[seq_id] = {"kps": kps_raw, "annot": annot}

    return seqs, spec


# ── Coordinate normalisation ───────────────────────────────────────────────────
# Every corpus is expected in [0,1]. Corpora shipped in pixel coordinates are
# rescaled here, by the frame size registered in _DATASET_IMG_SIZE when known.
_NORM_REPORTED: Dict[str, bool] = {}

_DATASET_IMG_SIZE: Dict[str, Tuple[float, float]] = {
    "calms21": (1024.0, 570.0),
}


def normalise_coords(kps: np.ndarray, dataset_name: str) -> np.ndarray:
    """
    Scale (T, M, K, 2) keypoints into [0,1].

    Uses the known frame size when the dataset has one; otherwise falls back to
    an isotropic divide by the observed maximum, which preserves aspect ratio
    (anisotropic scaling would distort velocity and inter-animal distance).
    Data already in [0,1] is returned untouched.
    """
    finite = np.isfinite(kps)
    if not finite.any():
        return kps
    hi = float(np.nanmax(np.abs(kps[finite])))
    if hi <= 1.5:
        return kps

    # Scaled in place: the caller passes a freshly parsed array, and copying a
    # large corpus here would double its memory footprint.
    if kps.dtype != np.float32:
        kps = kps.astype(np.float32)

    if dataset_name in _DATASET_IMG_SIZE:
        w, h = _DATASET_IMG_SIZE[dataset_name]
        kps[..., 0] /= w
        kps[..., 1] /= h
        if not _NORM_REPORTED.get(dataset_name):
            _NORM_REPORTED[dataset_name] = True
            print(f"  [{dataset_name}] coords look like pixels (e.g. max={hi:.1f}); "
                  f"dividing by frame size {w:g}x{h:g} (reported once)")
        return kps

    print(f"  [{dataset_name}] WARNING: coords look like pixels (max={hi:.1f}) but no "
          f"frame size is registered; dividing isotropically by {hi:.1f}. "
          f"Add an entry to _DATASET_IMG_SIZE for a correct aspect ratio.")
    kps /= hi
    return kps


# ── Padding / unification ──────────────────────────────────────────────────────

def pad_keypoints_to_universal(
    kps: np.ndarray,   # (T, n_mice, n_kp_local, 2)  — already normalised to [0,1]
    spec: DatasetSpec,
) -> np.ndarray:
    """
    Map (T, n_mice, n_kp_local, 2) → (T, N_MAX, K_MAX, 2) using semantic alignment.

    Each local keypoint is placed at its canonical universal index (spec.kp_mapping).
    Keypoints with mapping == -1 are dropped.  Missing mice slots stay at 0.
    """
    T = kps.shape[0]
    out = np.zeros((T, N_MAX, K_MAX, 2), dtype=np.float32)
    nm = spec.n_mice
    n_local = kps.shape[2]  # actual local keypoint count in this array

    for local_idx, uni_idx in enumerate(spec.kp_mapping):
        if uni_idx < 0 or local_idx >= n_local:
            continue
        out[:, :nm, uni_idx, :] = kps[:, :nm, local_idx, :]

    return out


def flatten_universal(kps_universal: np.ndarray) -> np.ndarray:
    """
    (T, N_MAX, K_MAX, 2) → (T, N_MAX*K_MAX*2)  flattened feature vector.
    Flat per-frame layout for encoders that take a single feature vector.
    """
    T = kps_universal.shape[0]
    return kps_universal.reshape(T, N_MAX * K_MAX * 2)


def build_windows(
    kps_universal: np.ndarray,  # (T, N_MAX, K_MAX, 2)
    annot: np.ndarray,          # (T, n_labels)
    spec: DatasetSpec,
    seq_len: int,
    window_size: int,
    window_stride: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Tuple]]:
    """
    Slide a window over a sequence to produce chunks.

    Returns
    -------
    kps_chunks  : (N_chunks, seq_len, N_MAX, K_MAX, 2)
    annot_chunks: (N_entries, n_labels)  (one per window frame, not per chunk)
    valid_mask  : (N_MAX, K_MAX) bool — same for every chunk of this sequence
    entries     : list of (chunk_idx, sample_idx=0, window_offset) tuples
    """
    T = kps_universal.shape[0]
    valid_mask = spec.validity_mask

    kps_chunks, annot_windows, entries = [], [], []
    chunk_idx = 0

    for start in range(0, T - seq_len + 1, window_stride):
        end = start + seq_len
        chunk = kps_universal[start:end]           # (seq_len, N_MAX, K_MAX, 2)
        kps_chunks.append(chunk)

        # Slide the annotation window with window_size sub-windows
        for wstart in range(0, seq_len - window_size + 1, window_size):
            wend = wstart + window_size
            annot_windows.append(annot[start + wstart: start + wend].mean(axis=0))
            entries.append((chunk_idx, 0, wstart))

        chunk_idx += 1

    if not kps_chunks:
        return (
            np.zeros((0, seq_len, N_MAX, K_MAX, 2), dtype=np.float32),
            np.zeros((0, spec.n_kp), dtype=np.float32),
            valid_mask,
            [],
        )

    return (
        np.stack(kps_chunks, axis=0),
        np.stack(annot_windows, axis=0) if annot_windows else np.zeros((0, annot.shape[1])),
        valid_mask,
        entries,
    )


# ── Multi-dataset collection ───────────────────────────────────────────────────

class MultiDatasetCollection:
    """
    Loads multiple CalMS21-format JSON datasets, pads all to universal
    (N_MAX, K_MAX) keypoint space, and exposes unified train/test splits.

    Usage
    -----
    collection = MultiDatasetCollection()
    collection.add_json("calms21",       train_json, test_json)
    collection.add_json("mouse_lockbox", train_json, test_json)

    # Pretraining data (all datasets concatenated)
    pretrain_kps, dataset_ids, valid_masks = collection.pretrain_data()

    # Per-dataset evaluation data
    for (ds_name, x_tr, y_tr, e_tr,
         x_te, y_te, e_te, spec) in collection.finetune_splits():
        ...
    """

    def __init__(self, seq_len: int = 64, window_size: int = 20, window_stride: int = 10):
        self.seq_len       = seq_len
        self.window_size   = window_size
        self.window_stride = window_stride

        self._train: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, List]] = {}
        self._test:  Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, List]] = {}
        self._specs: Dict[str, DatasetSpec] = {}

    def add_json(
        self,
        name: str,
        train_json: Union[str, Path],
        test_json: Union[str, Path],
    ) -> "MultiDatasetCollection":
        """Load one dataset from CalMS21-format JSON files.

        Accepts str or Path; raises FileNotFoundError if either file is missing.
        """
        train_json, test_json = Path(train_json), Path(test_json)
        for pth in (train_json, test_json):
            if not pth.is_file():
                raise FileNotFoundError(
                    f"{name}: no such corpus JSON: {pth}\n"
                    f"       (resolved from the working directory "
                    f"{Path.cwd()})")
        train_seqs, spec = load_calms21_json_spec(train_json, name)
        test_seqs,  _    = load_calms21_json_spec(test_json,  name)
        self._specs[name] = spec

        self._train[name] = self._process_seqs(train_seqs, spec)
        self._test[name]  = self._process_seqs(test_seqs,  spec)

        print(f"  [{name}] train: {self._train[name][0].shape[0]} chunks, "
              f"test: {self._test[name][0].shape[0]} chunks  "
              f"(n_mice={spec.n_mice}, n_kp={spec.n_kp}, "
              f"n_labels={len(spec.label_names)})")
        return self

    def _process_seqs(
        self,
        seqs: Dict,
        spec: DatasetSpec,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List]:
        """Pad all sequences and build sliding windows."""
        all_chunks, all_annot, all_entries = [], [], []
        chunk_offset = 0
        valid_mask = spec.validity_mask  # same for all seqs in this dataset

        for seq_id, data in seqs.items():
            kps_raw = data["kps"]     # (T, n_mice, n_kp, 2)
            annot   = data["annot"]   # (T, n_labels)

            kps_uni = pad_keypoints_to_universal(kps_raw, spec)
            chunks, a_chunks, _, entries = build_windows(
                kps_uni, annot, spec,
                self.seq_len, self.window_size, self.window_stride,
            )
            if len(chunks) == 0:
                continue

            # Offset chunk indices
            entries_off = [(ci + chunk_offset, si, wo) for ci, si, wo in entries]
            all_chunks.append(chunks)
            all_annot.append(a_chunks)
            all_entries.extend(entries_off)
            chunk_offset += len(chunks)

        if not all_chunks:
            dummy_kps = np.zeros((0, self.seq_len, N_MAX, K_MAX, 2), dtype=np.float32)
            dummy_ann = np.zeros((0, len(spec.label_names) or 1), dtype=np.float32)
            return dummy_kps, dummy_ann, valid_mask, []

        kps_all  = np.concatenate(all_chunks, axis=0)
        ann_all  = np.concatenate(all_annot,  axis=0)
        return kps_all, ann_all, valid_mask, all_entries

    # ── Public API ────────────────────────────────────────────────────────────

    def pretrain_data(self) -> Tuple[np.ndarray, np.ndarray, List[np.ndarray]]:
        """
        Returns
        -------
        kps_concat  : (N_all_chunks, seq_len, N_MAX, K_MAX, 2)
        dataset_ids : (N_all_chunks,) int  — which dataset each chunk belongs to
        valid_masks : list of (N_MAX, K_MAX) per dataset (indexed by dataset_ids)
        """
        all_kps, all_ids, masks = [], [], []
        for ds_idx, (name, (kps, _, vmask, _)) in enumerate(self._train.items()):
            if len(kps) == 0:
                continue
            all_kps.append(kps)
            all_ids.append(np.full(len(kps), ds_idx, dtype=np.int32))
            masks.append(vmask)

        if not all_kps:
            return (
                np.zeros((0, self.seq_len, N_MAX, K_MAX, 2), dtype=np.float32),
                np.zeros(0, dtype=np.int32),
                [],
            )

        return np.concatenate(all_kps), np.concatenate(all_ids), masks

    def finetune_splits(self):
        """
        Yields (dataset_name, train_kps, train_labels, train_entries,
                test_kps, test_labels, test_entries, spec)
        for each registered dataset.

        kps shape: (N_chunks, seq_len, N_MAX, K_MAX, 2)
        """
        for name in self._specs:
            tr_kps, tr_ann, _, tr_entries = self._train[name]
            te_kps, te_ann, _, te_entries = self._test[name]
            spec = self._specs[name]
            yield name, tr_kps, tr_ann, tr_entries, te_kps, te_ann, te_entries, spec

    def dataset_names(self) -> List[str]:
        return list(self._specs.keys())

    def spec(self, name: str) -> DatasetSpec:
        return self._specs[name]


# ── Flat-feature helpers ──────────────────────────────────────────────────────

def to_flat_features(
    kps_universal: np.ndarray,   # (N, T, N_MAX, K_MAX, 2)
) -> np.ndarray:
    """(N, T, N_MAX, K_MAX, 2) → (N, T, N_MAX*K_MAX*2)."""
    N, T = kps_universal.shape[:2]
    return kps_universal.reshape(N, T, N_MAX * K_MAX * 2)


def flat_validity_mask(spec: DatasetSpec) -> np.ndarray:
    """(N_MAX*K_MAX*2,) bool — True for valid coordinate dimensions."""
    return np.repeat(spec.validity_mask.reshape(-1), 2)


# ── BehaveMAE / PointNet helpers ──────────────────────────────────────────────

def to_behavemae_input(
    kps_universal: np.ndarray,   # (N, T, N_MAX, K_MAX, 2)
) -> np.ndarray:
    """(N, T, N_MAX, K_MAX, 2) → (N, T, N_MAX, K_MAX*2) for BehaveMAE."""
    N, T = kps_universal.shape[:2]
    return kps_universal.reshape(N, T, N_MAX, K_MAX * 2)


def to_pointnet_input(
    kps_universal: np.ndarray,   # (N, T, N_MAX, K_MAX, 2)
) -> Tuple[np.ndarray, np.ndarray]:
    """
    PointNet treats each (mouse, keypoint) pair as a point.
    Returns
    -------
    points     : (N*T, N_MAX*K_MAX, 2)   xy coordinates per point
    (the matching point mask comes from build_point_mask(spec))
    """
    N, T = kps_universal.shape[:2]
    # Merge (mouse, kp) → points axis
    points = kps_universal.reshape(N * T, N_MAX * K_MAX, 2)
    return points


def build_point_mask(spec: DatasetSpec) -> np.ndarray:
    """(N_MAX*K_MAX,) bool — True for valid (mouse, kp) point pairs."""
    return spec.validity_mask.reshape(-1)


# ── Weighted multi-dataset sampler ────────────────────────────────────────────

def build_dataset_weights(
    dataset_ids: np.ndarray,  # (N_all_chunks,) int
    n_datasets: int,
    strategy: str = "uniform",  # "uniform" | "proportional"
) -> np.ndarray:
    """
    Per-sample weights for WeightedRandomSampler so each dataset contributes
    equally regardless of its size.

    strategy
    --------
    "uniform"      – each dataset has equal total weight (small datasets sampled more)
    "proportional" – weight proportional to dataset size (no reweighting)
    """
    counts = np.bincount(dataset_ids, minlength=n_datasets).astype(float)
    counts = np.maximum(counts, 1)

    if strategy == "uniform":
        per_ds_weight = 1.0 / counts           # weight per sample in each dataset
    else:
        per_ds_weight = np.ones(n_datasets)

    weights = per_ds_weight[dataset_ids]
    return weights.astype(np.float32)


# ── Command-line helper ───────────────────────────────────────────────────────

def add_multi_dataset_args(parser) -> None:
    """Add --multi-dataset-* arguments to any training script's argparse parser."""
    grp = parser.add_argument_group("Multi-dataset pretraining")
    grp.add_argument(
        "--multi-dataset-names", nargs="+", default=None,
        metavar="NAME",
        help="Dataset names (calms21 | crim13 | mouse_lockbox | adaptablesnail | "
             "niftygoldfinch | mabe_json). Must pair with --multi-dataset-train-jsons.",
    )
    grp.add_argument(
        "--multi-dataset-train-jsons", nargs="+", default=None,
        metavar="PATH",
        help="Train JSON paths in the same order as --multi-dataset-names.",
    )
    grp.add_argument(
        "--multi-dataset-test-jsons", nargs="+", default=None,
        metavar="PATH",
        help="Test JSON paths in the same order as --multi-dataset-names.",
    )
    grp.add_argument(
        "--multi-dataset-sample-strategy",
        choices=["uniform", "proportional"], default="uniform",
        help="Sampling strategy for multi-dataset batches. "
             "'uniform': each dataset contributes equally regardless of size. "
             "'proportional': sample proportional to dataset size.",
    )


def build_collection_from_args(args, seq_len: int, window_size: int, window_stride: int) \
        -> Optional["MultiDatasetCollection"]:
    """
    Build a MultiDatasetCollection from parsed --multi-dataset-* args.
    Returns None if --multi-dataset-names is not set.
    """
    if not getattr(args, "multi_dataset_names", None):
        return None

    names  = args.multi_dataset_names
    trains = args.multi_dataset_train_jsons
    tests  = args.multi_dataset_test_jsons

    if len(names) != len(trains) or len(names) != len(tests):
        raise ValueError(
            "--multi-dataset-names, --multi-dataset-train-jsons, and "
            "--multi-dataset-test-jsons must have the same number of entries."
        )

    coll = MultiDatasetCollection(seq_len=seq_len, window_size=window_size,
                                  window_stride=window_stride)
    for name, tr, te in zip(names, trains, tests):
        coll.add_json(name, Path(tr), Path(te))

    return coll
