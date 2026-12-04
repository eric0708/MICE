"""
Training and inference routines for the multi-animal social foundation model.

Functions:
    train_social_encoder_epoch      - One epoch of social encoder training
    train_individual_encoder_epoch  - One epoch of individual encoder (HoA-based)
    validate_individual_encoder     - Validation loop for individual encoder
    extract_fused_embeddings        - Inference pass to collect all embeddings
    train_fused_classifier          - MLP training on fused embeddings
    extract_ind_soc_base            - Extract (ind, soc) base embeddings as (N,M,W,D) each
    fuse_embeddings                 - Combine ind/soc for a given emb_type → (N,W,D_out)
"""

import itertools
import random
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from utils.utils import HoALoss
from utils.evaluation import compute_f1_per_class
from mice_pipeline import predict_probabilities, threshold_predictions, build_classifier
from model.social_encoder import MultiAnimalFoundationModel


PARTNER_INTERVENTIONS = ("none", "shuffle", "mask")


def intervene_partners(
    keypoints: torch.Tensor,
    mode: str,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """
    Break the focal-partner relationship in a (B, N, T, K, 2) batch.

    Applied at training time, before the pairwise targets are computed, so the
    targets describe the intervened batch. Slot 0 is treated as focal and
    slots 1..N-1 as partners.

      shuffle  each partner slot is replaced by the same slot from a different
               sample in the batch, preserving per-slot marginals and padding
               while breaking the pairing with the focal animal. Batches are
               uniform in N (GroupByAnimalCountSampler + collate_same_n).
      mask     partners are zeroed, i.e. encoded as absent (padded) slots.

    Single-animal batches (N == 1) are returned unchanged.
    """
    if mode == "none":
        return keypoints
    if mode not in PARTNER_INTERVENTIONS:
        raise ValueError(f"unknown partner intervention {mode!r}; "
                         f"expected one of {PARTNER_INTERVENTIONS}")

    B, N = keypoints.shape[0], keypoints.shape[1]
    if N < 2:
        return keypoints

    if mode == "mask":
        out = keypoints.clone()
        out[:, 1:] = 0.0
        return out

    # mode == "shuffle"
    if B < 2:
        # Nothing to swap with: fall back to masking the partners.
        out = keypoints.clone()
        out[:, 1:] = 0.0
        return out

    out = keypoints.clone()
    for j in range(1, N):
        # Random single B-cycle: each sample takes the partner of its successor.
        # This is a derangement, so every partner is used exactly once and no
        # sample keeps its own partner.
        cyc = torch.randperm(B, generator=generator).to(keypoints.device)
        perm = torch.empty_like(cyc)
        perm[cyc] = cyc.roll(-1)
        out[:, j] = keypoints[perm, j]
    return out


def _unwrap(m: nn.Module) -> nn.Module:
    """
    Return the underlying MultiAnimalFoundationModel from a DataParallel /
    DDP / SocialTrainStep wrapper, so its pairwise heads and attributes can be
    accessed directly.
    """
    inner = m
    # Peel DataParallel / DDP, then SocialTrainStep, so attribute access and
    # the pairwise heads always reach the real MultiAnimalFoundationModel.
    while isinstance(inner, (nn.DataParallel, nn.parallel.DistributedDataParallel)):
        inner = inner.module
    if isinstance(inner, SocialTrainStep):
        inner = inner.core
    return inner
from dataset.social_dataset import MultiAnimalDataset, GroupByAnimalCountSampler, collate_same_n


# =============================================================================
# Training Functions
# =============================================================================

# ---------------------------------------------------------------------------
# Pairwise normalization scale constants.
# All pairwise distances are expressed as multiples of mean body length.
# Features are mapped to [0, 1] so they use the HoA [0, 1] bin range fully.
#
#   kp_dist      : ||kp_i − kp_j|| / (BL × SOC_KP_DIST)     — 2 BL apart  → 1.0
#   vel_diff     : |vel_i − vel_j| / (BL × SOC_VEL_DIFF)     — 2 BL/fr diff → 1.0
#   centroid_dist: ||ctr_i − ctr_j|| / (BL × SOC_CTR_DIST)   — 3 BL apart  → 1.0
#   paw_ear_diff : |pae_i − pae_j| / (BL × SOC_PAW_EAR)      — same scale as individual
#   tail_ext_diff: |tail_i − tail_j| / (BL × SOC_TAIL)        — same scale as individual
# ---------------------------------------------------------------------------
_SOC_KP_DIST_BL  = 2.0   # max expected per-keypoint distance in body-length units
_SOC_VEL_DIFF_BL = 2.0   # max expected velocity difference in body-length/frame units
_SOC_CTR_DIST_BL = 3.0   # max expected centroid-centroid distance in body-length units
_SOC_PAW_EAR_BL  = 0.3   # paw-ear difference normalization
_SOC_TAIL_BL     = 0.7   # tail extension difference normalization


def _compute_pairwise_targets(
    kp_i: torch.Tensor,           # (B, T, K, 2)
    kp_j: torch.Tensor,           # (B, T, K, 2)
    token_centers: torch.Tensor,  # (W,) int
    bins: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute symmetric pairwise supervision targets — all features in [0, 1].

    Feature vector (per frame, per pair) = K*3 + 8 values  (order-independent):

      kp_dist_norm     : K   — ||kp_i − kp_j|| per body-part, / (BL × 2)
      vel_diff_norm    : K*2 — |vel_i − vel_j| per xy per keypoint, / (BL × 2)
      centroid_dist    : 1   — ||ctr_i − ctr_j|| / (BL × 3)        [proximity]
      heading_cos_diff : 1   — (1 + cos(h_j − h_i)) / 2            [parallel=1, anti=0]
      heading_sin_diff : 1   — |sin(h_j − h_i)|                    [collinear=0, perp=1]
      face_to_face     : 1   — chasing=0, face-to-face=1            [approach geometry]
      body_size_diff   : 1   — |bl_i − bl_j| / max(bl_i, bl_j)     [size asymmetry]
      paw_ear_diff     : 1   — |pae_i − pae_j| / (BL × 0.3)        [grooming asymmetry]
      tail_ext_diff    : 1   — |tail_i − tail_j| / (BL × 0.7)      [arousal asymmetry]
      turn_rate_diff   : 1   — ||cs_i − cs_j|| / 2                  [turning synchrony]

    N_feat = K*3 + 8

    Returns:
        feat_hoa_target : (B, W, K*3+8, bins) — local 7-frame HoA over the feature vector
        dist_target     : (B, W, K+1)          — per-body-part dist + centroid dist
                          (both normalised to body-length units; for direct regression)
    """
    B, T, K, _ = kp_i.shape
    kpi = torch.nan_to_num(kp_i, nan=0.0)
    kpj = torch.nan_to_num(kp_j, nan=0.0)

    # Per-sequence mean body length (nose to tail base, or last keypoint for small K)
    tail_base_idx = _KP_TAIL_BASE if K >= 12 else K - 1
    bl_i    = torch.norm(kpi[:, :, _KP_NOSE] - kpi[:, :, tail_base_idx], dim=-1)  # (B, T)
    bl_j    = torch.norm(kpj[:, :, _KP_NOSE] - kpj[:, :, tail_base_idx], dim=-1)
    mean_bl = ((bl_i + bl_j) * 0.5).mean(dim=1, keepdim=True).clamp_min(1e-6)     # (B, 1)
    bl1d    = mean_bl                   # (B, 1) — broadcasts over T
    bl3d    = mean_bl.unsqueeze(-1)     # (B, 1, 1) — broadcasts over (T, K)

    # ── Per-body-part distance (K) ───────────────────────────────────────────
    kp_dist      = torch.norm(kpi - kpj, dim=-1)                            # (B, T, K)
    kp_dist_norm = (kp_dist / (_SOC_KP_DIST_BL * bl3d)).clamp(0.0, 1.0)

    # ── Centroid distance (1) ────────────────────────────────────────────────
    # Centroid over valid (non-zero) keypoints only, so padded slots do not
    # pull it toward the origin (same as _compute_mouse_features_torch).
    _vi      = (kpi.abs().sum(dim=-1) > 1e-8).to(kpi.dtype).unsqueeze(-1)   # (B,T,K,1)
    _vj      = (kpj.abs().sum(dim=-1) > 1e-8).to(kpj.dtype).unsqueeze(-1)
    ctr_i    = (kpi * _vi).sum(dim=2) / _vi.sum(dim=2).clamp_min(1.0)       # (B, T, 2)
    ctr_j    = (kpj * _vj).sum(dim=2) / _vj.sum(dim=2).clamp_min(1.0)
    ctr_dist = torch.norm(ctr_i - ctr_j, dim=-1, keepdim=True)             # (B, T, 1)
    ctr_norm = (ctr_dist / (_SOC_CTR_DIST_BL * bl1d.unsqueeze(-1))).clamp(0.0, 1.0)

    # ── Velocity difference (K*2) ────────────────────────────────────────────
    vel_i     = F.pad(kpi[:, 1:] - kpi[:, :-1], (0, 0, 0, 0, 0, 1), mode='replicate')
    vel_j     = F.pad(kpj[:, 1:] - kpj[:, :-1], (0, 0, 0, 0, 0, 1), mode='replicate')
    vel_diff  = (vel_i - vel_j).abs().reshape(B, T, K * 2)                 # (B, T, K*2)
    vel_norm  = (vel_diff / (_SOC_VEL_DIFF_BL * bl1d.unsqueeze(-1))).clamp(0.0, 1.0)

    # ── Heading vectors ──────────────────────────────────────────────────────
    # Fall back to centroid when the dedicated center keypoint is unavailable
    _center_i = kpi[:, :, _KP_CENTER] if _KP_CENTER < K else ctr_i
    _center_j = kpj[:, :, _KP_CENTER] if _KP_CENTER < K else ctr_j
    h_i = torch.atan2(
        (kpi[:, :, _KP_NOSE] - _center_i)[..., 0],
        (kpi[:, :, _KP_NOSE] - _center_i)[..., 1],
    )  # (B, T)
    h_j = torch.atan2(
        (kpj[:, :, _KP_NOSE] - _center_j)[..., 0],
        (kpj[:, :, _KP_NOSE] - _center_j)[..., 1],
    )

    # heading_cos_diff (1): 1 = parallel, 0 = anti-parallel
    adiff           = h_j - h_i
    heading_cos     = ((1.0 + torch.cos(adiff)) * 0.5).unsqueeze(-1)       # [0,1], (B,T,1)
    # heading_sin_diff (1): 0 = collinear, 1 = perpendicular
    heading_sin     = torch.sin(adiff).abs().unsqueeze(-1)                  # [0,1]

    # ── Face-to-face orientation (1) ────────────────────────────────────────
    # approach: direction of j from i in arena coordinates
    approach    = torch.atan2(ctr_j[..., 1] - ctr_i[..., 1],
                              ctr_j[..., 0] - ctr_i[..., 0])               # (B, T)
    cos_a_i     = torch.cos(approach - h_i)   # +1 = i directly faces j
    cos_a_j     = torch.cos(approach - h_j)   # +1 = j directly faces away from i
    # face_to_face: +1 = both face each other, 0 = chasing / same direction
    # Derivation: face-to-face → cos_a_i=+1, cos_a_j=-1 → product=-1 → result=1
    #             chasing      → cos_a_i=+1, cos_a_j=+1 → product=+1 → result=0
    face_to_face = ((1.0 - cos_a_i * cos_a_j) * 0.5).clamp(0.0, 1.0).unsqueeze(-1)

    # ── Body-size asymmetry (1) ──────────────────────────────────────────────
    max_bl       = torch.maximum(bl_i, bl_j).clamp_min(1e-6)               # (B, T)
    size_diff    = ((bl_i - bl_j).abs() / max_bl).clamp(0.0, 1.0).unsqueeze(-1)

    # ── Paw-ear distance difference (1): grooming asymmetry ─────────────────
    if _KP_FOREPAW_LEFT < K and _KP_FOREPAW_RIGHT < K:
        def _paw_ear(kp: torch.Tensor) -> torch.Tensor:
            return (
                torch.norm(kp[:, :, _KP_FOREPAW_LEFT]  - kp[:, :, _KP_EAR_LEFT],  dim=-1)
                + torch.norm(kp[:, :, _KP_FOREPAW_RIGHT] - kp[:, :, _KP_EAR_RIGHT], dim=-1)
            ) * 0.5  # (B, T)

        paw_ear_diff = (
            (_paw_ear(kpi) - _paw_ear(kpj)).abs() / (_SOC_PAW_EAR_BL * bl1d)
        ).clamp(0.0, 1.0).unsqueeze(-1)
    else:
        paw_ear_diff = torch.zeros(B, T, 1, device=device)

    # ── Tail extension difference (1): arousal asymmetry ────────────────────
    if K >= 12:
        tail_i    = torch.norm(kpi[:, :, _KP_TAIL_TIP] - kpi[:, :, _KP_TAIL_BASE], dim=-1)
        tail_j    = torch.norm(kpj[:, :, _KP_TAIL_TIP] - kpj[:, :, _KP_TAIL_BASE], dim=-1)
        tail_diff = (
            (tail_i - tail_j).abs() / (_SOC_TAIL_BL * bl1d)
        ).clamp(0.0, 1.0).unsqueeze(-1)
    else:
        tail_diff = torch.zeros(B, T, 1, device=device)

    # ── Turn-rate angular distance (1): turning synchrony ───────────────────
    # Encode turn rate as unit 2-vector (cos, sin) then compute L2 distance / 2
    h_change_i   = F.pad(h_i[:, 1:] - h_i[:, :-1], (0, 1), mode='replicate')  # (B, T)
    h_change_j   = F.pad(h_j[:, 1:] - h_j[:, :-1], (0, 1), mode='replicate')
    cs_i         = torch.stack([torch.cos(h_change_i), torch.sin(h_change_i)], dim=-1)
    cs_j         = torch.stack([torch.cos(h_change_j), torch.sin(h_change_j)], dim=-1)
    turn_diff    = (torch.norm(cs_i - cs_j, dim=-1, keepdim=True) * 0.5).clamp(0.0, 1.0)

    # ── Concatenate: K + K*2 + 1+1+1+1+1+1+1+1 = K*3 + 8 ──────────────────
    feat = torch.cat([
        kp_dist_norm,    # K
        vel_norm,        # K*2
        ctr_norm,        # 1
        heading_cos,     # 1
        heading_sin,     # 1
        face_to_face,    # 1
        size_diff,       # 1
        paw_ear_diff,    # 1
        tail_diff,       # 1
        turn_diff,       # 1
    ], dim=-1)  # (B, T, K*3+8)

    N_feat  = feat.shape[-1]
    edges   = torch.linspace(0.0, 1.0, steps=bins + 1, device=device)
    binned  = torch.bucketize(feat, edges).sub_(1).clamp_(0, bins - 1)
    one_hot = F.one_hot(binned.long(), num_classes=bins).float()            # (B, T, N_feat, bins)

    x         = one_hot.permute(0, 2, 3, 1).reshape(B, N_feat * bins, T)
    w_local   = torch.ones(N_feat * bins, 1, 7, device=device)
    local_hoa = (
        F.conv1d(x, w_local, padding=3, groups=N_feat * bins)
        .reshape(B, N_feat, bins, T)
        .permute(0, 3, 1, 2)
    )  # (B, T, N_feat, bins)
    local_hoa = local_hoa / local_hoa.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    feat_hoa_target = local_hoa[:, token_centers]                          # (B, W, K*3+8, bins)

    # Direct regression target: per-body-part distances + centroid distance (B, W, K+1)
    kp_dist_tgt  = (kp_dist[:, token_centers] / (_SOC_KP_DIST_BL * bl3d)).clamp(0.0, 1.0)
    ctr_dist_tgt = (ctr_dist[:, token_centers] / (_SOC_CTR_DIST_BL * bl1d.unsqueeze(-1))).clamp(0.0, 1.0)
    dist_target  = torch.cat([kp_dist_tgt, ctr_dist_tgt], dim=-1)         # (B, W, K+1)

    return feat_hoa_target, dist_target


def _masked_diff_loss(
    pred:   torch.Tensor,  # (B, W, F)
    target: torch.Tensor,  # (B, W, F)
    mask:   torch.Tensor,  # (B, W) bool
    chan_mask: Optional[torch.Tensor] = None,  # (B, F) — live channels
) -> torch.Tensor:
    """MSE loss restricted to positions where mask is True.

    chan_mask restricts the average to live channels, so distances between
    untracked (padded) slots are excluded.

    Implemented with mask weights rather than a boolean gather, so it does not
    force a device->host sync.
    """
    d = (pred - target).pow(2)                                # (B, W, F)
    m = mask.to(d.dtype).unsqueeze(-1)                        # (B, W, 1)
    if chan_mask is None:
        denom = (mask.sum() * d.shape[-1]).clamp_min(1).to(d.dtype)
        return (d * m).sum() / denom
    w = m * chan_mask.to(d.dtype).unsqueeze(1)                # (B, W, F)
    return (d * w).sum() / w.sum().clamp_min(1.0)


def _social_batch_losses(
    fwd_module: nn.Module,
    core: nn.Module,
    keypoints: torch.Tensor,
    hoa_criterion: nn.Module,
    mask_frac: float,
    mask_min_span: int,
    mask_max_span: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    One social training step's four loss components, averaged over pairs.

    *fwd_module* is the module to call for the encoder forward (the wrapper, so
    DataParallel still shards it); *core* is the unwrapped model the pairwise
    heads and scalar attributes are read from.  In the eager and DataParallel
    paths these differ; inside SocialTrainStep both are the bare model.
    """
    device = keypoints.device
    B, N, T, K, _ = keypoints.shape

    outputs   = fwd_module(
        keypoints,
        mask_frac=mask_frac,
        mask_min_span=mask_min_span,
        mask_max_span=mask_max_span,
    )
    h         = outputs['social']    # (B, N, W, D_model)
    is_masked = outputs['is_masked'] # (B, N, W) bool
    W         = h.shape[2]

    # Social token t is centred on frame t (see _token_indices), so its
    # pairwise targets are read at frame t.
    token_centers, _ = _token_indices(W, T, core.window_size,
                                      core.window_stride, device)

    pairs = [(i, j) for i in range(N) for j in range(i + 1, N)]
    N_soc_feat = K * 3 + 8  # kp_dist(K) + vel_diff(K*2) + 8 relational scalars
    feat_hoa_masked_sum   = h.sum() * 0.0
    feat_hoa_unmasked_sum = h.sum() * 0.0
    dist_masked_sum       = h.sum() * 0.0
    dist_unmasked_sum     = h.sum() * 0.0
    num_pairs = len(pairs)

    for i, j in pairs:
        h_i = h[:, i]  # (B, W, D)
        h_j = h[:, j]  # (B, W, D)

        # Symmetric pairwise representation: order-independent (sum + Hadamard)
        shared_ij = core.pairwise_proj(
            torch.cat([h_i + h_j, h_i * h_j], dim=-1)
        )  # (B, W, D_model)

        feat_hoa_tgt, dist_target = _compute_pairwise_targets(
            keypoints[:, i], keypoints[:, j], token_centers,
            core.hoa_bins, device
        )  # (B, W, K*3+8, bins), (B, W, K+1)

        # A pairwise channel is live only where both animals track that body
        # part; the relational scalars are gated on the specific slots they
        # index. See _soc_channel_masks.
        feat_chan, dist_chan = _soc_channel_masks(
            _kp_live_mask(keypoints[:, i]), _kp_live_mask(keypoints[:, j]))

        feat_hoa_pred = core.feature_hoa_head(shared_ij).view(
            B, W, N_soc_feat, core.hoa_bins)
        feat_hoa_pred = F.softmax(feat_hoa_pred, dim=-1)

        dist_pred = core.kp_dist_head(shared_ij)  # (B, W, K+1)

        pair_masked   = is_masked[:, i] | is_masked[:, j]  # (B, W)
        pair_unmasked = ~pair_masked

        # EMD reduction is read from the model (set by train_mice); default "sum".
        _sred = getattr(core, "hoa_emd_reduction", "sum")
        feat_hoa_masked_sum   = feat_hoa_masked_sum   + _masked_hoa_loss(feat_hoa_pred, feat_hoa_tgt, pair_masked,   hoa_criterion, feat_chan, _sred)
        feat_hoa_unmasked_sum = feat_hoa_unmasked_sum + _masked_hoa_loss(feat_hoa_pred, feat_hoa_tgt, pair_unmasked, hoa_criterion, feat_chan, _sred)
        dist_masked_sum       = dist_masked_sum        + _masked_diff_loss(dist_pred, dist_target, pair_masked,   dist_chan)
        dist_unmasked_sum     = dist_unmasked_sum      + _masked_diff_loss(dist_pred, dist_target, pair_unmasked, dist_chan)

    if num_pairs > 0:
        feat_hoa_masked_sum   = feat_hoa_masked_sum   / num_pairs
        feat_hoa_unmasked_sum = feat_hoa_unmasked_sum / num_pairs
        dist_masked_sum       = dist_masked_sum        / num_pairs
        dist_unmasked_sum     = dist_unmasked_sum      / num_pairs

    return (feat_hoa_masked_sum, feat_hoa_unmasked_sum,
            dist_masked_sum, dist_unmasked_sum)


class SocialTrainStep(nn.Module):
    """
    forward() = encoder forward + full pairwise loss, for the DDP path.

    DDP all-reduces gradients only for parameters used in the wrapped module's
    forward(). The pairwise heads (pairwise_proj, feature_hoa_head,
    kp_dist_head) run outside the encoder forward, so this wrapper puts the
    encoder and the heads under one forward and DDP reduces every gradient.
    """

    def __init__(self, core: nn.Module, hoa_criterion: nn.Module):
        super().__init__()
        self.core = core
        self.hoa_criterion = hoa_criterion

    def forward(self, keypoints, mask_frac=0.25, mask_min_span=2, mask_max_span=6):
        comps = _social_batch_losses(
            self.core, self.core, keypoints, self.hoa_criterion,
            mask_frac, mask_min_span, mask_max_span,
        )
        # Return a stacked tensor so DDP sees one output to build the graph on.
        return torch.stack(comps)


def train_social_encoder_epoch(
    model: MultiAnimalFoundationModel,
    dataloader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epoch: int,
    mask_frac: float = 0.25,
    mask_min_span: int = 2,
    mask_max_span: int = 6,
    subsample: float = 1.0,
    partner_intervention: str = "none",
) -> Dict[str, float]:
    """
    Train social encoder for one epoch.

    Objectives (applied over all unordered animal pairs at each token):
      • Pairwise HoA   — local 7-frame histogram of the K*3+8 pairwise feature vector
      • Distance regression — per-body-part and centroid distances (K+1)
    Both are computed separately for masked vs. unmasked token positions.

    Masking is applied to individual embeddings in the W (token) dimension before
    the social encoder runs, forcing the model to infer interaction state from context.
    """
    model.train()
    hoa_criterion = HoALoss()
    accum: Dict[str, float] = defaultdict(float)
    _sacc = None       # device-side metric sums; read back once per epoch
    num_batches = 0

    _is_ddp_step = (
        isinstance(model, nn.parallel.DistributedDataParallel)
        and isinstance(model.module, SocialTrainStep)
    )
    # Reshuffle identically on every rank so the batch partition stays disjoint.
    _bs = getattr(dataloader, "batch_sampler", None)
    if _bs is not None and hasattr(_bs, "set_epoch"):
        _bs.set_epoch(epoch)

    total_batches = len(dataloader)
    n_batches = max(1, int(total_batches * subsample)) if subsample < 1.0 else total_batches
    pbar = tqdm(itertools.islice(dataloader, n_batches), total=n_batches,
                desc=f"[Social] Epoch {epoch}")
    for batch in pbar:
        keypoints = batch['keypoints'].to(device)  # (B, N, T, K, 2)
        # Optional partner intervention, applied before both the forward and
        # the pairwise target computation.
        keypoints = intervene_partners(keypoints, partner_intervention)
        B, N, T, K, C = keypoints.shape

        # Diagnostic: print keypoint range on first batch of first epoch
        if num_batches == 0 and epoch == 1:
            xy = torch.nan_to_num(keypoints[..., :2], nan=0.0)
            print(f"\n[DIAG][Social] Keypoint range — "
                  f"min={xy.min().item():.4f}  max={xy.max().item():.4f}  "
                  f"mean={xy.mean().item():.4f}  std={xy.std().item():.4f}")

        optimizer.zero_grad()

        # Forward + pairwise loss (shared by the eager and DDP paths; see
        # SocialTrainStep).
        if _is_ddp_step:
            # DDP: the loss lives inside the wrapped forward, so the
            # all-reduce covers the pairwise heads as well as the encoder.
            comps = model(keypoints, mask_frac, mask_min_span, mask_max_span)
            (feat_hoa_masked_sum, feat_hoa_unmasked_sum,
             dist_masked_sum, dist_unmasked_sum) = (
                comps[0], comps[1], comps[2], comps[3])
        else:
            (feat_hoa_masked_sum, feat_hoa_unmasked_sum,
             dist_masked_sum, dist_unmasked_sum) = _social_batch_losses(
                model, _unwrap(model), keypoints, hoa_criterion,
                mask_frac, mask_min_span, mask_max_span,
            )

        loss = feat_hoa_masked_sum + feat_hoa_unmasked_sum + dist_masked_sum + dist_unmasked_sum

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        # Accumulate metrics on the device; read back once per epoch.
        if _sacc is None:
            _sacc = torch.zeros(5, device=loss.device, dtype=torch.float32)
        _sacc[0] += loss.detach().float()
        _sacc[1] += feat_hoa_masked_sum.detach().float()
        _sacc[2] += feat_hoa_unmasked_sum.detach().float()
        _sacc[3] += dist_masked_sum.detach().float()
        _sacc[4] += dist_unmasked_sum.detach().float()
        num_batches += 1

        # The progress bar costs a sync too, so refresh it rarely.
        if num_batches % 50 == 0:
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 'N': N})

    n = max(num_batches, 1)
    if _sacc is not None:
        v = (_sacc / n).tolist()          # the ONE device->host sync per epoch
        for i, k in enumerate(('total_loss', 'feat_hoa_masked',
                               'feat_hoa_unmasked', 'dist_masked',
                               'dist_unmasked')):
            accum[k] = v[i]
    metrics = {k: v / n if _sacc is None else v for k, v in accum.items()}
    print(f"[Social] Epoch {epoch} — "
          f"loss={metrics['total_loss']:.4f}  "
          f"feat_hoa_masked={metrics['feat_hoa_masked']:.4f}  "
          f"feat_hoa_unmasked={metrics['feat_hoa_unmasked']:.4f}  "
          f"dist_masked={metrics['dist_masked']:.4f}  "
          f"dist_unmasked={metrics['dist_unmasked']:.4f}")
    return metrics


# =============================================================================
# Individual Encoder Training Helpers
# =============================================================================

def _span_mask(
    keypoints: torch.Tensor,
    mask_frac: float,
    min_span: int,
    max_span: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply random contiguous-span masking to a batch of keypoint sequences.
    Masked frames are zeroed out.  Using spans (not independent per-frame masking)
    prevents the model from solving the task via simple interpolation.

    Returns:
        masked_kp : same shape as keypoints, masked frames set to 0
        is_masked  : (B, T) bool tensor, True at masked frames
    """
    B, T, K, C = keypoints.shape
    dev = keypoints.device
    target_n = max(1, int(T * mask_frac))

    # Vectorised over the batch. Span lengths are uniform in [min_span,
    # max_span] and starts uniform in [0, T-span]; spans are applied until the
    # cumulative masked length reaches target_n, including the span that
    # crosses it. S is the maximum number of spans that rule can consume.
    S = max(1, -(-target_n // max(1, min_span)))
    spans = torch.randint(min_span, max_span + 1, (B, S), device=dev)
    high = (T - spans + 1).clamp_min(1)
    starts = (torch.rand(B, S, device=dev) * high).long().clamp_(0, T - 1)
    ends = torch.minimum(starts + spans, torch.full_like(starts, T))
    lens = ends - starts
    keep = (torch.cumsum(lens, dim=1) - lens) < target_n          # (B, S)

    pos = _cached_arange(T, dev).view(1, 1, T)
    inside = (pos >= starts.unsqueeze(-1)) & (pos < ends.unsqueeze(-1))
    is_masked = (inside & keep.unsqueeze(-1)).any(dim=1)          # (B, T)

    masked = keypoints * (~is_masked).view(B, T, 1, 1).to(keypoints.dtype)
    return masked, is_masked


# ---------------------------------------------------------------------------
# Body-part index constants (must match UNIVERSAL_KP_NAMES in
# dataset/multi_dataset_loader.py)
# ---------------------------------------------------------------------------
_KP_NOSE          = 0
_KP_EAR_LEFT      = 1
_KP_EAR_RIGHT     = 2
_KP_FOREPAW_LEFT  = 4
_KP_FOREPAW_RIGHT = 5
_KP_CENTER        = 6
_KP_TAIL_BASE     = 9
_KP_TAIL_TIP      = 11

# ---------------------------------------------------------------------------
# Per-feature normalization scale constants.
# All distances are expressed as multiples of mean body length (BL = nose→tail_base).
# Tune these via diagnose_hoa_features() on your dataset before training.
#
#   vel       : vel_xy  / (BL * VEL_BL)      — 1 BL/frame → ±1
#   shape     : (kp-ctr)/ (BL * SHAPE_SCALE[k]) — per-keypoint scale (nose/tail farther from ctr)
#   body_len  : (bl/mean_bl - 1) * BL_DEV       — 20% size change → ±1
#   paw_ear   : paw_ear/(BL * PAW_EAR_BL) - 1   — 0 (grooming) → -1, 30%BL → 0
#   tail_ext  : tail/(BL * TAIL_BL) - 1          — typical 1.0 BL extension → 0
# ---------------------------------------------------------------------------
# Per-keypoint velocity scales (body-lengths/frame).
# Proximal keypoints move slowly; distal tail moves fast (longer lever arm / noisy tracking).
# Order: nose earL earR neck fpawL fpawR ctr hpawL hpawR tb tm tt
_HOA_VEL_SCALES  = [0.15, 0.15, 0.15, 0.15, 0.15, 0.15,
                    0.15, 0.15, 0.15, 0.15, 0.35, 1.0]

# Per-keypoint shape (centroid-relative) scales (body-lengths).
# Nose and tail are anatomically farther from centroid than forelimbs/hindlimbs.
# Order: nose earL earR neck fpawL fpawR ctr hpawL hpawR tb tm tt
_HOA_SHAPE_SCALES = [0.65, 0.5, 0.5, 0.5, 0.5, 0.5,
                     0.5,  0.5, 0.5, 0.5, 0.85, 1.3]

_HOA_BL_DEV_GAIN = 5.0   # amplify body-length deviation so ±20% → ±1
_HOA_PAW_EAR_BL  = 0.3   # paw-ear distance at "arms extended" pose in BL units
_HOA_TAIL_BL     = 1.0   # typical tail length ≈ 1 BL
_HOA_TURN_MAX    = 0.75  # radians: typical 5th–95th pct of per-frame heading change


# =============================================================================
# Constant-tensor caches
#
# Each entry is a pure function of (shape, device, dtype); built once and
# cached to avoid per-batch host allocations and host-to-device copies.
# =============================================================================
_SCALE_CACHE: Dict[Any, Tuple[torch.Tensor, torch.Tensor]] = {}
_EDGES_CACHE: Dict[Any, torch.Tensor] = {}
_WLOCAL_CACHE: Dict[Any, torch.Tensor] = {}
_TOKIDX_CACHE: Dict[Any, Tuple[torch.Tensor, torch.Tensor]] = {}
_ARANGE_CACHE: Dict[Any, torch.Tensor] = {}


def _hoa_scales(K: int, device, dtype) -> Tuple[torch.Tensor, torch.Tensor]:
    """(vel_scales, shp_scales) as (1,1,K,1), cached per (K, device, dtype)."""
    key = (K, device, dtype)
    hit = _SCALE_CACHE.get(key)
    if hit is None:
        vl = (_HOA_VEL_SCALES + [_HOA_VEL_SCALES[-1]] * max(0, K - len(_HOA_VEL_SCALES)))[:K]
        sl = (_HOA_SHAPE_SCALES + [_HOA_SHAPE_SCALES[-1]] * max(0, K - len(_HOA_SHAPE_SCALES)))[:K]
        hit = (torch.tensor(vl, device=device, dtype=dtype).view(1, 1, K, 1),
               torch.tensor(sl, device=device, dtype=dtype).view(1, 1, K, 1))
        _SCALE_CACHE[key] = hit
    return hit


def _hoa_edges(bins: int, device, dtype=None) -> torch.Tensor:
    key = (bins, device, dtype)
    hit = _EDGES_CACHE.get(key)
    if hit is None:
        hit = torch.linspace(-1.0, 1.0, steps=bins + 1, device=device,
                             **({} if dtype is None else {"dtype": dtype}))
        _EDGES_CACHE[key] = hit
    return hit


def _hoa_wlocal(channels: int, device, dtype, window: int = 7) -> torch.Tensor:
    """Box kernel for the local HoA pool. `window` MUST be odd so the pool is
    centred on the token's own frame. Set by `--hoa-window` (independent of
    `--local-window`, which controls the attention schedule).
    """
    if window % 2 == 0:
        raise ValueError(f"hoa_window must be odd (centred pool), got {window}")
    key = (channels, device, dtype, window)
    hit = _WLOCAL_CACHE.get(key)
    if hit is None:
        hit = torch.ones(channels, 1, window, device=device, dtype=dtype)
        _WLOCAL_CACHE[key] = hit
    return hit


def _token_indices(W: int, T: int, window_size: int, window_stride: int, device):
    """(token_centers (W,), win_idx (W, window_size)) -- both constant per shape.

    `utils.transform_to_windows` replicate-pads the time axis and centres one
    window on every frame, so token t encodes frames
    [t - pad_left, ..., t - pad_left + window_size - 1] clamped to [0, T-1],
    with pad_left = (window_size - 1) // 2. Token t therefore corresponds to
    frame t, and its supervision is taken from frame t.
    """
    key = (W, T, window_size, window_stride, device)
    hit = _TOKIDX_CACHE.get(key)
    if hit is None:
        pad_left = (window_size - 1) // 2
        centers = (torch.arange(W, device=device) * window_stride).clamp(0, T - 1)
        offs = torch.arange(-pad_left, window_size - pad_left, device=device)
        win_idx = (centers.unsqueeze(1) + offs.unsqueeze(0)).clamp(0, T - 1)
        hit = (centers, win_idx)
        _TOKIDX_CACHE[key] = hit
    return hit


def _cached_arange(n: int, device) -> torch.Tensor:
    key = (n, device)
    hit = _ARANGE_CACHE.get(key)
    if hit is None:
        hit = torch.arange(n, device=device)
        _ARANGE_CACHE[key] = hit
    return hit


def _hoa_feature_names(K: int) -> List[str]:
    """Return human-readable names for the HoA feature vector (K*4 or K*4+7)."""
    _SHORT = ['nose', 'earL', 'earR', 'neck', 'fpawL', 'fpawR',
              'ctr',  'hpawL', 'hpawR', 'tb',  'tm',   'tt']
    names: List[str] = []
    for ki in range(K):
        n = _SHORT[ki] if ki < len(_SHORT) else f'kp{ki}'
        names += [f'vel_x[{n}]', f'vel_y[{n}]']
    for ki in range(K):
        n = _SHORT[ki] if ki < len(_SHORT) else f'kp{ki}'
        names += [f'shp_x[{n}]', f'shp_y[{n}]']
    if K >= 12:
        names += ['body_len', 'paw_ear', 'head_cos', 'head_sin', 'turn_cos', 'turn_sin', 'tail_ext']
    return names


def _compute_mouse_features_torch(
    keypoints: torch.Tensor,  # (B, T, K, 2)
) -> torch.Tensor:
    """
    Compute per-frame individual mouse feature vector, normalized to roughly [-1, 1].

    All distance/velocity features are expressed relative to the per-sequence mean
    body length (BL = ||nose − tail_base||) so the normalization is scale-invariant
    regardless of whether keypoints are in pixel space or [0, 1].

    Features (K*4+7 dims, = 55 for K=12):
        velocity_xy          : K*2 — vel / (BL * _HOA_VEL_SCALES[k])     per-keypoint scale
        centroid_relative_xy : K*2 — (kp − centroid) / (BL * _HOA_SHAPE_SCALES[k])  per-keypoint scale
        body_length          : 1   — (bl / mean_bl − 1) * _HOA_BL_DEV_GAIN
        paw_ear_dist         : 1   — paw_ear / (BL * _HOA_PAW_EAR_BL) − 1
        heading_cos_sin      : 2   — cos/sin  ∈ [−1, 1]
        dir_change           : 2   — [angle_diff / _HOA_TURN_MAX, sin(angle_diff)]
        tail_extension       : 1   — tail / (BL * _HOA_TAIL_BL) − 1

    Run diagnose_hoa_features() on a representative batch to verify that the
    default scale constants keep each feature within [-1, 1].

    Returns:
        (B, T, K*4+7)
    """
    B, T, K, _ = keypoints.shape
    kp = torch.nan_to_num(keypoints, nan=0.0)

    # Per-sequence mean body length (B, 1) — nose to tail base (or last kp for small K)
    tail_base_idx = _KP_TAIL_BASE if K >= 12 else K - 1
    bl_seq  = torch.norm(kp[:, :, 0] - kp[:, :, tail_base_idx], dim=-1)  # (B, T)
    mean_bl = bl_seq.mean(dim=1, keepdim=True).clamp_min(1e-6)                   # (B, 1)
    # Broadcast shapes for (B, T, K, 2) operations
    bl4d = mean_bl[:, :, None, None]   # (B, 1, 1, 1)
    bl2d = mean_bl                     # (B, 1) — for scalar/per-frame ops

    # Detect zero-padded keypoints (datasets that don't have a given keypoint pad with 0).
    # A keypoint is considered valid if it is non-zero on at least one coordinate.
    kp_valid = (kp.abs().sum(dim=-1) > 1e-8)  # (B, T, K)  bool
    kp_valid_f = kp_valid.float()              # (B, T, K)  float for masking

    # velocity (K*2): per-keypoint scale (proximal body slow, distal tail fast)
    vel_scales, _shp_cached = _hoa_scales(K, kp.device, kp.dtype)
    velocity   = F.pad(kp[:, 1:] - kp[:, :-1], (0, 0, 0, 0, 0, 1), mode='replicate')
    vel_raw    = (velocity / (vel_scales * bl4d))                       # (B, T, K, 2)
    vel_raw    = vel_raw * kp_valid_f.unsqueeze(-1)                     # zero out invalid kps
    vel_flat   = vel_raw.reshape(B, T, K * 2)

    # centroid-relative shape (K*2): per-keypoint scale (nose/tail farther from centroid)
    # Compute centroid only over valid keypoints to avoid bias from zero-padded slots.
    shp_scales = _shp_cached
    n_valid    = kp_valid_f.sum(dim=2, keepdim=True).unsqueeze(-1).clamp_min(1.0)  # (B, T, 1, 1)
    centroid   = (kp * kp_valid_f.unsqueeze(-1)).sum(dim=2, keepdim=True) / n_valid  # (B, T, 1, 2)
    shp_raw    = (kp - centroid) * kp_valid_f.unsqueeze(-1)            # zero out invalid kps
    shape_flat = (shp_raw / (shp_scales * bl4d)).reshape(B, T, K * 2)

    if K != 12:
        # The 7 scalar features are defined only for the 12-keypoint skeleton
        return torch.cat([vel_flat, shape_flat], dim=-1)

    # body length deviation (1): how much the current body length deviates from its own sequence mean
    body_len = ((bl_seq / bl2d - 1.0) * _HOA_BL_DEV_GAIN).unsqueeze(-1)  # (B, T, 1)

    # paw–ear distance (1): zero out when forepaw keypoints are not present in this dataset
    fpaw_valid = kp_valid[:, :, _KP_FOREPAW_LEFT] & kp_valid[:, :, _KP_FOREPAW_RIGHT]  # (B, T)
    d_left  = torch.norm(kp[:, :, _KP_FOREPAW_LEFT]  - kp[:, :, _KP_EAR_LEFT],  dim=-1)
    d_right = torch.norm(kp[:, :, _KP_FOREPAW_RIGHT] - kp[:, :, _KP_EAR_RIGHT], dim=-1)
    paw_ear = ((d_left + d_right) * 0.5 / (_HOA_PAW_EAR_BL * bl2d) - 1.0) * fpaw_valid.float()
    paw_ear = paw_ear.unsqueeze(-1)

    # heading direction (2): use nose→center; zero out (→ [1,0]) when center is not present
    ctr_valid  = kp_valid[:, :, _KP_CENTER]                            # (B, T)
    diff       = kp[:, :, _KP_NOSE] - kp[:, :, _KP_CENTER]
    diff       = diff * ctr_valid.float().unsqueeze(-1)                # zero diff when ctr invalid
    angle      = torch.atan2(diff[..., 0], diff[..., 1])
    heading_cs = torch.stack([torch.cos(angle), torch.sin(angle)], dim=-1)

    # direction change (2): turn magnitude (clipped) + turn direction (sin)
    # Uses the normalised angle rather than cos(angle_diff), which concentrates near 1.
    angle_diff_raw = F.pad(angle[:, 1:] - angle[:, :-1], (0, 1), mode='replicate')
    angle_diff     = torch.atan2(torch.sin(angle_diff_raw), torch.cos(angle_diff_raw))  # wrap to [-π,π]
    turn_norm      = (angle_diff / _HOA_TURN_MAX).clamp(-1.0, 1.0)
    dir_cs         = torch.stack([turn_norm, torch.sin(angle_diff)], dim=-1)

    # tail extension (1): zero out when tail_tip is not present
    ttip_valid = kp_valid[:, :, _KP_TAIL_TIP]                         # (B, T)
    tail_raw   = torch.norm(kp[:, :, _KP_TAIL_TIP] - kp[:, :, _KP_TAIL_BASE], dim=-1)
    tail_ext   = ((tail_raw / (_HOA_TAIL_BL * bl2d) - 1.0) * ttip_valid.float()).unsqueeze(-1)

    # K*2 + K*2 + 1 + 1 + 2 + 2 + 1 = K*4 + 7
    return torch.cat([vel_flat, shape_flat, body_len, paw_ear, heading_cs, dir_cs, tail_ext], dim=-1)


def diagnose_hoa_features(
    keypoints: torch.Tensor,
    bins: int = 32,
    n_samples: Optional[int] = 500_000,
) -> Dict[str, Any]:
    """
    Two-pass diagnostic that verifies HoA bin adequacy for every feature.

    Pass 1 — RANGE check  (scale/bias constants):
      Ensures features are spread across [-1, 1] so all bins get used.
      • NARROW   (eff_rng < bins/4) : P5–P95 span covers < 25% of the range
                                       → increase the corresponding _HOA_*_BL constant
      • CLAMP_HI (clamped > 20%)    : too many values outside [-1, 1]
                                       → decrease the corresponding _HOA_*_BL constant
      • BIASED   (|P50| > 0.4)      : distribution not centred at 0
                                       → adjust the corresponding centering offset

    Pass 2 — BINS check  (--hoa-bins):
      Uses Shannon entropy of the actual histogram to measure how many bins are
      meaningfully occupied.  A feature that clusters in 4 bins out of 32 cannot
      distinguish scenarios at that resolution regardless of range coverage.
      • LOW_ENT  (eff_dst < bins/4) : distribution too concentrated; either the
                                       feature genuinely has few distinct states
                                       (consider merging with another feature) or
                                       the bin count is too high for this feature
      Prints a recommended --hoa-bins for the dataset based on the median
      effective distinct bins across all features.

    Args:
        keypoints : (B, T, K, 2) or (B, T, K*2) — raw keypoints, any coordinate scale.
                    Can also be a numpy array — will be converted automatically.
        bins      : number of HoA bins (must match --hoa-bins in training config)
        n_samples : max number of individual frames to use (subsampled for speed).
                    None = use all frames.

    Returns:
        stats : dict  feature_name → {
                    'p5', 'p50', 'p95',
                    'clamped_pct',          # % outside [-1, 1]
                    'eff_rng',              # bins covered by P5–P95 spread
                    'entropy_bits',         # Shannon entropy of the histogram
                    'eff_dst',              # 2^H — effective distinct bins
                    'status',               # 'ok' | set of issue flags
                }
        Also prints 'recommended_bins' — a suggested --hoa-bins value.
    """
    import numpy as np  # diagnostic-only import

    # ── Accept numpy or torch input ────────────────────────────────────────────
    if isinstance(keypoints, np.ndarray):
        keypoints = torch.from_numpy(keypoints.astype(np.float32))
    if keypoints.ndim == 3:
        B, T, KD = keypoints.shape
        keypoints = keypoints.view(B, T, KD // 2, 2)
    B, T, K, _ = keypoints.shape

    with torch.no_grad():
        feat = _compute_mouse_features_torch(keypoints.float())  # (B, T, N_feat)
    N_feat = feat.shape[-1]

    feat_np = feat.reshape(-1, N_feat).cpu().numpy()
    if n_samples is not None and n_samples < feat_np.shape[0]:
        rng = np.random.default_rng(0)
        idx = rng.choice(feat_np.shape[0], n_samples, replace=False)
        feat_np = feat_np[idx]

    names = _hoa_feature_names(K)
    bin_w = 2.0 / bins   # width of one bin in [-1, 1]
    max_H = np.log2(bins) # entropy if perfectly uniform

    stats: Dict[str, Any] = {}
    issues: List[tuple]   = []
    all_eff_dst: List[float] = []

    W = 92
    print(f"\n{'='*W}")
    print(f"  HoA Feature Diagnostics  |  K={K}  N_feat={N_feat}  bins={bins}  frames={feat_np.shape[0]:,}")
    print(f"  RANGE check — are features well spread in [-1,1]?   (fix: _HOA_* scale constants)")
    print(f"  BINS  check — does each feature occupy enough bins?  (fix: --hoa-bins arg)")
    print(f"{'='*W}")
    print(f"  {'Feature':<24} {'P5':>6} {'P50':>6} {'P95':>6} {'clmp%':>6} {'eff_rng':>8} {'H(bits)':>8} {'eff_dst':>8}  status")
    print(f"  {'-'*24} {'-'*6} {'-'*6} {'-'*6} {'-'*6} {'-'*8} {'-'*8} {'-'*8}  ------")

    for i in range(N_feat):
        col = feat_np[:, i]
        p5  = float(np.percentile(col, 5))
        p50 = float(np.percentile(col, 50))
        p95 = float(np.percentile(col, 95))

        clamped  = float(np.mean((col < -1.0) | (col > 1.0)) * 100)
        spread   = max(p95 - p5, 1e-8)
        eff_rng  = min(bins, max(1, int(spread / bin_w)))

        # Histogram entropy within [-1, 1]
        hist, _ = np.histogram(col.clip(-1.0, 1.0), bins=bins, range=(-1.0, 1.0))
        prob     = hist / max(hist.sum(), 1)
        entropy  = float(-np.sum(prob[prob > 0] * np.log2(prob[prob > 0])))
        eff_dst  = float(2 ** entropy)   # effective distinct bins
        all_eff_dst.append(eff_dst)

        name = names[i] if i < len(names) else f'feat[{i}]'

        # Determine issue flags (can have multiple)
        flags: List[str] = []
        if clamped > 20:
            flags.append('CLAMP_HI')
        if eff_rng < bins // 4:
            flags.append('NARROW')
        if abs(p50) > 0.4:
            flags.append('BIASED')
        if eff_dst < bins / 4:
            flags.append('LOW_ENT')

        status = '+'.join(flags) if flags else 'ok'
        if flags:
            issues.append((i, name, flags, p5, p50, p95, clamped, eff_rng, entropy, eff_dst))

        stats[name] = {
            'p5': p5, 'p50': p50, 'p95': p95,
            'clamped_pct': clamped,
            'eff_rng':    eff_rng,
            'entropy_bits': entropy,
            'eff_dst':    eff_dst,
            'status':     status,
        }

        flag_str = '  <--' if flags else ''
        print(
            f"  {name:<24} {p5:6.3f} {p50:6.3f} {p95:6.3f} {clamped:5.1f}%"
            f" {eff_rng:8d} {entropy:8.2f} {eff_dst:8.1f}  {status}{flag_str}"
        )

    # ── Fix hints ─────────────────────────────────────────────────────────────
    if issues:
        print(f"\n  {'─'*W}")
        print(f"  {len(issues)} feature(s) need attention:")
        for i, name, flags, p5, p50, p95, clamped, eff_rng, entropy, eff_dst in issues:
            spread = p95 - p5
            hints: List[str] = []
            if 'CLAMP_HI' in flags:
                hints.append(f"reduce its _HOA_*_BL by ~{spread/2:.2f}×")
            if 'NARROW' in flags:
                factor = max(1.1, 2.0 / spread) if spread > 0 else 10.0
                hints.append(f"increase its _HOA_*_BL/GAIN by ~{factor:.1f}×")
            if 'BIASED' in flags:
                hints.append(f"shift centering offset by {-p50:+.3f}")
            if 'LOW_ENT' in flags:
                hints.append(
                    f"only {eff_dst:.1f} distinct bins used — "
                    f"{'too few distinct behavioral states, or --hoa-bins too high' if eff_rng >= bins // 4 else 'fix NARROW first'}"
                )
            print(f"  [{i:2d}] {name:<24} {' | '.join(hints)}")

    # ── Bins recommendation ────────────────────────────────────────────────────
    median_eff_dst  = float(np.median(all_eff_dst))
    max_eff_dst     = float(np.max(all_eff_dst))
    # Conservative recommendation: support the most informative feature,
    # but don't over-parameterise — use 2× median (floor at 8, round to nearest power of 2)
    import math
    rec_raw  = max(8, int(2 * median_eff_dst))
    rec_bins = 2 ** math.ceil(math.log2(rec_raw))  # round up to power of 2

    print(f"\n  {'─'*W}")
    print(f"  Bin-count summary:")
    print(f"    median eff_dst = {median_eff_dst:.1f}  |  max eff_dst = {max_eff_dst:.1f}  |  current bins = {bins}")
    if rec_bins < bins // 2:
        print(f"    *** BINS_HIGH: most features only use ~{median_eff_dst:.0f} distinct bins.")
        print(f"        Suggest:  --hoa-bins {rec_bins}  (reduces head params, may improve training)")
    elif rec_bins > bins * 2:
        print(f"    *** BINS_LOW: most informative feature needs ~{max_eff_dst:.0f} distinct bins.")
        print(f"        Suggest:  --hoa-bins {rec_bins}  (finer resolution for discriminative features)")
    else:
        print(f"    Bin count looks reasonable.  (Suggested: {rec_bins}, current: {bins})")

    print(f"{'='*W}\n")

    stats['_summary'] = {
        'median_eff_dst':   median_eff_dst,
        'max_eff_dst':      max_eff_dst,
        'recommended_bins': rec_bins,
        'n_issues':         len(issues),
    }
    return stats


@torch.no_grad()
def _frame_valid_mask(kp: torch.Tensor, thresh: float = 1e-8) -> torch.Tensor:
    """(B, T, K, 2) -> (B, T) bool: frames whose velocity is real motion.

    Handles per-frame tracking dropout of a slot that is otherwise tracked
    (slots that are never tracked are handled by _kp_live_mask). A keypoint at
    (0, 0) on frame t and present on t+1 yields a spurious large displacement.

    A frame is valid only if every slot this sample tracks is present on BOTH
    t and t+1, because the velocity feature at t is a forward difference. The
    last frame reuses its own validity (there is no t+1 to check).
    """
    live    = (kp.abs().sum(dim=-1) > thresh).any(dim=1)          # (B, K)
    present = kp.abs().sum(dim=-1) > thresh                        # (B, T, K)
    ok      = (present | ~live.unsqueeze(1)).all(dim=-1)           # (B, T)
    return ok & torch.cat([ok[:, 1:], ok[:, -1:]], dim=1)


def _channel_frame_valid(kp: torch.Tensor, n_feat: int,
                         thresh: float = 1e-8) -> torch.Tensor:
    """(B, T, K, 2) -> (B, T, n_feat) bool: is THIS channel real at THIS frame?

    Unlike _frame_valid_mask, a missing keypoint invalidates only its own
    channels rather than the whole frame. A keypoint absent at t would
    otherwise contribute 0.0 (the centre bin) to its velocity and shape
    channels; one present at t but absent at t+1 gives velocity -kp[t].

    Channel layout (see _compute_mouse_features_torch):
        velocity  [0,    K*2)  kp-major: kp k -> 2k, 2k+1
        shape     [K*2,  K*4)  kp-major: kp k -> K*2+2k, K*2+2k+1
        7 scalars [K*4, K*4+7) only when K==12 (not supervised with
                               --dataset multi, where hoa_n_features is K*4)

    A velocity channel needs its keypoint at t AND t+1; a shape channel needs it
    at t only. The trailing scalars mix several keypoints, so they are gated
    conservatively on every tracked slot being present at t and t+1.
    """
    B, T, K, _ = kp.shape
    present = kp.abs().sum(dim=-1) > thresh                    # (B, T, K)
    nxt     = torch.cat([present[:, 1:], present[:, -1:]], dim=1)
    vel_ok  = present & nxt                                     # (B, T, K)

    out = torch.ones(B, T, n_feat, dtype=torch.bool, device=kp.device)
    # Interleave each keypoint's gate across its x,y pair without a Python loop.
    vel_pair = vel_ok.unsqueeze(-1).expand(B, T, K, 2).reshape(B, T, K * 2)
    shp_pair = present.unsqueeze(-1).expand(B, T, K, 2).reshape(B, T, K * 2)
    n_v = min(K * 2, n_feat)
    out[:, :, :n_v] = vel_pair[:, :, :n_v]
    if n_feat > K * 2:
        n_s = min(K * 2, n_feat - K * 2)
        out[:, :, K * 2:K * 2 + n_s] = shp_pair[:, :, :n_s]
    if n_feat > K * 4:
        live = present.any(dim=1)                               # (B, K) tracked slots
        allp = (present | ~live.unsqueeze(1)).all(dim=-1)        # (B, T)
        allp = allp & torch.cat([allp[:, 1:], allp[:, -1:]], dim=1)
        out[:, :, K * 4:] = allp.unsqueeze(-1)
    return out


def _local_chan_token_valid(chan_frame_valid: torch.Tensor,
                            hoa_window: int) -> torch.Tensor:
    """(B, T, n_feat) -> (B, T, n_feat) bool: does this channel's centred window
    hold at least one real frame? A channel-window with none has an all-zero
    histogram, which is not a distribution, so it must leave the loss rather
    than be fitted."""
    B, T, N = chan_frame_valid.shape
    x = chan_frame_valid.to(torch.float32).permute(0, 2, 1)      # (B, N, T)
    w = torch.ones(N, 1, hoa_window, device=x.device, dtype=x.dtype)
    cnt = F.conv1d(x, w, padding=(hoa_window - 1) // 2, groups=N)
    return (cnt > 0.5).permute(0, 2, 1)                          # (B, T, N)


def _local_token_valid(frame_valid: torch.Tensor, hoa_window: int) -> torch.Tensor:
    """(B, T) frame validity -> (B, T) bool: does frame t's centred window hold
    at least one valid frame? A window with none has an all-zero histogram
    (the normaliser's clamp_min leaves zeros, not a distribution), so its token
    must be dropped from the loss rather than fitted."""
    _pad = (hoa_window - 1) // 2
    cnt = F.conv1d(
        frame_valid.to(torch.float32).unsqueeze(1),
        torch.ones(1, 1, hoa_window, device=frame_valid.device),
        padding=_pad,
    ).squeeze(1)
    return cnt > 0.5


def compute_hoa_channel_scales(
    sample_kp: torch.Tensor,     # (S, T, K, 2) sample of the TRAINING pool
    n_feat: int,
    lo_pct: float = 0.5,
    hi_pct: float = 99.5,
    zero_thresh: float = 0.1,
    implausible: float = 10.0,
    drop_invalid_frames: bool = False,
) -> torch.Tensor:
    """Per-channel HoA scale, computed once over a sample of the training pool.

    Follows the per-feature normalisation of BAMS (Azabou et al., 2023): drop
    near-stationary values (|v| <= zero_thresh), take the [lo_pct, hi_pct]
    percentiles, and use max(|low|, |high|) as the scale. Dividing by this scale
    and binning on linspace(-1, 1) is equivalent to per-feature adaptive bin
    edges.

    Returns (n_feat,) float. Dead channels (all-zero, e.g. an untracked
    universal slot) get scale 1.0; they are masked out of the loss.
    """
    feats = _compute_mouse_features_torch(sample_kp)[:, :, :n_feat]   # (S,T,n_feat)
    if drop_invalid_frames:
        # Exclude frames adjacent to tracking dropout, whose spurious
        # displacements would otherwise set the upper percentile.
        flat = feats[_frame_valid_mask(sample_kp)]                   # (M, n_feat)
    else:
        flat = feats.reshape(-1, n_feat)
    scales = torch.ones(n_feat, device=flat.device, dtype=flat.dtype)
    for c in range(n_feat):
        v = flat[:, c]
        v = v[torch.isfinite(v)]
        v = v[v.abs() > zero_thresh]
        # Reject implausible values (|v| >= `implausible`, i.e. tracking
        # failures) before taking the percentile, if enough values remain.
        v_band = v[v.abs() < implausible]
        if v_band.numel() >= 100:
            v = v_band
        if v.numel() < 100:                 # dead or near-constant channel
            continue
        lo = torch.quantile(v, lo_pct / 100.0)
        hi = torch.quantile(v, hi_pct / 100.0)
        m = torch.maximum(lo.abs(), hi.abs())
        if torch.isfinite(m) and m > 1e-6:
            scales[c] = m
    return scales


def _compute_hoa_targets(
    keypoints: torch.Tensor,   # (B, T, K, 2) — original, unmasked
    bins: int,
    device: torch.device,
    hoa_window: int = 7,
    chan_scale: Optional[torch.Tensor] = None,   # (N_feat,) or (B, N_feat) BAMS-style scale
    frame_valid: Optional[torch.Tensor] = None,  # (B, T) bool — exclude dropout frames
    chan_frame_valid: Optional[torch.Tensor] = None,  # (B, T, N_feat) bool — per-channel
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute two HoA targets from the original (unmasked) keypoints.

    Feature vector = _compute_mouse_features_torch output
      (K*4+7 dims per frame: velocity_xy | centroid_relative_xy | body_length |
       paw_ear_dist | heading_cs | dir_change_cs | tail_extension)

    Returns:
        local_hoa  — `hoa_window`-frame centred window, shape (B, T, K*4+7, bins)
        global_hoa — whole-sequence histogram,  shape (B, K*4+7, bins)
    """
    actions = _compute_mouse_features_torch(keypoints)  # (B, T, N_feat)
    B, T, N_feat = actions.shape

    # Optional adaptive binning: divide each channel by a fixed scale (see
    # compute_hoa_channel_scales) before binning on linspace(-1, 1).
    if chan_scale is not None:
        # chan_scale is (N_feat,) for one global scale, or (B, N_feat) for
        # per-corpus scales indexed per sample. It may be narrower than
        # `actions` (K*4 vs K*4+7); trailing channels are left unscaled.
        cs = chan_scale.to(actions.dtype)
        if cs.dim() == 1:
            cs = cs.view(1, -1).expand(actions.shape[0], -1)
        _n = min(cs.shape[-1], actions.shape[-1])
        _full = torch.ones(actions.shape[0], actions.shape[-1],
                           device=actions.device, dtype=actions.dtype)
        _full[:, :_n] = cs[:, :_n].clamp_min(1e-6)
        actions = actions / _full.unsqueeze(1)          # (B,1,N_feat) broadcast over T

    edges   = _hoa_edges(bins, device)
    binned  = torch.bucketize(actions.clamp(-1.0, 1.0), edges).sub_(1).clamp_(0, bins - 1)
    one_hot = F.one_hot(binned.long(), num_classes=bins).float()  # (B, T, N_feat, bins)

    if frame_valid is not None:
        # Zero out dropout frames before pooling; histograms are renormalised
        # below, so excluded frames do not contribute. Windows with no valid
        # frame come out all-zero and are masked from the loss (_local_token_valid).
        one_hot = one_hot * frame_valid.to(one_hot.dtype)[:, :, None, None]
    if chan_frame_valid is not None:
        # Same, per (frame, channel). Width is clamped because chan_frame_valid
        # is built for n_feat while `actions` is K*4+7 wide.
        _cv = chan_frame_valid.to(one_hot.dtype)
        _n = min(_cv.shape[-1], one_hot.shape[2])
        one_hot[:, :, :_n] = one_hot[:, :, :_n] * _cv[:, :, :_n].unsqueeze(-1)

    # (B, N_feat*bins, T) — format required by F.conv1d
    x = one_hot.permute(0, 2, 3, 1).reshape(B, N_feat * bins, T)

    # Local: centred window of `hoa_window` frames. Zero padding contributes
    # all-zero one-hot vectors, so edge frames pool FEWER real frames but still
    # get a valid normalised histogram -- no frame loses supervision.
    _pad       = (hoa_window - 1) // 2
    w_local    = _hoa_wlocal(N_feat * bins, device, x.dtype, hoa_window)
    local_conv = F.conv1d(x, w_local, padding=_pad, groups=N_feat * bins)  # (B, N_feat*bins, T)
    local_hoa  = local_conv.reshape(B, N_feat, bins, T).permute(0, 3, 1, 2)  # (B, T, N_feat, bins)
    local_hoa  = local_hoa / local_hoa.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    # Global: sum all T frames → single histogram per sequence
    global_hoa = one_hot.sum(dim=1)  # (B, N_feat, bins)
    global_hoa = global_hoa / global_hoa.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    return local_hoa, global_hoa


# =============================================================================
# Keypoint-validity masks for the SSL losses
#
# Derived per sample from the keypoints themselves: a universal slot that is
# zero on every frame (untracked body part or absent animal) is excluded from
# the reconstruction and HoA losses.
# =============================================================================

def _kp_live_mask(kp: torch.Tensor) -> torch.Tensor:
    """(B, T, K, 2) keypoints -> (B, K) bool: slots this sample actually tracks.

    A universal slot that is zero on EVERY frame of the window is either a body
    part the source corpus does not provide or an animal absent for the whole
    window. Such slots are excluded from the loss averages.
    """
    return (kp.abs().sum(dim=-1) > 1e-8).any(dim=1)


def _ind_hoa_channel_mask(kp_live: torch.Tensor, n_feat: int) -> torch.Tensor:
    """(B, K) keypoint validity -> (B, n_feat) individual-encoder channel mask.

    Individual feature layout is velocity_xy (K*2, keypoint-major) followed by
    centroid_relative_xy (K*2, keypoint-major). Any trailing scalar channels are
    left live; on --dataset multi, hoa_n_features = K*4 so there are none.
    """
    B, K = kp_live.shape
    per_kp = kp_live.repeat_interleave(2, dim=1)              # (B, 2K)
    chan   = torch.cat([per_kp, per_kp], dim=1)               # (B, 4K)
    if n_feat <= 4 * K:
        return chan[:, :n_feat]
    return torch.cat([chan, chan.new_ones((B, n_feat - 4 * K))], dim=1)


def _soc_channel_masks(
    kp_live_i: torch.Tensor,  # (B, K) bool
    kp_live_j: torch.Tensor,  # (B, K) bool
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pairwise channel validity -> (feat_mask (B, K*3+8), dist_mask (B, K+1)).

    A pairwise channel is live only where the body part is tracked in BOTH
    animals, since every pairwise feature is a difference or a distance between
    them. Feature layout is kp_dist (K), vel_diff (K*2, keypoint-major), then 8
    relational scalars in the order ctr, heading_cos, heading_sin, face_to_face,
    size_diff, paw_ear_diff, tail_ext_diff, turn_diff.

    Five of the scalars depend on specific universal slots and are gated on
    them: heading_cos/sin, face_to_face and turn_diff need nose and centre;
    paw_ear_diff needs both forepaws and both ears; tail_ext_diff needs tail
    base and tail tip.
    """
    both = kp_live_i & kp_live_j                              # (B, K)
    B, K = both.shape
    vel  = both.repeat_interleave(2, dim=1)                   # (B, 2K)
    scal = both.new_ones((B, 8))
    if K > max(_KP_TAIL_TIP, _KP_CENTER, _KP_FOREPAW_RIGHT):
        head = both[:, _KP_NOSE] & both[:, _KP_CENTER]
        paw  = (both[:, _KP_FOREPAW_LEFT] & both[:, _KP_FOREPAW_RIGHT]
                & both[:, _KP_EAR_LEFT] & both[:, _KP_EAR_RIGHT])
        tail = both[:, _KP_TAIL_TIP] & both[:, _KP_TAIL_BASE]
        scal = torch.stack([
            both.new_ones(B),   # 0 centroid distance (validity-weighted centroid)
            head,               # 1 heading_cos_diff
            head,               # 2 heading_sin_diff
            head,               # 3 face_to_face
            both.new_ones(B),   # 4 body_size_diff
            paw,                # 5 paw_ear_diff
            tail,               # 6 tail_ext_diff
            head,               # 7 turn_rate_diff
        ], dim=1)
    feat_mask = torch.cat([both, vel, scal], dim=1)           # (B, K*3+8)
    dist_mask = torch.cat([both, both.new_ones((B, 1))], dim=1)  # (B, K+1)
    return feat_mask, dist_mask


def _masked_hoa_loss(
    pred: torch.Tensor,    # (B, W, N_feat, bins)
    target: torch.Tensor,  # (B, W, N_feat, bins)
    mask: torch.Tensor,    # (B, W) bool
    hoa_criterion: nn.Module,
    chan_mask: Optional[torch.Tensor] = None,  # (B, N_feat) — live channels
    reduction: str = "sum",                    # "sum" | "mean" over bins
) -> torch.Tensor:
    """EMD² HoA loss restricted to positions where mask is True.

    chan_mask additionally restricts the average to channels that carry signal
    for this sample (untracked slots / absent animals are excluded). It may be
    (B, N) per sample or (B, W, N) per token. The denominator counts only
    (token, live channel) terms.

    Uses mask weights rather than a boolean gather (no device->host sync); the
    result equals the mean of emd2 = ((cumsum(p)-cumsum(t))**2).sum(-1) over
    the selected entries. An empty mask yields 0.
    """
    # reduction="sum" sums the squared CDF difference over bins; "mean" averages
    # it over bins (the BAMS convention).
    d = torch.cumsum(pred, dim=-1) - torch.cumsum(target, dim=-1)
    e = (d * d).sum(dim=-1) if reduction == "sum" else (d * d).mean(dim=-1)  # (B, W, N)
    m = mask.to(e.dtype).unsqueeze(-1)                       # (B, W, 1)
    if chan_mask is None:
        denom = (mask.sum() * e.shape[-1]).clamp_min(1).to(e.dtype)
        return (e * m).sum() / denom
    cm = chan_mask.to(e.dtype)
    # (B, N) is a per-sample channel gate; (B, W, N) additionally gates per
    # token, which is what per-channel dropout masking produces.
    w = m * (cm.unsqueeze(1) if cm.dim() == 2 else cm)       # (B, W, N)
    return (e * w).sum() / w.sum().clamp_min(1.0)


def _masked_kp_losses(
    pred_kp:   torch.Tensor,  # (B, W, window_size, K, 2) — full window reconstruction
    target_kp: torch.Tensor,  # (B, W, window_size, K, 2)
    mask:      torch.Tensor,  # (B, W) bool
    kp_mask:   Optional[torch.Tensor] = None,  # (B, K) bool — tracked keypoints
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Position loss  = MSE on centroid (mean over window_size and K keypoints).
    Shape loss     = MSE on keypoint positions relative to centroid.
    Returns (pos_loss, shape_loss).  Both are 0 tensors when mask is empty.
    Supports both (B, W, K, 2) center-frame and (B, W, window_size, K, 2) full-window inputs.

    kp_mask restricts both losses to keypoints this sample actually tracks;
    the centroid is then the mean over tracked slots only.
    """
    # Mask-weighted means (no boolean gather, no device->host sync); equal to
    # F.mse_loss over the selected subset.
    if pred_kp.ndim == 5:
        B, W, WS, K, C = pred_kp.shape
        pred_kp   = pred_kp.reshape(B, W, WS * K, C)
        target_kp = target_kp.reshape(B, W, WS * K, C)
        if kp_mask is not None:
            # (B, W, WS, K, C) flattens as index = ws*K + k, so tile over WS.
            kp_mask = kp_mask.unsqueeze(1).expand(-1, WS, -1).reshape(B, WS * K)

    B, W, Nk, C = pred_kp.shape
    msum = mask.sum()
    m2 = mask.to(pred_kp.dtype).unsqueeze(-1)                 # (B, W, 1)

    if kp_mask is None:
        pred_c = pred_kp.mean(dim=2)                          # (B, W, C) centroid
        tgt_c  = target_kp.mean(dim=2)
    else:
        kv     = kp_mask.to(pred_kp.dtype)[:, None, :, None]  # (B, 1, Nk, 1)
        nv     = kv.sum(dim=2).clamp_min(1.0)                 # (B, 1, 1)
        pred_c = (pred_kp * kv).sum(dim=2) / nv               # (B, W, C)
        tgt_c  = (target_kp * kv).sum(dim=2) / nv
    dpos = (pred_c - tgt_c).pow(2)                            # (B, W, C)
    pos_loss = (dpos * m2).sum() / (msum * C).clamp_min(1).to(dpos.dtype)

    ps = pred_kp - pred_c.unsqueeze(2)                        # (B, W, Nk, C)
    ts = target_kp - tgt_c.unsqueeze(2)
    dsh = (ps - ts).pow(2)
    if kp_mask is None:
        m3 = m2.unsqueeze(-1)                                 # (B, W, 1, 1)
        shape_loss = (dsh * m3).sum() / (msum * Nk * C).clamp_min(1).to(dsh.dtype)
    else:
        w3 = m2.unsqueeze(-1) * kv                            # (B, W, Nk, 1)
        shape_loss = (dsh * w3).sum() / (w3.sum() * C).clamp_min(1.0)

    return pos_loss, shape_loss


# =============================================================================
# Individual Encoder Training Functions
# =============================================================================

def _is_main_process() -> bool:
    """True on rank 0, or whenever distributed is not in use."""
    try:
        import torch.distributed as _d
        if _d.is_available() and _d.is_initialized():
            return _d.get_rank() == 0
    except Exception:
        pass
    return True


def _individual_batch_losses(
    core: nn.Module,
    kp_recon_head: Optional[nn.Module],
    original_kp: torch.Tensor,     # (B, T, K, 2) clean keypoints
    args,
    hoa_criterion: nn.Module,
    mask_frac: float,
    mask_min_span: int,
    mask_max_span: int,
    ds_ids: Optional[torch.Tensor] = None,   # (B,) corpus index per sample
) -> torch.Tensor:
    """
    Stage-1 forward + every loss component, as one graph.

    Returns a stacked tensor of 9 entries:
        0 local_hoa_masked     1 local_hoa_unmasked
        2 global_hoa_masked    3 global_hoa_unmasked
        4 mask_pred_pos        5 mask_pred_shape
        6 recon_pos            7 recon_shape
        8 masked token fraction (detached, logging only)

    Shared by the eager path, the DDP path (IndividualTrainStep) and
    validation.
    """
    device = original_kp.device
    B, T, K, _ = original_kp.shape

    masked_kp, is_masked_frame = _span_mask(
        original_kp, mask_frac, mask_min_span, mask_max_span
    )
    # Per-corpus scales when a corpus-id vector accompanies the batch; falls
    # back to the single global scale (or none) otherwise.
    _cs = getattr(args, "_hoa_chan_scale", None)
    _mat = getattr(args, "_hoa_chan_scale_mat", None)
    if _mat is not None and ds_ids is not None:
        _cs = _mat.to(device).index_select(0, ds_ids.to(device).long())   # (B, N_feat)
    # Per-frame tracking dropout, excluded from the histograms when asked. This
    # is separate from hoa_chan below: that drops channels the corpus never
    # tracks, this drops FRAMES where a tracked channel went missing.
    _hoa_win  = getattr(args, "hoa_window", 7)
    _drop_on  = getattr(args, "hoa_dropout_mask", False)
    _drop_gran = getattr(args, "hoa_dropout_granularity", "channel")
    _N_feat_p = getattr(args, 'hoa_n_features', K * 4 + 7)
    _fvalid = _cfvalid = None
    if _drop_on:
        if _drop_gran == "frame":
            _fvalid = _frame_valid_mask(original_kp)
        else:
            _cfvalid = _channel_frame_valid(original_kp, _N_feat_p)
    local_hoa_tgt, global_hoa_tgt = _compute_hoa_targets(
        original_kp, args.hoa_bins, device,
        hoa_window=_hoa_win,
        chan_scale=_cs,
        frame_valid=_fvalid,
        chan_frame_valid=_cfvalid,
    )

    outputs = core(masked_kp)

    W             = outputs["recon_seq"].shape[1]
    window_size   = args.window_size
    window_stride = args.window_stride

    token_centers, _win_idx_cached = _token_indices(
        W, T, window_size, window_stride, device)

    is_masked_tok   = is_masked_frame[:, token_centers]
    is_unmasked_tok = ~is_masked_tok

    # HoA uses its own token masks: a token whose window held no valid frame
    # has an all-zero HoA target and is dropped. These masks are not applied
    # to the keypoint-reconstruction losses below.
    hoa_masked_tok, hoa_unmasked_tok = is_masked_tok, is_unmasked_tok
    _hoa_chan_tok = None          # (B, W, N_feat) when gating per channel
    if _fvalid is not None:
        _tok_ok = _local_token_valid(_fvalid, _hoa_win)[:, token_centers]
        hoa_masked_tok   = is_masked_tok   & _tok_ok
        hoa_unmasked_tok = is_unmasked_tok & _tok_ok
    elif _cfvalid is not None:
        # Per-channel: a channel whose window held no real frame drops out for
        # that token only, via a (B, W, N) chan_mask.
        _hoa_chan_tok = _local_chan_token_valid(_cfvalid, _hoa_win)[:, token_centers]

    N_feat       = getattr(args, 'hoa_n_features', K * 4 + 7)
    local_hoa_w  = local_hoa_tgt[:, token_centers, :N_feat]
    global_hoa_w = global_hoa_tgt[:, :N_feat].unsqueeze(1).expand(B, W, -1, -1)

    # Which universal keypoint slots this sample actually tracks, and which HoA
    # channels therefore carry signal. Derived from the clean keypoints, so it is
    # identical on every rank and needs no loader plumbing. See _kp_live_mask.
    kp_live  = _kp_live_mask(original_kp)                  # (B, K) bool
    hoa_chan = _ind_hoa_channel_mask(kp_live, N_feat)      # (B, N_feat) bool
    if _hoa_chan_tok is not None:
        # (B, N_feat) never-tracked gate AND (B, W, N_feat) per-token dropout
        # gate -> one (B, W, N_feat) weight.
        hoa_chan = hoa_chan.unsqueeze(1) & _hoa_chan_tok[..., :N_feat]

    # Softmax the local HoA prediction over bins. recon_seq comes from a linear
    # head (ConcatReconstructionHead) and is not a distribution; the softmax is
    # applied here rather than in the head because other callers consume the
    # raw output.
    local_pred = outputs["recon_seq"].view(B, W, N_feat, args.hoa_bins)
    local_pred = F.softmax(local_pred, dim=-1)
    _red = getattr(args, "hoa_emd_reduction", "sum")
    local_hoa_masked   = _masked_hoa_loss(local_pred, local_hoa_w, hoa_masked_tok,   hoa_criterion, hoa_chan, _red)
    local_hoa_unmasked = _masked_hoa_loss(local_pred, local_hoa_w, hoa_unmasked_tok, hoa_criterion, hoa_chan, _red)

    global_hoa_masked   = masked_kp.sum() * 0.0
    global_hoa_unmasked = masked_kp.sum() * 0.0
    if getattr(core, "hoa_enable", False) and outputs.get("hoa_global") is not None:
        global_pred = outputs["hoa_global"]
        global_hoa_masked   = _masked_hoa_loss(global_pred, global_hoa_w, hoa_masked_tok,   hoa_criterion, hoa_chan, _red)
        global_hoa_unmasked = _masked_hoa_loss(global_pred, global_hoa_w, hoa_unmasked_tok, hoa_criterion, hoa_chan, _red)

    mask_pred_pos = mask_pred_shape = recon_pos = recon_shape = masked_kp.sum() * 0.0
    if kp_recon_head is not None:
        emb = outputs.get("concat_embeddings", outputs["embeddings"])

        win_idx = _win_idx_cached
        tgt_kp = original_kp[:, win_idx]

        pred_kp = kp_recon_head(emb).view(B, W, window_size, K, 2)

        mask_pred_pos, mask_pred_shape = _masked_kp_losses(pred_kp, tgt_kp, is_masked_tok,   kp_live)
        recon_pos,     recon_shape     = _masked_kp_losses(pred_kp, tgt_kp, is_unmasked_tok, kp_live)

    return torch.stack([
        local_hoa_masked, local_hoa_unmasked,
        global_hoa_masked, global_hoa_unmasked,
        mask_pred_pos, mask_pred_shape,
        recon_pos, recon_shape,
        is_masked_tok.float().mean().detach(),
    ])


def _individual_total_loss(comps: torch.Tensor, args, kp_recon_weight: float) -> torch.Tensor:
    """Weighted sum of the components _individual_batch_losses returns."""
    return (
        args.hoa_weight * (comps[0] + comps[1] + comps[2] + comps[3])
        + kp_recon_weight * (comps[4] + comps[5] + comps[6] + comps[7])
    )


class IndividualTrainStep(nn.Module):
    """
    forward() = stage-1 encoder forward + full loss, for the DDP path.

    As with SocialTrainStep, this puts the encoder and kp_recon_head under one
    forward so DDP all-reduces the gradients of both.
    """

    def __init__(self, core: nn.Module, kp_recon_head: Optional[nn.Module],
                 hoa_criterion: nn.Module):
        super().__init__()
        self.core = core
        self.kp_recon_head = kp_recon_head
        self.hoa_criterion = hoa_criterion

    def forward(self, original_kp, args, mask_frac, mask_min_span, mask_max_span,
                ds_ids=None):
        return _individual_batch_losses(
            self.core, self.kp_recon_head, original_kp, args,
            self.hoa_criterion, mask_frac, mask_min_span, mask_max_span, ds_ids,
        )


def train_individual_encoder_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    args,
    epoch: int,
    kp_recon_head: Optional[nn.Module] = None,
    kp_recon_weight: float = 0.1,
    mask_frac: float = 0.15,
    mask_min_span: int = 8,
    mask_max_span: int = 24,
    subsample: float = 1.0,
    step_module: Optional[nn.Module] = None,
    sampler=None,
) -> Dict[str, float]:
    """
    Train individual encoder for one epoch.

    step_module: a DDP-wrapped IndividualTrainStep. When given, the forward and
    loss run through it so DDP reduces every gradient (encoder AND
    kp_recon_head); `model`/`kp_recon_head` are then only used for .train().
    sampler: DistributedSampler; set_epoch(epoch) is called on it so the
    shuffle differs across epochs.

    Inputs are span-masked before being fed to the model so the encoder must
    infer masked content from context rather than copying nearby frames.

    Objectives:
      • Local  HoA (7-frame centered window) from concat_embeddings [layers 4,8,12]
      • Global HoA (whole-sequence histogram) from last-layer embeddings [layer 12]
      • Keypoint position + shape reconstruction from concat_embeddings
    All four objectives are reported separately for masked and unmasked tokens.
    """
    model.train()
    if kp_recon_head is not None:
        kp_recon_head.train()

    accum: Dict[str, float] = defaultdict(float)
    num_batches = 0
    hoa_criterion = HoALoss()
    _gpu_accum = None          # device-side metric sums; read back once per epoch

    if sampler is not None and hasattr(sampler, "set_epoch"):
        sampler.set_epoch(epoch)

    n_batches = max(1, int(len(loader) * subsample))
    pbar = tqdm(itertools.islice(loader, n_batches), total=n_batches,
                desc=f"[Individual] Epoch {epoch}",
                disable=not _is_main_process())
    for _item in pbar:
        # The stage-1 dataset yields (kp,) or, with per-corpus HoA scales,
        # (kp, corpus_id).
        batch = _item[0]
        ds_ids = _item[1] if len(_item) > 1 else None
        batch = batch.to(device, non_blocking=True)
        if ds_ids is not None:
            ds_ids = ds_ids.to(device, non_blocking=True)
        B, T, D = batch.shape
        K = args.num_keypoints

        # Original, clean keypoints (NaN -> 0)
        original_kp = torch.nan_to_num(batch.view(B, T, K, 2), nan=0.0)

        # Diagnostic: print keypoint range on first batch of first epoch
        if num_batches == 0 and epoch == 1 and _is_main_process():
            xy = original_kp[..., :2]
            print(f"\n[DIAG][Individual] Keypoint range - "
                  f"min={xy.min().item():.4f}  max={xy.max().item():.4f}  "
                  f"mean={xy.mean().item():.4f}  std={xy.std().item():.4f}")

        optimizer.zero_grad()
        if step_module is not None:
            comps = step_module(original_kp, args, mask_frac,
                                mask_min_span, mask_max_span, ds_ids)
        else:
            comps = _individual_batch_losses(
                model, kp_recon_head, original_kp, args, hoa_criterion,
                mask_frac, mask_min_span, mask_max_span, ds_ids,
            )
        loss = _individual_total_loss(comps, args, kp_recon_weight)

        loss.backward()
        if step_module is not None:
            params = [p for p in step_module.parameters() if p.requires_grad]
        else:
            params = list(model.parameters())
            if kp_recon_head is not None:
                params += list(kp_recon_head.parameters())
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()

        # Accumulate metrics on the device; read back once per epoch.
        if _gpu_accum is None:
            _gpu_accum = torch.zeros(10, device=device, dtype=torch.float32)
        _gpu_accum[:9] += comps.detach().float()
        _gpu_accum[9] += loss.detach().float()
        num_batches += 1

        # The progress bar costs a sync too, so refresh it rarely.
        if _is_main_process() and num_batches % 50 == 0:
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    n = max(num_batches, 1)
    if _gpu_accum is not None:
        v = (_gpu_accum / n).tolist()          # the ONE device->host sync per epoch
        for i, k in enumerate((
                "local_hoa_masked", "local_hoa_unmasked",
                "global_hoa_masked", "global_hoa_unmasked",
                "mask_pred_pos", "mask_pred_shape",
                "recon_pos", "recon_shape", "masked_frac")):
            accum[k] = v[i]
        accum["total_loss"] = v[9]
        return dict(accum)
    return {k: v / n for k, v in accum.items()}


def validate_individual_encoder(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    args,
    kp_recon_head: Optional[nn.Module] = None,
    kp_recon_weight: float = 0.1,
    mask_frac: float = 0.15,
    mask_min_span: int = 8,
    mask_max_span: int = 24,
) -> Dict[str, float]:
    """Validate individual encoder using the same loss structure as training."""
    model.eval()
    if kp_recon_head is not None:
        kp_recon_head.eval()

    accum: Dict[str, float] = defaultdict(float)
    num_batches = 0
    hoa_criterion = HoALoss()

    with torch.no_grad():
        for _item in loader:
            batch = _item[0]
            ds_ids = _item[1] if len(_item) > 1 else None
            batch = batch.to(device)
            if ds_ids is not None:
                ds_ids = ds_ids.to(device)
            B, T, D = batch.shape
            K = args.num_keypoints

            original_kp = torch.nan_to_num(batch.view(B, T, K, 2), nan=0.0)

            # Same loss implementation as training.
            comps = _individual_batch_losses(
                model, kp_recon_head, original_kp, args, hoa_criterion,
                mask_frac, mask_min_span, mask_max_span, ds_ids,
            )
            val_loss = _individual_total_loss(comps, args, kp_recon_weight)

            accum["val_loss"]             += val_loss.item()
            accum["local_hoa_masked"]     += comps[0].item()
            accum["local_hoa_unmasked"]   += comps[1].item()
            accum["global_hoa_masked"]    += comps[2].item()
            accum["global_hoa_unmasked"]  += comps[3].item()
            accum["mask_pred_pos"]        += comps[4].item()
            accum["mask_pred_shape"]      += comps[5].item()
            accum["recon_pos"]            += comps[6].item()
            accum["recon_shape"]          += comps[7].item()
            num_batches += 1

    n = max(num_batches, 1)
    return {k: v / n for k, v in accum.items()}


# =============================================================================
# Embedding Extraction
# =============================================================================

def extract_fused_embeddings(
    model: MultiAnimalFoundationModel,
    dataset: MultiAnimalDataset,
    device: torch.device,
    batch_size: int = 8,
    return_layers: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[List[np.ndarray]]]:
    """
    Extract individual and social embeddings for all samples.

    Returns:
        individual_embs : (total_animals, W, D_model)  — projected individual embeddings
        social_embs     : (total_animals, W, D_model)  — social encoder output
        fused_embs      : (total_animals, W, 2*D_model) — concat(individual, social)
        None            — per-layer outputs are not returned (always None)
    """
    model.eval()

    all_individual = []
    all_social     = []
    all_fused      = []

    sampler    = GroupByAnimalCountSampler(dataset, batch_size=batch_size, shuffle=False)
    dataloader = DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=collate_same_n,
        num_workers=0,
    )

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Extracting embeddings"):
            keypoints = batch['keypoints'].to(device)

            # No masking during inference (mask_frac=0 default in eval mode)
            outputs = model(keypoints, return_individual=True)

            ind  = outputs['individual']  # (B, N, W, D)
            soc  = outputs['social']      # (B, N, W, D)
            fused = torch.cat([ind, soc], dim=-1)  # (B, N, W, 2D)

            # One device->host transfer per tensor instead of B*N of them.
            # (B, N, W, D) -> (B*N, W, D) keeps row order (row = b*N + n).
            B, N = ind.shape[:2]
            all_individual.append(ind.reshape(B * N, *ind.shape[2:]).cpu().numpy())
            all_social.append(soc.reshape(B * N, *soc.shape[2:]).cpu().numpy())
            all_fused.append(fused.reshape(B * N, *fused.shape[2:]).cpu().numpy())

    return (
        np.concatenate(all_individual, axis=0),
        np.concatenate(all_social, axis=0),
        np.concatenate(all_fused, axis=0),
        None,
    )


# =============================================================================
# Per-Sample Embedding Extraction (for build_embedding_matrix)
# =============================================================================

def extract_social_fused_embeddings(
    model: MultiAnimalFoundationModel,
    keypoints: np.ndarray,    # (N, T, num_mice * num_keypoints * 2) — already interpolated
    num_mice: int,
    num_keypoints: int,
    device: torch.device,
    batch_size: int = 8,
) -> "torch.Tensor":
    """
    Extract per-sample fused (individual + social) embeddings for all mice.

    Returns a tensor of shape (N, W, num_mice * 2 * D_model) that can be
    passed directly to build_embedding_matrix from mice_pipeline.py
    for per-frame offset-indexed embedding extraction.

    The W axis (token axis) is indexed by the 'offset' field of the cached
    MABe22 layout's entries, so each per-frame entry maps to embs[sample_idx, offset].
    """
    model.eval()
    N, T, _ = keypoints.shape

    # Reshape to (N, num_mice, T, num_keypoints, 2) for the social model
    kps_3d = keypoints.reshape(N, T, num_mice, num_keypoints, 2)
    kps_tensor = torch.from_numpy(kps_3d).float().permute(0, 2, 1, 3, 4)
    # Shape: (N, num_mice, T, num_keypoints, 2)

    all_fused: List[torch.Tensor] = []
    with torch.no_grad():
        for start in range(0, N, batch_size):
            batch = kps_tensor[start:start + batch_size].to(device)  # (B, M, T, K, 2)
            outputs = model(batch, return_individual=True)
            ind = outputs['individual']   # (B, M, W, D)
            soc = outputs['social']       # (B, M, W, D)
            B, M, W, D = ind.shape
            # Concat ind+soc per mouse, then flatten across mice → (B, W, M*2*D)
            fused_bm = torch.cat([ind, soc], dim=-1)               # (B, M, W, 2D)
            fused_bw = fused_bm.permute(0, 2, 1, 3).reshape(B, W, M * 2 * D)
            all_fused.append(fused_bw.cpu())

    return torch.cat(all_fused, dim=0)   # (N, W, M*2*D)


def extract_ind_soc_base(
    model: MultiAnimalFoundationModel,
    keypoints: np.ndarray,    # (N, T, num_mice * num_keypoints * 2)
    num_mice: int,
    num_keypoints: int,
    device: torch.device,
    batch_size: int = 8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Extract individual and social embeddings separately.

    Returns:
        ind: (N, M, W, D)
        soc: (N, M, W, D)
    """
    model.eval()
    N, T, _ = keypoints.shape
    kps_3d = keypoints.reshape(N, T, num_mice, num_keypoints, 2)
    kps_tensor = torch.from_numpy(kps_3d).float().permute(0, 2, 1, 3, 4)

    all_ind: List[torch.Tensor] = []
    all_soc: List[torch.Tensor] = []
    n_batches = (N + batch_size - 1) // batch_size
    with torch.no_grad():
        for start in tqdm(range(0, N, batch_size), total=n_batches,
                          desc="Extracting embeddings", leave=False):
            batch = kps_tensor[start:start + batch_size].to(device)
            outputs = model(batch, return_individual=True)
            all_ind.append(outputs['individual'].cpu())   # (B, M, W, D)
            all_soc.append(outputs['social'].cpu())        # (B, M, W, D)

    return torch.cat(all_ind, dim=0), torch.cat(all_soc, dim=0)


def fuse_embeddings(ind: torch.Tensor, soc: torch.Tensor, emb_type: str) -> torch.Tensor:
    """
    Derive a per-sample embedding tensor from base ind/soc embeddings.

    Supported emb_type values:
        "ind_mean"     — mean over mice, individual only          → (N, W, D)
        "ind_cat"      — concat over mice, individual only        → (N, W, M*D)
        "soc_mean"     — mean over mice, social only              → (N, W, D)
        "soc_cat"      — concat over mice, social only            → (N, W, M*D)
        "ind+soc_mean" — mean over mice, cat(ind, soc)            → (N, W, 2D)
        "ind+soc_cat"  — concat over mice, cat(ind_cat, soc_cat)  → (N, W, 2*M*D)
    Returns:
        (N, W, D_out)
    """
    N, M, W, D = ind.shape

    def _cat_mice(x: torch.Tensor) -> torch.Tensor:
        # (N, M, W, D) → (N, W, M*D)
        return x.permute(0, 2, 1, 3).reshape(N, W, M * D)

    if emb_type == "ind_mean":
        return ind.mean(dim=1)                                           # (N, W, D)
    elif emb_type == "ind_cat":
        return _cat_mice(ind)                                            # (N, W, M*D)
    elif emb_type == "soc_mean":
        return soc.mean(dim=1)                                           # (N, W, D)
    elif emb_type == "soc_cat":
        return _cat_mice(soc)                                            # (N, W, M*D)
    elif emb_type == "ind+soc_mean":
        return torch.cat([ind.mean(dim=1), soc.mean(dim=1)], dim=-1)    # (N, W, 2D)
    else:  # "ind+soc_cat"
        return torch.cat([_cat_mice(ind), _cat_mice(soc)], dim=-1)      # (N, W, 2*M*D)


# =============================================================================
# Fused Classifier Training
# =============================================================================

def train_fused_classifier(
    fused_embs: np.ndarray,
    labels: np.ndarray,
    label_names: List[str],
    train_mask: np.ndarray,
    val_mask: Optional[np.ndarray],
    test_mask: Optional[np.ndarray],
    classifier_type: str,
    mlp_hidden: Tuple[int, ...],
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    threshold: float,
    device: torch.device,
) -> nn.Module:
    """Train classifier on fused embeddings."""

    # Flatten time dimension: (N, W, D) -> (N, D) via mean pooling
    x_all = fused_embs.mean(axis=1)  # (N, D)

    # Split
    x_train = x_all[train_mask]
    y_train = labels[train_mask]

    x_val = x_all[val_mask] if val_mask is not None else None
    y_val = labels[val_mask] if val_mask is not None else None

    x_test = x_all[test_mask] if test_mask is not None else None
    y_test = labels[test_mask] if test_mask is not None else None

    # Build classifier
    input_dim = x_train.shape[1]
    output_dim = y_train.shape[1] if y_train.ndim > 1 else 1

    model = build_classifier(input_dim, output_dim, classifier_type, mlp_hidden, "legacy").to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()

    train_dataset = TensorDataset(
        torch.from_numpy(x_train).float(),
        torch.from_numpy(y_train).float()
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    model.train()
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        count = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * xb.size(0)
            count += xb.size(0)

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            avg_loss = total_loss / max(count, 1)
            print(f"[classifier] epoch={epoch} loss={avg_loss:.4f}")

            # Evaluate at final epoch
            if epoch == epochs:
                model.eval()

                train_probs = predict_probabilities(model, x_train, batch_size, device)
                train_preds = threshold_predictions(train_probs, threshold)
                compute_f1_per_class(y_train, train_preds, "train", label_names)

                if x_val is not None:
                    val_probs = predict_probabilities(model, x_val, batch_size, device)
                    val_preds = threshold_predictions(val_probs, threshold)
                    compute_f1_per_class(y_val, val_preds, "val", label_names)

                if x_test is not None:
                    test_probs = predict_probabilities(model, x_test, batch_size, device)
                    test_preds = threshold_predictions(test_probs, threshold)
                    compute_f1_per_class(y_test, test_preds, "test", label_names)

                model.train()

    return model
