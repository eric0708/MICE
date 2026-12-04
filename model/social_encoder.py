"""
Social encoder architectures for multi-animal foundation model.

Classes:
    PerceiverSocialEncoder      - Perceiver-style cross-attention encoder (encode→process→decode)
    MultiAnimalFoundationModel  - Wraps individual encoder + social encoder + pairwise heads
"""

import random
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# =============================================================================
# Masking utility
# =============================================================================

# Cache of arange(W) per (W, device).
_ARANGE_W_CACHE = {}


def _cached_arange_w(n: int, device) -> torch.Tensor:
    key = (n, device)
    hit = _ARANGE_W_CACHE.get(key)
    if hit is None:
        hit = torch.arange(n, device=device)
        _ARANGE_W_CACHE[key] = hit
    return hit


def _span_mask_embeddings(
    x: torch.Tensor,           # (B, N, W, D)
    mask_token: torch.Tensor,  # (D,)
    mask_frac: float,
    min_span: int,
    max_span: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply contiguous-span masking in the W (token) dimension, independently
    per animal per batch item.  Masked positions are replaced with mask_token.

    Returns:
        x_masked  : (B, N, W, D)  — masked copy of x
        is_masked : (B, N, W)     — bool, True at masked positions
    """
    B, N, W, D = x.shape
    dev = x.device
    target_n = max(1, int(W * mask_frac))

    # Vectorised over (B, N). Spans are applied until the cumulative masked
    # length reaches target_n, including the span that crosses it.
    S = max(1, -(-target_n // max(1, min_span)))
    spans = torch.randint(min_span, max_span + 1, (B, N, S), device=dev)
    high = (W - spans + 1).clamp_min(1)
    starts = (torch.rand(B, N, S, device=dev) * high).long().clamp_(0, W - 1)
    ends = torch.minimum(starts + spans, torch.full_like(starts, W))
    lens = ends - starts
    keep = (torch.cumsum(lens, dim=2) - lens) < target_n            # (B, N, S)

    pos = _cached_arange_w(W, dev).view(1, 1, 1, W)
    inside = (pos >= starts.unsqueeze(-1)) & (pos < ends.unsqueeze(-1))
    is_masked = (inside & keep.unsqueeze(-1)).any(dim=2)            # (B, N, W)

    m = is_masked.unsqueeze(-1)                                     # (B,N,W,1)
    x_masked = torch.where(m, mask_token.to(x.dtype).view(1, 1, 1, D), x)
    return x_masked, is_masked


# =============================================================================
# Perceiver-Style Social Encoder
# =============================================================================

def _causal_time_mask(W: int, device) -> torch.Tensor:
    """
    (W, W) bool mask for nn.TransformerEncoderLayer where True == "cannot attend".

    Upper triangle above the diagonal is masked, so timestep w attends only to
    timesteps <= w. Temporal attention is the only cross-time operation in the
    social encoders, so this mask makes the social stage past-only.
    """
    return torch.triu(torch.ones(W, W, dtype=torch.bool, device=device), diagonal=1)


class NtoNSocialEncoder(nn.Module):
    """
    Direct N-to-N attention between animals instead of a learned latent
    codebook (social_mode="nton").

    Same interface as PerceiverSocialEncoder, with the same encode/decode
    cross-attentions and temporal attention; the self-attention stack is
    applied to the animal tokens themselves, so information routes
    animal→animal rather than animal→latent→animal.
    """

    def __init__(
        self,
        d_model: int = 192,
        num_latents: int = 32,   # unused; kept for signature compatibility
        num_heads: int = 8,
        num_layers: int = 2,
        dropout: float = 0.1,
        causal: bool = False,
    ):
        super().__init__()
        self.causal = causal
        self.d_model = d_model
        self.num_latents = num_latents

        self.encode_cross_attn = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True
        )
        self.encode_norm = nn.LayerNorm(d_model)

        self.self_attn_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model, num_heads, d_model * 4, dropout,
                batch_first=True, norm_first=True,
            )
            for _ in range(num_layers)
        ])

        self.temporal_attn = nn.TransformerEncoderLayer(
            d_model, num_heads, d_model * 4, dropout,
            batch_first=True, norm_first=True,
        )

        self.decode_cross_attn = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True
        )
        self.decode_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, W, D = x.shape
        x_bw = x.permute(0, 2, 1, 3).reshape(B * W, N, D)      # (B*W, N, D)

        # ENCODE: animals attend to animals (no latent bottleneck)
        enc_out, _ = self.encode_cross_attn(query=x_bw, key=x_bw, value=x_bw)
        h = self.encode_norm(x_bw + enc_out)

        # PROCESS 1: self-attention over animals within a timestep
        for layer in self.self_attn_layers:
            h = layer(h)

        # PROCESS 2: temporal attention across W, per animal slot
        h_bw = h.reshape(B, W, N, D)
        h_bn = h_bw.permute(0, 2, 1, 3).reshape(B * N, W, D)
        _tmask = _causal_time_mask(W, h_bn.device) if self.causal else None
        h_bn = self.temporal_attn(h_bn, src_mask=_tmask)
        h = (
            h_bn.reshape(B, N, W, D)
            .permute(0, 2, 1, 3)
            .reshape(B * W, N, D)
        )

        # DECODE: same residual structure as the Perceiver
        dec_out, _ = self.decode_cross_attn(query=x_bw, key=h, value=h)
        out = self.decode_norm(x_bw + dec_out)
        return out.reshape(B, W, N, D).permute(0, 2, 1, 3)


class PerceiverSocialEncoder(nn.Module):
    """
    Perceiver-style social encoder with a learned latent codebook.

    Flow (at each timestep w, processing all W in parallel via reshape):
      1. ENCODE  : learned latent queries cross-attend to N animal embeddings
                   (K/V = animals → variable N handled naturally here)
      2. PROCESS : latent self-attention (within each timestep)
                   then temporal attention (across W timesteps, per latent slot)
      3. DECODE  : each animal's embedding cross-attends to processed latents
                   → output adds residual from input (social context + individual position/motion)

    Input is already in d_model space — projection is handled externally.
    """

    def __init__(
        self,
        d_model: int = 192,
        num_latents: int = 32,
        num_heads: int = 8,
        num_layers: int = 2,
        dropout: float = 0.1,
        causal: bool = False,
    ):
        super().__init__()
        self.causal = causal
        self.d_model = d_model
        self.num_latents = num_latents

        # Learnable latent codebook
        self.latent_queries = nn.Parameter(torch.randn(num_latents, d_model) * 0.02)

        # ENCODE: latents cross-attend to animals
        self.encode_cross_attn = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True
        )
        self.encode_norm = nn.LayerNorm(d_model)

        # PROCESS 1: latent self-attention (within each timestep)
        self.latent_self_attn_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model, num_heads, d_model * 4, dropout,
                batch_first=True, norm_first=True,
            )
            for _ in range(num_layers)
        ])

        # PROCESS 2: temporal attention (across W timesteps, per latent slot)
        self.temporal_attn = nn.TransformerEncoderLayer(
            d_model, num_heads, d_model * 4, dropout,
            batch_first=True, norm_first=True,
        )

        # DECODE: animals cross-attend to processed latents (residual + LayerNorm)
        self.decode_cross_attn = nn.MultiheadAttention(
            d_model, num_heads, dropout=dropout, batch_first=True
        )
        self.decode_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x : (B, N, W, D_model) — projected (and optionally masked) individual embeddings

        Returns:
            h : (B, N, W, D_model) — social embedding per animal
                (LayerNorm of input + decoded latent context)
        """
        B, N, W, D = x.shape

        # Reshape for per-timestep attention: (B, N, W, D) → (B*W, N, D)
        x_bw = x.permute(0, 2, 1, 3).reshape(B * W, N, D)

        # Expand latent codebook to batch
        latents = self.latent_queries.unsqueeze(0).expand(B * W, -1, -1)  # (B*W, L, D)

        # ── ENCODE ─────────────────────────────────────────────────────────────
        enc_out, _ = self.encode_cross_attn(query=latents, key=x_bw, value=x_bw)
        latents = self.encode_norm(latents + enc_out)  # (B*W, L, D)

        # ── PROCESS 1: latent self-attention ───────────────────────────────────
        for layer in self.latent_self_attn_layers:
            latents = layer(latents)  # (B*W, L, D)

        # ── PROCESS 2: temporal attention ──────────────────────────────────────
        # (B*W, L, D) → (B, W, L, D) → (B*L, W, D) → temporal attn → back
        latents_bw  = latents.reshape(B, W, self.num_latents, D)
        latents_bl  = latents_bw.permute(0, 2, 1, 3).reshape(B * self.num_latents, W, D)
        _tmask = _causal_time_mask(W, latents_bl.device) if self.causal else None
        latents_bl  = self.temporal_attn(latents_bl, src_mask=_tmask)  # (B*L, W, D)
        latents     = (
            latents_bl
            .reshape(B, self.num_latents, W, D)
            .permute(0, 2, 1, 3)
            .reshape(B * W, self.num_latents, D)
        )

        # ── DECODE: animals cross-attend to processed latents ──────────────────
        # Attention weights are averaged over heads by default; setting
        # _capture_attn_per_head keeps per-head weights.
        _per_head = getattr(self, "_capture_attn_per_head", False)
        dec_out, _dec_w = self.decode_cross_attn(
            query=x_bw, key=latents, value=latents,
            need_weights=getattr(self, "_capture_attn", False),
            average_attn_weights=not _per_head,
        )
        if getattr(self, "_capture_attn", False):
            # (B*W, N, L) (or (B*W, H, N, L) per head): for each animal at each
            # timestep, the attention distribution over the L latent slots.
            self.last_decode_attn = _dec_w.detach()
        h = self.decode_norm(x_bw + dec_out)  # (B*W, N, D) — residual from input

        # Reshape back: (B*W, N, D) → (B, W, N, D) → (B, N, W, D)
        h = h.reshape(B, W, N, D).permute(0, 2, 1, 3)
        return h


# =============================================================================
# Multi-Animal Foundation Model
# =============================================================================

class MultiAnimalFoundationModel(nn.Module):
    """
    Foundation model for variable number of animals.

    Architecture:
      1. Individual Encoder  — pretrained, frozen; produces concat_embeddings per animal
      2. Input Projection    — Linear(d_ind + K*2 → d_model): fuses individual embeddings
                               and raw keypoints (at token center frames) in one step
      3. Span Masking        — randomly replaces W-dim token positions with mask_token
      4. Social Encoder      — Perceiver encode→process→decode (residual on the input)
      5. Pairwise Heads      — pairwise_proj / feature_hoa_head / kp_dist_head for self-supervised training

    Self-supervised objectives (linear heads, applied over all valid pairs):
      • Pairwise HoA (K*3+8 features × hoa_bins):
          kp_dist(K)        — per-body-part Euclidean distance / body-length
          vel_diff(K*2)     — |vel_i − vel_j| per xy per keypoint / body-length
          centroid_dist(1)  — ||ctr_i − ctr_j|| / body-length
          heading_cos(1)    — (1+cos(h_j−h_i))/2  parallel=1, anti-parallel=0
          heading_sin(1)    — |sin(h_j−h_i)|       perpendicular=1, collinear=0
          face_to_face(1)   — chasing=0, face-to-face=1
          size_diff(1)      — |bl_i−bl_j| / max(bl_i,bl_j)
          paw_ear_diff(1)   — grooming asymmetry between the pair
          tail_diff(1)      — arousal/stress asymmetry between the pair
          turn_diff(1)      — angular distance between turning rates
      • Direct distance regression (K+1): per-body-part dists + centroid dist

    Both objectives are computed for masked and unmasked token positions separately.
    """

    def __init__(
        self,
        individual_encoder: nn.Module,
        d_ind: int,
        d_model: int = 192,
        num_latents: int = 32,
        num_social_layers: int = 2,
        num_keypoints: int = 12,
        hoa_bins: int = 32,
        window_size: int = 5,
        window_stride: int = 1,
        freeze_individual: bool = True,
        social_mode: str = "perceiver",
        fuse_keypoints: bool = True,
        causal: bool = False,
    ):
        """
        social_mode:
            "perceiver" — Perceiver encoder with a learned latent codebook (default)
            "nton"      — direct N-to-N attention between animals (no codebook)
            "solo"      — social encoder applied to each animal in isolation
                          (same architecture, no cross-animal information)
        fuse_keypoints:
            False drops raw keypoints from the input projection, so the social
            stage sees only the individual embedding.
        """
        super().__init__()

        # Store hyperparameters needed by the trainer
        self.d_model        = d_model
        self.num_keypoints  = num_keypoints
        self.hoa_bins       = hoa_bins
        self.window_size    = window_size
        self.window_stride  = window_stride

        # Stage 1: Individual encoder (pretrained, optionally frozen)
        self.individual_encoder = individual_encoder
        if freeze_individual:
            for param in self.individual_encoder.parameters():
                param.requires_grad = False

        # Stage 2: Project concat(individual_embeddings, raw_keypoints) → d_model in one step
        self.social_mode = social_mode
        self.fuse_keypoints = fuse_keypoints
        _in_dim = d_ind + (num_keypoints * 2 if fuse_keypoints else 0)
        self.input_proj = nn.Linear(_in_dim, d_model)

        # Learnable mask token (replaces masked positions after projection, in D_model space)
        self.mask_token = nn.Parameter(torch.zeros(d_model))
        nn.init.normal_(self.mask_token, std=0.02)

        # Stage 3: Social encoder
        self.causal = causal
        _enc_cls = NtoNSocialEncoder if social_mode == "nton" else PerceiverSocialEncoder
        self.social_encoder = _enc_cls(
            causal=causal,
            d_model=d_model,
            num_latents=num_latents,
            num_layers=num_social_layers,
        )

        # Pairwise supervision heads (all purely linear — no nonlinearity)
        # Input: concat([h_i + h_j, h_i * h_j]) ∈ R^(2*d_model) → R^d_model
        self.pairwise_proj = nn.Linear(d_model * 2, d_model)
        # Predict local HoA over full pairwise feature vector:
        #   kp_dist(K) + vel_diff(K*2) + 8 relational scalars = K*3 + 8
        _n_soc_feat = 3 * num_keypoints + 8
        self.feature_hoa_head = nn.Linear(d_model, _n_soc_feat * hoa_bins)
        # Predict per-body-part distances + centroid distance (direct regression)
        self.kp_dist_head = nn.Linear(d_model, num_keypoints + 1)  # K body-parts + centroid

    # ------------------------------------------------------------------
    def _freeze_individual(self) -> bool:
        return not any(p.requires_grad for p in self.individual_encoder.parameters())

    def encode_individual(self, keypoints: torch.Tensor) -> torch.Tensor:
        """
        Args:
            keypoints : (B, N, T, K, 2)
        Returns:
            emb : (B, N, W, D_ind)  — concat_embeddings from layers 4/8/12
        """
        B, N, T, K, C = keypoints.shape
        kp_flat = keypoints.reshape(B * N, T, K, C)
        kp_flat = torch.nan_to_num(kp_flat, nan=0.0)

        outputs = self.individual_encoder(kp_flat)
        emb = outputs.get("concat_embeddings", outputs["embeddings"])  # (B*N, W, D_ind)

        if self._freeze_individual():
            emb = emb.detach()

        W, D = emb.shape[1], emb.shape[2]
        return emb.reshape(B, N, W, D)

    # ------------------------------------------------------------------
    def forward(
        self,
        keypoints: torch.Tensor,
        mask_frac: float = 0.0,
        mask_min_span: int = 2,
        mask_max_span: int = 6,
        return_individual: bool = False,
    ) -> Dict[str, Any]:
        """
        Args:
            keypoints      : (B, N, T, K, 2)
            mask_frac      : fraction of W tokens to mask per animal (0 = no masking)
            mask_min_span  : minimum span length for masking
            mask_max_span  : maximum span length for masking
            return_individual : whether to include projected individual embeddings in output

        Returns dict with:
            social    : (B, N, W, D_model) — social encoder output
            is_masked : (B, N, W) bool     — which token positions were masked
            individual: (B, N, W, D_model) — projected individual embeddings (if requested)
        """
        B, N, T, K, C = keypoints.shape

        # Encode individual animals
        ind_emb = self.encode_individual(keypoints)  # (B, N, W, D_ind)
        _, _, W, _ = ind_emb.shape

        # Raw keypoints at each token's center frame
        token_centers = (
            torch.arange(W, device=keypoints.device) * self.window_stride + self.window_size // 2
        ).clamp(0, T - 1)
        kp_centers = torch.nan_to_num(
            keypoints[:, :, token_centers], nan=0.0
        )  # (B, N, W, K, C)

        # Single projection from concat(individual_emb, raw_keypoints) → d_model
        # (raw keypoints dropped when fuse_keypoints=False)
        if self.fuse_keypoints:
            x_proj = self.input_proj(
                torch.cat([ind_emb, kp_centers.reshape(B, N, W, K * C)], dim=-1)
            )  # (B, N, W, D_model)
        else:
            x_proj = self.input_proj(ind_emb)

        B, N, W, D = x_proj.shape

        # Apply span masking in W dimension (per animal, per batch item)
        if mask_frac > 0.0 and self.training:
            x_masked, is_masked = _span_mask_embeddings(
                x_proj, self.mask_token, mask_frac, mask_min_span, mask_max_span
            )
        else:
            x_masked  = x_proj
            is_masked = torch.zeros(B, N, W, dtype=torch.bool, device=x_proj.device)

        # Social encoding
        if self.social_mode == "solo":
            # Each animal is passed through the encoder alone.
            h = torch.stack(
                [self.social_encoder(x_masked[:, n:n + 1])[:, 0] for n in range(N)],
                dim=1,
            )
        else:
            h = self.social_encoder(x_masked)  # (B, N, W, D_model)

        result: Dict[str, Any] = {
            "social":    h,
            "is_masked": is_masked,
        }
        if return_individual:
            result["individual"] = x_proj  # unmasked projected embeddings

        return result
