import math
from typing import Optional, Dict, List, Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.utils import transform_to_windows


# ----------------------------- Small utilities --------------------------------

class SimpleSE(nn.Module):
    """
    Squeeze-Excitation over channel dim for token vectors.
    x: (B, W, D) -> (B, W, D)
    """
    def __init__(self, dim: int, r: int = 8):
        super().__init__()
        assert dim >= r, "SE reduction r must be <= dim"
        self.fc = nn.Sequential(
            nn.Linear(dim, dim // r, bias=False),
            nn.ReLU(),
            nn.Linear(dim // r, dim, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.fc(x)  # (B, W, D)
        return x * w


# ----------------------------- Time Embedding ---------------------------------

class TimeEmbeddingLayer(nn.Module):
    """
    Sinusoidal time embeddings using absolute positions (provided by caller).

    Forward:
        tokens: (B, W, D)
        absolute_positions: (B, W) long/float with global indices for each window token
    """
    def __init__(self, token_dim: int):
        super().__init__()
        self.token_dim = token_dim

    @staticmethod
    def _sinusoid(pos: torch.Tensor, dim: int) -> torch.Tensor:
        # pos: (...,) -> (..., dim)
        pos = pos.float().unsqueeze(-1)  # (..., 1)
        div = torch.exp(
            torch.arange(0, dim, 2, device=pos.device).float() * (-(math.log(10000.0) / dim))
        )
        pe = torch.zeros(*pos.shape[:-1], dim, device=pos.device)
        pe[..., 0::2] = torch.sin(pos * div)
        pe[..., 1::2] = torch.cos(pos * div)
        return pe

    def forward(self, tokens: torch.Tensor, absolute_positions: torch.Tensor) -> torch.Tensor:
        B, W, D = tokens.shape
        assert D == self.token_dim, "token_dim mismatch in TimeEmbeddingLayer"
        pe = self._sinusoid(absolute_positions, D)  # (B, W, D)
        return tokens + pe


# ----------------------------- Patching Layers --------------------------------

class PatchingLayer(nn.Module):
    """
    Windowed Conv2D-based patcher for sequences (and optional features).
    Uses ReLU throughout. Adds a small post-FFN + SE block for richer tokens.

    Inputs (to forward):
      keypoint_data: (B, T, K, 2)
      features    : (B, T, F) or None
    Output:
      tokens: (B, W, token_dim) where W = num_windows
    """
    def __init__(
        self,
        num_keypoints: int,
        window_size: int,
        window_stride: int,
        kernel_size=(3, 4),
        stride=(1, 2),
        token_dim: int = 128,
        use_features: bool = False,
        num_features: Optional[int] = None,
    ):
        super().__init__()
        self.num_keypoints = num_keypoints
        self.window_size = window_size
        self.window_stride = window_stride
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.stride = stride if isinstance(stride, tuple) else (stride, stride)
        self.token_dim = token_dim
        self.use_features = use_features
        self.num_features = num_features if use_features else 0

        pad_t = self.kernel_size[0] - 1
        pad_w = 2  # to emulate "same" over width slices (coords/features)

        # ---- sequence branch (keypoints flattened over coords) ----
        self.seq_conv2d = nn.Conv2d(
            in_channels=1,
            out_channels=32,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=(pad_t, pad_w),
        )
        seq_h = (self.window_size + pad_t - 1) // self.stride[0] + 1
        seq_w = (self.num_keypoints * 2 + pad_w - 2) // self.stride[1] + 1
        seq_flat = 32 * seq_h * seq_w

        in_dim = seq_flat

        # ---- optional features branch -----------------------------
        if self.use_features:
            self.feat_conv2d = nn.Conv2d(
                in_channels=1,
                out_channels=32,
                kernel_size=self.kernel_size,
                stride=self.stride,
                padding=(pad_t, pad_w),
            )
            feat_h = seq_h
            feat_w = (self.num_features + pad_w - 2) // self.stride[1] + 1
            feat_flat = 32 * feat_h * feat_w
            in_dim += feat_flat
        else:
            feat_flat = 0

        # ---- projection to token dim + post-FFN + SE --------------
        self.linear = nn.Linear(in_dim, self.token_dim)
        self.post_block = nn.Sequential(
            nn.LayerNorm(self.token_dim),
            nn.Linear(self.token_dim, 4 * self.token_dim),
            nn.ReLU(),
            nn.Linear(4 * self.token_dim, self.token_dim),
        )
        self.post_se = SimpleSE(self.token_dim)
        self.post_dropout = nn.Dropout(p=0.1)
        self.act = nn.ReLU()

        # cache geometry
        self._seq_h, self._seq_w = seq_h, seq_w
        self._feat_h, self._feat_w = (feat_h if self.use_features else 0), (feat_w if self.use_features else 0)
        self._seq_flat, self._feat_flat = seq_flat, feat_flat

    def forward(self, keypoint_data: torch.Tensor, features: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Windows
        seq_windows = transform_to_windows(keypoint_data, self.window_size, self.window_stride)
        # (B, W, win, K, 2) -> (B*W, 1, win, K*2)
        B, W = seq_windows.shape[:2]
        seq_batch = seq_windows.view(B * W, self.window_size, self.num_keypoints * 2).unsqueeze(1).float()

        # Conv + ReLU
        s = self.act(self.seq_conv2d(seq_batch))  # (B*W, 32, H, W')
        s = s.flatten(1)                          # (B*W, seq_flat)

        if self.use_features and features is not None and self.num_features > 0:
            feat_windows = transform_to_windows(features, self.window_size, self.window_stride)
            feat_batch = feat_windows.view(B * W, self.window_size, self.num_features).unsqueeze(1).float()
            f = self.act(self.feat_conv2d(feat_batch))  # (B*W, 32, H, W'feat)
            f = f.flatten(1)                            # (B*W, feat_flat)
            z_in = torch.cat([s, f], dim=1)
        else:
            z_in = s

        # Project → token, add small post-FFN + SE (residual)
        tokens = self.linear(z_in)                        # (B*W, token_dim)
        tokens = tokens.view(B, W, -1)                    # (B, W, token_dim)
        tokens = tokens + self.post_se(self.post_block(tokens))
        tokens = self.post_dropout(tokens)
        return tokens


# ----------------------------- ALBERT Backbone --------------------------------

class ALBERTBackboneModel(nn.Module):
    """
    ALBERT backbone with configurable hidden/output size.
    Ensures attentions & hidden states are returned for hooks.
    """
    def __init__(self, hidden_dim: int = 42, num_layers: int = 12, num_heads: int = 6):
        super().__init__()
        assert hidden_dim % num_heads == 0, "hidden_dim must be divisible by num_heads."
        # Imported lazily: only this ALBERT backbone (MouseFoundationModel /
        # MultiScaleMouseFoundationModel) needs `transformers`; the MICE
        # encoders import other classes from this module without it.
        from transformers import AlbertConfig, AlbertModel
        cfg = AlbertConfig(
            embedding_size=hidden_dim,
            hidden_size=hidden_dim,
            num_attention_heads=num_heads,            # e.g. 42 / 6 = 7 dims/head
            intermediate_size=hidden_dim * 4,
            num_hidden_layers=num_layers,
        )
        # Always return attentions and hidden states.
        cfg.output_attentions = True
        cfg.output_hidden_states = True
        cfg.return_dict = True
        self.albert = AlbertModel(cfg)

    def forward(self, token_embeddings: torch.Tensor, attention_mask: Optional[torch.Tensor] = None, **kwargs):
        # Default to returning attentions/hidden states unless the caller overrides.
        kwargs.setdefault('output_attentions', True)
        kwargs.setdefault('output_hidden_states', True)
        kwargs.setdefault('return_dict', True)

        return self.albert(
            inputs_embeds=token_embeddings,
            attention_mask=attention_mask,
            **kwargs,
        )


# ----------------------------- Reconstruction Heads ---------------------------

class ContrastiveHead(nn.Module):
    """
    Projection head for contrastive learning (SimCLR/InfoNCE).
    Projects the ALBERT output (42-d) to a lower dimension and normalizes it.
    """
    def __init__(self, input_dim, output_dim=32):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(input_dim, input_dim),
            nn.ReLU(),
            nn.Linear(input_dim, output_dim)
        )

    def forward(self, x):
        # x: (B, T, D)
        # Global Average Pooling over time to get sequence representation
        x_pool = x.mean(dim=1) # (B, D)
        z = self.proj(x_pool)  # (B, output_dim)
        return F.normalize(z, dim=-1)


class LinearReconstructionHead(nn.Module):
    """
    Lightweight linear reconstruction head for self-supervised training.
    Reconstructs window keypoints and optional features from each token.
    Uses ONLY ReLU.
    """
    def __init__(self, output_dim: int, num_keypoints: int, window_size: int,
                 use_features: bool = False, num_features: Optional[int] = None):
        super().__init__()
        self.output_dim   = output_dim
        self.num_keypoints = num_keypoints
        self.window_size   = window_size
        self.use_features  = use_features
        self.num_features  = num_features if use_features else 0

        self.seq_linear = nn.Linear(output_dim, window_size * num_keypoints * 2, bias=True)
        if self.use_features and self.num_features > 0:
            self.feat_linear = nn.Linear(output_dim, window_size * self.num_features, bias=True)
        else:
            self.feat_linear = None
        self.act = nn.ReLU()

    def forward(self, token_embeddings: torch.Tensor):
        """
        token_embeddings: (B, W, D=42)
        Returns:
          reconstructed_seq : (B, W, window_size, num_keypoints, 2)
          reconstructed_feat: (B, W, window_size, num_features) or None
        """
        B, W, D = token_embeddings.shape
        x = token_embeddings.reshape(B * W, D)
        seq_flat = self.act(self.seq_linear(x))
        seq = seq_flat.view(B, W, self.window_size, self.num_keypoints, 2)
        if self.feat_linear is not None:
            feat_flat = self.act(self.feat_linear(x))
            feat = feat_flat.view(B, W, self.window_size, self.num_features)
        else:
            feat = None
        return seq, feat


class HoAHead(nn.Module):
    """
    Optional future-action histogram head (self-supervised).
    Produces per-time bin distributions for action features without labels.
    """
    def __init__(self, in_dim: int, num_action_feats: int, num_bins: int = 32):
        super().__init__()
        self.num_action_feats = num_action_feats
        self.num_bins = num_bins
        self.proj = nn.Linear(in_dim, num_action_feats * num_bins)

    def forward(self, x: torch.Tensor):
        # x: (B, W, D)
        B, W, D = x.shape
        logits = self.proj(x).view(B, W, self.num_action_feats, self.num_bins)
        return torch.softmax(logits, dim=-1)


# ----------------------------- Main Model -------------------------------------

class MouseFoundationModel(nn.Module):
    """
    Windowed foundation model with:
      - Conv patching (optional features) → token_dim
      - Optional Absolute Time Embedding (toggle) with Pre/Post Norm+Dropout
      - Linear projection to ALBERT hidden size (hidden_dim, default 42)
      - ALBERT encoder (hidden_dim == output_dim) with attentions & hidden states enabled
      - Linear Reconstruction head for SSL (no labels)
      - Optional HoA head
    """
    def __init__(
        self,
        seq_len: int,                   # not directly used; kept for API compatibility
        num_keypoints: int,
        window_size: int,
        window_stride: int,
        backbone_model: str = 'ALBERT',
        pretrain_model: Optional[str] = None,  # unused; kept for API parity
        head: str = 'Reconstruction',
        hidden_dim: int = 42,           # ALBERT hidden size
        kernel_size=(3, 4),
        stride=(1, 2),
        token_dim: int = 128,           # patching token dim (can differ from 42)
        output_dim: int = 42,           # ALBERT output size (== hidden_dim)
        use_features: bool = False,
        num_features: Optional[int] = None,
        hoa_enable: bool = False,
        hoa_bins: int = 32,
        hoa_horizon: int = 30,
        hoa_from: str = "both",
        albert_layers: int = 12,
        albert_heads: int = 3,
        num_stages: int = 1,            # number of stacked ALBERT stages
        use_time_embed: bool = True,    # toggle absolute time embeddings
        contrastive_enable: bool = False, # toggle contrastive head
        contrastive_dim: int = 32,      # dimension of projected embedding
    ):
        super().__init__()

        # --- Patching ---
        self.patching_layer = PatchingLayer(
            num_keypoints=num_keypoints,
            window_size=window_size,
            window_stride=window_stride,
            kernel_size=kernel_size,
            stride=stride,
            token_dim=token_dim,
            use_features=use_features,
            num_features=num_features,
        )

        # --- Time embedding & normalization path (toggleable) ---
        self.use_time_embed = use_time_embed
        if self.use_time_embed:
            self.time_embedding_layer = TimeEmbeddingLayer(token_dim=token_dim)
        else:
            self.time_embedding_layer = None  # to make hasattr checks explicit

        self.pre_norm  = nn.LayerNorm(token_dim)
        self.pre_drop  = nn.Dropout(0.1)
        self.post_norm = nn.LayerNorm(token_dim)
        self.post_drop = nn.Dropout(0.1)

        # --- Projection to ALBERT hidden ---
        self.pre_backbone_proj = nn.Identity() if token_dim == hidden_dim else nn.Linear(token_dim, hidden_dim)

        # --- Backbone ---
        if backbone_model == 'ALBERT':
            self.backbone_stages = nn.ModuleList()
            assert albert_layers % num_stages == 0, "albert_layers must be divisible by num_stages"
            layers_per_stage = albert_layers // num_stages
            
            for _ in range(num_stages):
                self.backbone_stages.append(
                    ALBERTBackboneModel(hidden_dim=hidden_dim, num_layers=layers_per_stage, num_heads=albert_heads)
                )
        else:
            raise NotImplementedError(f"Backbone {backbone_model} not implemented. Use 'ALBERT'.")

        # --- Head(s) ---
        if head == 'Reconstruction':
            self.head = LinearReconstructionHead(output_dim=output_dim, num_keypoints=num_keypoints,
                                                 window_size=window_size, use_features=use_features,
                                                 num_features=num_features)
        elif head is None:
            self.head = None
        else:
            raise NotImplementedError(f"Head {head} not implemented.")

        # --- Optional HoA (self-supervised) ---
        action_feats = 0
        if hoa_from in ("keypoints", "both"):
            action_feats += num_keypoints * 2
        if use_features and hoa_from in ("features", "both"):
            action_feats += (num_features or 0)
        self.hoa_enable = hoa_enable and action_feats > 0
        self.hoa_bins = hoa_bins
        self.hoa_horizon = hoa_horizon
        self.hoa_from = hoa_from
        self.action_feats = action_feats
        self.hoa_head = HoAHead(output_dim, action_feats, num_bins=hoa_bins) if self.hoa_enable else None

        # --- Optional Contrastive Head ---
        self.contrastive_enable = contrastive_enable
        self.contrastive_head = ContrastiveHead(output_dim, contrastive_dim) if contrastive_enable else None

        # --- cache for absolute position building ---
        self.window_stride = window_stride
        self.window_size   = window_size

    # Utility to build absolute positions (global indices) for window tokens
    def _build_abs_positions(self, start_indices: torch.Tensor, num_windows: int, device: torch.device) -> torch.Tensor:
        """
        start_indices: (B,) long  -> start frame of the *first* window per item
        Returns: (B, W) absolute positions (we use window centers)
        """
        centers = start_indices.unsqueeze(1) \
                  + (torch.arange(num_windows, device=device).unsqueeze(0) * self.window_stride) \
                  + (self.window_size // 2)
        return centers

    def forward(
        self,
        keypoint_data: torch.Tensor,               # (B, T, K, 2)
        features: Optional[torch.Tensor] = None,   # (B, T, F)
        start_indices: Optional[torch.Tensor] = None,  # (B,) absolute start frame for the first window
        attention_mask: Optional[torch.Tensor] = None  # (B, W) 1 for valid, 0 for padded (if any)
    ) -> Dict[str, Optional[torch.Tensor]]:
        """
        Returns dict with:
          - 'recon_seq'  : (B, W, Wsize, K, 2)
          - 'recon_feat' : (B, W, Wsize, F) or None
          - 'hoa'        : (B, W, action_feats, bins) or None
          - 'embeddings' : (B, W, 42)  (ALBERT output)
          - 'abs_pos'    : (B, W) absolute positions used
        """
        # 1) Patching to tokens
        tokens = self.patching_layer(keypoint_data, features)   # (B, W, token_dim)
        tokens = self.pre_drop(self.pre_norm(tokens))

        # 2) Absolute positions (global)
        B, W, _ = tokens.shape
        if start_indices is None:
            abs_pos = torch.arange(W, device=tokens.device).unsqueeze(0).expand(B, -1)  # fallback
        else:
            abs_pos = self._build_abs_positions(start_indices.to(tokens.device), W, tokens.device)

        # 3) Optional time embeddings, normalize, project to 42
        if self.use_time_embed and self.time_embedding_layer is not None:
            tokens = self.time_embedding_layer(tokens, abs_pos)
        tokens = self.post_drop(self.post_norm(tokens))
        tokens_42 = self.pre_backbone_proj(tokens)              # (B, W, 42)

        # 4) Backbone (force attentions/hidden states + return_dict)
        if attention_mask is not None:
            attention_mask = attention_mask.to(dtype=torch.long, device=tokens_42.device)
        
        # Sequential stages
        all_hidden_states = []
        curr = tokens_42
        
        for i, stage in enumerate(self.backbone_stages):
            # We rely on the backbone model to set output_attentions=True etc.
            out = stage(
                curr,
                attention_mask=attention_mask,
            )
            curr = out.last_hidden_state
            if i == 0:
                all_hidden_states.extend(out.hidden_states)
            else:
                all_hidden_states.extend(out.hidden_states[1:])
                
        last = curr                   # (B, W, 42)

        # 5) Heads
        if self.head is not None:
            recon_seq, recon_feat = self.head(last)
        else:
            recon_seq, recon_feat = None, None

        hoa_pred = self.hoa_head(last) if self.hoa_head is not None else None
        contrastive_emb = self.contrastive_head(last) if self.contrastive_head is not None else None

        return {
            "recon_seq": recon_seq,
            "recon_feat": recon_feat,
            "hoa": hoa_pred,
            "contrastive": contrastive_emb,
            "embeddings": last,        # ALBERT embeddings (hidden_dim)
            "abs_pos": abs_pos,        # absolute positions used
            "all_hidden_states": tuple(all_hidden_states),
        }


class JointMouseFoundationModel(nn.Module):
    """
    Joint model containing two MouseFoundationModels (short-term and long-term).
    Concatenates their embeddings for reconstruction.
    """
    def __init__(
        self,
        # Shared args
        seq_len: int = 512,
        num_keypoints: int = 12,
        window_size: int = 5,
        window_stride: int = 1,
        token_dim: int = 128,
        output_dim: int = 42, # unused; joint dim is short_hidden_dim + long_hidden_dim
        use_features: bool = False,
        num_features: Optional[int] = None,
        # Short-term model args
        short_hidden_dim: int = 21,
        # Long-term model args
        long_hidden_dim: int = 21,
        contrastive_enable: bool = True,
        contrastive_dim: int = 32,
        # General args
        hoa_enable: bool = True,
        hoa_bins: int = 32,
        hoa_horizon: int = 30,
        hoa_from: str = "both",
        albert_layers: int = 12,
        albert_heads: int = 3,
    ):
        super().__init__()
        
        # Short-term model (no contrastive)
        self.model_short = MouseFoundationModel(
            seq_len=seq_len,
            num_keypoints=num_keypoints,
            window_size=window_size,
            window_stride=window_stride,
            hidden_dim=short_hidden_dim,
            output_dim=short_hidden_dim,
            token_dim=token_dim, # Use shared token_dim
            use_features=use_features,
            num_features=num_features,
            hoa_enable=hoa_enable,
            hoa_bins=hoa_bins,
            hoa_horizon=hoa_horizon,
            hoa_from=hoa_from,
            albert_layers=albert_layers,
            albert_heads=albert_heads,
            contrastive_enable=False, # No contrastive for short term
            head=None, # No reconstruction head
        )

        # Long-term model (with contrastive)
        self.model_long = MouseFoundationModel(
            seq_len=seq_len,
            num_keypoints=num_keypoints,
            window_size=window_size,
            window_stride=window_stride,
            hidden_dim=long_hidden_dim,
            output_dim=long_hidden_dim,
            token_dim=token_dim, # Use shared token_dim
            use_features=use_features,
            num_features=num_features,
            hoa_enable=hoa_enable,
            hoa_bins=hoa_bins,
            hoa_horizon=hoa_horizon,
            hoa_from=hoa_from,
            albert_layers=albert_layers,
            albert_heads=albert_heads,
            contrastive_enable=contrastive_enable,
            contrastive_dim=contrastive_dim,
            head=None, # No reconstruction head
        )

        # Joint HoA Head
        # Takes concatenated embeddings: short_hidden_dim + long_hidden_dim
        joint_dim = short_hidden_dim + long_hidden_dim
        
        action_feats = 0
        if hoa_from in ("keypoints", "both"):
            action_feats += num_keypoints * 2
        if use_features and hoa_from in ("features", "both"):
            action_feats += (num_features or 0)
            
        self.joint_hoa_head = HoAHead(joint_dim, action_feats, num_bins=hoa_bins)

    def forward(
        self,
        keypoint_data: torch.Tensor,
        features: Optional[torch.Tensor] = None,
        start_indices: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        # For sequence consistency loss (second view)
        keypoint_data_2: Optional[torch.Tensor] = None,
        features_2: Optional[torch.Tensor] = None,
        start_indices_2: Optional[torch.Tensor] = None,
        attention_mask_2: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        
        # Run Short Term Model
        out_short = self.model_short(
            keypoint_data, features, start_indices, attention_mask
        )
        
        # Run Long Term Model (View 1)
        out_long = self.model_long(
            keypoint_data, features, start_indices, attention_mask
        )

        # Concatenate embeddings for reconstruction
        emb_short = out_short["embeddings"] # (B, W, D_short)
        emb_long = out_long["embeddings"]   # (B, W, D_long)
        joint_emb = torch.cat([emb_short, emb_long], dim=-1) # (B, W, D_joint)

        # Joint HoA Reconstruction
        joint_hoa = self.joint_hoa_head(joint_emb)

        results = {
            "joint_hoa": joint_hoa,
            "hoa_short": out_short["hoa"],
            "hoa_long": out_long["hoa"],
            "contrastive_long": out_long["contrastive"],
            "embeddings_short": emb_short,
            "embeddings_long": emb_long,
            "abs_pos_long": out_long["abs_pos"],
            "joint_embeddings": joint_emb,
            "all_hidden_states_short": out_short["all_hidden_states"],
            "all_hidden_states_long": out_long["all_hidden_states"],
        }

        # If second view is provided (for sequence consistency loss)
        if keypoint_data_2 is not None:
            # Run Short Term Model on View 2
            out_short_2 = self.model_short(
                keypoint_data_2, features_2, start_indices_2, attention_mask_2
            )

            # Run Long Term Model on View 2
            out_long_2 = self.model_long(
                keypoint_data_2, features_2, start_indices_2, attention_mask_2
            )
            results["contrastive_long_2"] = out_long_2["contrastive"]
            results["embeddings_long_2"] = out_long_2["embeddings"]
            results["abs_pos_long_2"] = out_long_2["abs_pos"]
            results["embeddings_short_2"] = out_short_2["embeddings"]

        return results

