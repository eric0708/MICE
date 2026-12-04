"""
Progressive Attention Multi-Scale Model

This model uses 3 separate transformer stages with progressive windowed attention:
- Stage 1 (layers 1-4): Local attention (small window) - independent weights
- Stage 2 (layers 5-8): Medium-range attention - independent weights
- Stage 3 (layers 9-12): Global attention (full sequence) - independent weights

Each stage has its own weights for maximum flexibility.
Within each stage, layers share weights (ALBERT-style).

Supervision:
- Reconstruction: Uses concatenated embeddings from end of each stage (layers 4, 8, 12)
- Global HoA: Only on the last layer
"""

from typing import Optional, Dict, List, Any, Tuple

import torch
import torch.nn as nn

from .model import (
    PatchingLayer,
    TimeEmbeddingLayer,
    HoAHead,
    ContrastiveHead,
)


class WindowedTransformerLayer(nn.Module):
    """
    A single transformer layer with support for windowed attention.
    Uses PyTorch's native MultiheadAttention with custom attention masks.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        ffn_dim: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, hidden_dim),
            nn.Dropout(dropout),
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, hidden_dim)
            attn_mask: (seq_len, seq_len) attention mask where True = masked (cannot attend)
            key_padding_mask: (batch, seq_len) where True = padded position
        """
        # Self-attention with pre-norm
        residual = x
        x = self.norm1(x)
        attn_out, _attn_w = self.self_attn(
            x, x, x,
            attn_mask=attn_mask,
            key_padding_mask=key_padding_mask,
            need_weights=getattr(self, "_capture_attn", False),
            average_attn_weights=True,
        )
        if getattr(self, "_capture_attn", False):
            # (B, L, S) averaged over heads. Stored rather than returned so the
            # capture is opt-in and costs nothing on the normal training path.
            self.last_attn = _attn_w.detach()
        x = residual + self.dropout(attn_out)

        # FFN with pre-norm
        residual = x
        x = self.norm2(x)
        x = residual + self.ffn(x)

        return x


class ProgressiveALBERTStage(nn.Module):
    """
    A single transformer stage with configurable windowed attention.
    Uses ALBERT-style weight sharing within the stage.

    Each stage has its own independent weights (no weight sharing between stages).
    Within a stage, all layers share the same transformer weights (ALBERT-style).

    Supports either:
    - A single attention_window applied to all layers
    - A list of per_layer_windows for gradually increasing attention
    """

    def __init__(
        self,
        hidden_dim: int = 42,
        num_layers: int = 4,
        num_heads: int = 6,
        attention_window: int = 32,  # Window size for this stage (used if per_layer_windows is None)
        per_layer_windows: Optional[List[int]] = None,  # Per-layer window sizes for linear schedule
        dropout: float = 0.1,
        causal: bool = False,  # Past-only attention (no future context at all)
    ):
        super().__init__()
        assert hidden_dim % num_heads == 0, "hidden_dim must be divisible by num_heads"

        self.causal = causal
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_heads = num_heads

        # Support per-layer window sizes for linear schedule
        if per_layer_windows is not None:
            assert len(per_layer_windows) == num_layers, \
                f"per_layer_windows length ({len(per_layer_windows)}) must match num_layers ({num_layers})"
            self.per_layer_windows = per_layer_windows
            self.attention_window = None  # Not used when per_layer_windows is set
        else:
            self.per_layer_windows = None
            self.attention_window = attention_window

        # Single shared layer (ALBERT-style weight sharing)
        self.shared_layer = WindowedTransformerLayer(
            hidden_dim=hidden_dim,
            num_heads=num_heads,
            ffn_dim=hidden_dim * 4,
            dropout=dropout,
        )

        # Final layer norm
        self.final_norm = nn.LayerNorm(hidden_dim)

    def _create_windowed_mask(
        self,
        seq_len: int,
        device: torch.device,
        window_size: int,
        causal: bool = False,
    ) -> Optional[torch.Tensor]:
        """
        Create windowed attention mask for PyTorch MultiheadAttention.

        Args:
            seq_len: Sequence length
            device: Device to create tensor on
            window_size: Attention window size for this layer

        Returns:
            mask: (seq_len, seq_len) boolean tensor where True = CANNOT attend (masked)
                  Returns None for full attention (window_size >= seq_len)
        """
        positions = torch.arange(seq_len, device=device)
        # rel[i, j] = j - i  (positive => key j is in the FUTURE of query i)
        rel = positions.unsqueeze(0) - positions.unsqueeze(1)

        if causal:
            # Past-only attention over 2*(window_size//2) tokens of history plus
            # self, i.e. the same number of attended tokens as the bidirectional
            # mask. Always returns a mask, even when the window exceeds seq_len.
            span = 2 * (window_size // 2)
            return (rel > 0) | (rel < -span)

        if window_size >= seq_len:
            # Full attention - no masking
            return None

        # True where distance > half_window (positions that should be masked)
        half_window = window_size // 2
        return rel.abs() > half_window

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        output_hidden_states: bool = True,
    ):
        """
        Forward pass with windowed attention.

        Args:
            hidden_states: (batch, seq_len, hidden_dim)
            attention_mask: Optional (batch, seq_len) padding mask with 1=valid, 0=pad
            output_hidden_states: Whether to return all hidden states

        Returns:
            Object-like namespace with last_hidden_state and hidden_states
        """
        batch_size, seq_len, _ = hidden_states.shape
        device = hidden_states.device

        # Convert padding mask to key_padding_mask format (True = padded)
        if attention_mask is not None:
            # attention_mask: (batch, seq_len) with 1=valid, 0=pad
            # key_padding_mask: (batch, seq_len) with True=pad, False=valid
            key_padding_mask = (attention_mask == 0)
        else:
            key_padding_mask = None

        # Collect hidden states
        all_hidden_states = [hidden_states] if output_hidden_states else []

        # Apply shared layer multiple times (ALBERT-style)
        # Each iteration may use a different attention window if per_layer_windows is set
        x = hidden_states
        # shared_layer is applied num_layers times and its last_attn keeps only
        # the latest call, so per-layer attention maps (when capture is enabled)
        # are accumulated here.
        self.last_attn_per_layer = []
        for layer_idx in range(self.num_layers):
            # Get window size for this layer
            if self.per_layer_windows is not None:
                window_size = self.per_layer_windows[layer_idx]
            else:
                window_size = self.attention_window

            # Create windowed attention mask for this layer
            attn_mask = self._create_windowed_mask(
                seq_len, device, window_size, causal=self.causal
            )

            x = self.shared_layer(x, attn_mask=attn_mask, key_padding_mask=key_padding_mask)
            if getattr(self.shared_layer, "_capture_attn", False):
                self.last_attn_per_layer.append(
                    getattr(self.shared_layer, "last_attn", None))
            if output_hidden_states:
                all_hidden_states.append(x)

        # Final layer norm
        x = self.final_norm(x)

        # Return in a format compatible with the rest of the code
        class OutputNamespace:
            pass

        outputs = OutputNamespace()
        outputs.last_hidden_state = x
        outputs.hidden_states = tuple(all_hidden_states) if output_hidden_states else None

        return outputs


def compute_linear_window_schedule(
    local_window: int,
    global_window: int,
    total_layers: int,
) -> List[int]:
    """
    Compute a linear window schedule from local to global across all layers.

    Args:
        local_window: Starting window size (smallest, most local)
        global_window: Ending window size (largest, most global)
        total_layers: Total number of layers

    Returns:
        List of window sizes, one per layer, linearly increasing
    """
    if total_layers == 1:
        return [global_window]

    window_schedule = []
    for layer_idx in range(total_layers):
        # Linear interpolation from local to global
        t = layer_idx / (total_layers - 1)  # t goes from 0 to 1
        window = int(local_window + t * (global_window - local_window))
        # Ensure odd window size for symmetric attention
        if window % 2 == 0:
            window += 1
        window_schedule.append(window)

    return window_schedule


class ProgressiveALBERTBackbone(nn.Module):
    """
    Multi-stage transformer backbone with progressive windowed attention.

    Uses 3 separate transformer stages, each with its own weights
    and attention window size. Within each stage, layers share weights
    (ALBERT-style weight sharing).

    Supports two window schedule modes:
    1. Per-stage windows (default): Each stage has a fixed window size
    2. Linear schedule: Window size increases linearly across all layers from local to global
    """

    def __init__(
        self,
        hidden_dim: int = 42,
        num_stages: int = 3,
        layers_per_stage: int = 4,
        num_heads: int = 6,
        stage_windows: Optional[List[int]] = None,  # Attention window for each stage
        linear_window_schedule: bool = False,  # If True, use linear schedule instead of per-stage
        local_window: int = 3,  # Starting window for linear schedule
        global_window: int = 32,  # Ending window for linear schedule
        causal: bool = False,  # Past-only attention in every stage
    ):
        super().__init__()

        self.causal = causal
        self.hidden_dim = hidden_dim
        self.num_stages = num_stages
        self.layers_per_stage = layers_per_stage
        self.linear_window_schedule = linear_window_schedule

        total_layers = num_stages * layers_per_stage

        if linear_window_schedule:
            # Compute linear window schedule across all layers
            full_schedule = compute_linear_window_schedule(
                local_window=local_window,
                global_window=global_window,
                total_layers=total_layers,
            )
            self.full_window_schedule = full_schedule
            # Split into per-stage schedules
            per_stage_schedules = [
                full_schedule[i * layers_per_stage : (i + 1) * layers_per_stage]
                for i in range(num_stages)
            ]
            self.stage_windows = None  # Not used in linear mode
            print(f"[ProgressiveALBERTBackbone] attention="
                  f"{'CAUSAL (past-only)' if causal else 'bidirectional'}")
            print(f"[ProgressiveALBERTBackbone] Using linear window schedule:")
            print(f"  Full schedule ({total_layers} layers): {full_schedule}")
            for i, schedule in enumerate(per_stage_schedules):
                print(f"  Stage {i+1}: {schedule}")
        else:
            # Default progressive window schedule: local → medium → global
            if stage_windows is None:
                stage_windows = [3, 11, 32]  # Local, medium, global

            assert len(stage_windows) == num_stages, \
                f"stage_windows length ({len(stage_windows)}) must match num_stages ({num_stages})"

            self.stage_windows = stage_windows
            self.full_window_schedule = None
            per_stage_schedules = None

        # Create independent ALBERT stages
        self.stages = nn.ModuleList()
        for i in range(num_stages):
            if linear_window_schedule:
                # Pass per-layer windows for this stage
                self.stages.append(
                    ProgressiveALBERTStage(
                        hidden_dim=hidden_dim,
                        num_layers=layers_per_stage,
                        num_heads=num_heads,
                        per_layer_windows=per_stage_schedules[i],
                        causal=causal,
                    )
                )
            else:
                # Use fixed window per stage
                self.stages.append(
                    ProgressiveALBERTStage(
                        hidden_dim=hidden_dim,
                        num_layers=layers_per_stage,
                        num_heads=num_heads,
                        attention_window=stage_windows[i],
                        causal=causal,
                    )
                )

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        output_hidden_states: bool = True,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, ...], List[torch.Tensor]]:
        """
        Forward pass through all stages.

        Args:
            hidden_states: (batch, seq_len, hidden_dim)
            attention_mask: Optional (batch, seq_len) with 1 for valid positions
            output_hidden_states: Whether to return all hidden states

        Returns:
            last_hidden_state: (batch, seq_len, hidden_dim)
            all_hidden_states: Tuple of all hidden states across all stages
            stage_outputs: List of final outputs from each stage (for concat)
        """
        all_hidden_states = (hidden_states,) if output_hidden_states else ()
        stage_outputs = []
        curr = hidden_states

        for i, stage in enumerate(self.stages):
            outputs = stage(
                curr,
                attention_mask=attention_mask,
                output_hidden_states=output_hidden_states,
            )
            curr = outputs.last_hidden_state

            # Collect hidden states
            if output_hidden_states:
                # Skip first hidden state of each stage (it's the input, already captured)
                if i == 0:
                    all_hidden_states = all_hidden_states + outputs.hidden_states[1:]
                else:
                    all_hidden_states = all_hidden_states + outputs.hidden_states[1:]

            # Store stage output (last hidden state of this stage)
            stage_outputs.append(curr)

        return curr, all_hidden_states, stage_outputs


class ConcatReconstructionHead(nn.Module):
    """
    Reconstruction head that takes concatenated embeddings from multiple stages.
    """

    def __init__(
        self,
        input_dim: int,  # Total dimension after concatenation (e.g., 42*3 = 126)
        num_keypoints: int,
        window_size: int,
        use_features: bool = False,
        num_features: Optional[int] = None,
        output_dim: Optional[int] = None,  # Override for HoA reconstruction
    ):
        super().__init__()
        self.input_dim = input_dim
        self.num_keypoints = num_keypoints
        self.window_size = window_size
        self.use_features = use_features
        self.num_features = num_features if use_features else 0
        self.output_dim = output_dim

        if self.output_dim is not None:
            # If output_dim is provided (e.g. for HoA), project to single flat vector per window
            self.proj = nn.Linear(input_dim, self.output_dim)
            self.feat_out = None
        else:
            # Default behavior: reconstruct keypoints (+ features)
            self.proj = nn.Linear(input_dim, window_size * num_keypoints * 2)

            if self.use_features and self.num_features > 0:
                self.feat_out = nn.Linear(input_dim, window_size * self.num_features)
            else:
                self.feat_out = None

    def forward(self, concat_embeddings: torch.Tensor):
        """
        Args:
            concat_embeddings: (B, W, concat_dim) - concatenated embeddings from stages

        Returns:
            seq: (B, W, window_size, num_keypoints, 2) OR (B, W, output_dim) if override used
            feat: (B, W, window_size, num_features) or None
        """
        B, W, D = concat_embeddings.shape
        x = concat_embeddings.view(B * W, D)

        if self.output_dim is not None:
            # Flat output for HoA
            out = self.proj(x).view(B, W, self.output_dim)
            return out, None

        seq = self.proj(x).view(B, W, self.window_size, self.num_keypoints, 2)

        if self.feat_out is not None:
            feat = self.feat_out(x).view(B, W, self.window_size, self.num_features)
        else:
            feat = None

        return seq, feat


class ProgressiveMultiScaleModel(nn.Module):
    """
    Multi-scale model with progressive attention using 3 independent ALBERT stages.

    Architecture:
    - 3 separate 4-layer ALBERT stages, each with independent weights
    - Stage 1: Local attention window (e.g., 3 frames)
    - Stage 2: Medium attention window (e.g., 11 frames)
    - Stage 3: Global attention (full sequence)
    - Reconstruction: Uses concatenated outputs from all 3 stages
    - Global HoA: Predicted from the last stage only

    This design provides:
    - Weight flexibility (each stage learns independently)
    - Multi-scale representations through attention constraints
    - No explicit multi-scale supervision needed
    """

    def __init__(
        self,
        seq_len: int,
        num_keypoints: int,
        window_size: int,
        window_stride: int,
        hidden_dim: int = 42,
        token_dim: int = 128,
        output_dim: Optional[int] = None,  # if set, reconstruction head outputs a flat vector of this size
        num_stages: int = 3,
        layers_per_stage: int = 4,
        albert_heads: int = 6,
        use_features: bool = False,
        num_features: Optional[int] = None,
        use_time_embed: bool = True,
        # Progressive attention settings
        stage_windows: Optional[List[int]] = None,  # [local, medium, global]
        linear_window_schedule: bool = False,  # If True, use linear schedule instead of per-stage
        local_window: int = 3,  # Starting window for linear schedule
        global_window: int = 32,  # Ending window for linear schedule
        # For backwards compatibility
        albert_layers: int = 12,  # Total layers (num_stages * layers_per_stage)
        window_schedule: Optional[List[int]] = None,  # Converted to stage_windows
        extract_layers: List[int] = [4, 8, 12],  # Which layers to extract (stage boundaries)
        # HoA settings
        hoa_enable: bool = True,
        hoa_bins: int = 32,
        hoa_from: str = "both",
        hoa_n_features: Optional[int] = None,  # Override action_feats for global HoA head
        # Contrastive settings
        contrastive_enable: bool = False,
        contrastive_dim: int = 32,
        # Patching settings
        kernel_size: Tuple[int, int] = (3, 4),
        stride: Tuple[int, int] = (1, 2),
        # Causal (past-only) attention. When True every stage masks out all
        # future tokens, so the embedding at window w depends on windows <= w
        # only. Parameter count is unchanged -- this alters masking, not weights.
        causal: bool = False,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_stages = num_stages
        self.layers_per_stage = layers_per_stage
        self.window_size = window_size
        self.window_stride = window_stride
        self.extract_layers = extract_layers

        # Handle backwards compatibility with window_schedule
        if stage_windows is None and window_schedule is not None:
            # Convert per-layer schedule to per-stage schedule (take first of each group)
            stage_windows = [
                window_schedule[i * layers_per_stage]
                for i in range(num_stages)
            ]
        elif stage_windows is None:
            # Default: local → medium → global
            stage_windows = [3, 11, 32]

        self.stage_windows = stage_windows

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

        # --- Time embedding ---
        self.use_time_embed = use_time_embed
        if self.use_time_embed:
            self.time_embedding_layer = TimeEmbeddingLayer(token_dim=token_dim)
        else:
            self.time_embedding_layer = None

        # --- Normalization layers ---
        self.pre_norm = nn.LayerNorm(token_dim)
        self.pre_drop = nn.Dropout(0.1)
        self.post_norm = nn.LayerNorm(token_dim)
        self.post_drop = nn.Dropout(0.1)

        # --- Projection to backbone hidden dim ---
        self.pre_backbone_proj = (
            nn.Identity() if token_dim == hidden_dim
            else nn.Linear(token_dim, hidden_dim)
        )

        # --- Progressive Attention Backbone (3 independent stages) ---
        self.linear_window_schedule = linear_window_schedule
        self.local_window = local_window
        self.global_window = global_window

        self.causal = causal
        self.backbone = ProgressiveALBERTBackbone(
            hidden_dim=hidden_dim,
            num_stages=num_stages,
            layers_per_stage=layers_per_stage,
            num_heads=albert_heads,
            stage_windows=stage_windows,
            linear_window_schedule=linear_window_schedule,
            local_window=local_window,
            global_window=global_window,
            causal=causal,
        )

        # --- Reconstruction Head (uses concatenated stage outputs) ---
        concat_dim = hidden_dim * num_stages
        self.reconstruction_head = ConcatReconstructionHead(
            input_dim=concat_dim,
            num_keypoints=num_keypoints,
            window_size=window_size,
            use_features=use_features,
            num_features=num_features,
            output_dim=output_dim,  # Pass output_dim here
        )

        # --- Global HoA Head (on last stage only) ---
        if hoa_n_features is not None:
            # Explicit override: use richer external feature vector (e.g. K*4+7)
            action_feats = hoa_n_features
        else:
            action_feats = 0
            if hoa_from in ("keypoints", "both"):
                action_feats += num_keypoints * 2
            if use_features and hoa_from in ("features", "both"):
                action_feats += (num_features or 0)

        self.hoa_enable = hoa_enable and action_feats > 0
        self.action_feats = action_feats
        self.hoa_bins = hoa_bins

        if self.hoa_enable:
            self.hoa_head = HoAHead(hidden_dim, action_feats, num_bins=hoa_bins)
        else:
            self.hoa_head = None

        # --- Optional Contrastive Head ---
        self.contrastive_enable = contrastive_enable
        if contrastive_enable:
            self.contrastive_head = ContrastiveHead(hidden_dim, contrastive_dim)
        else:
            self.contrastive_head = None

    def _build_abs_positions(
        self,
        start_indices: torch.Tensor,
        num_windows: int,
        device: torch.device
    ) -> torch.Tensor:
        """Build absolute positions for window tokens."""
        centers = (
            start_indices.unsqueeze(1)
            + (torch.arange(num_windows, device=device).unsqueeze(0) * self.window_stride)
            + (self.window_size // 2)
        )
        return centers

    def forward(
        self,
        keypoint_data: torch.Tensor,
        features: Optional[torch.Tensor] = None,
        start_indices: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        """
        Forward pass.

        Args:
            keypoint_data: (B, T, K, 2) - input keypoints
            features: (B, T, F) - optional additional features
            start_indices: (B,) - absolute start frame for each sequence
            attention_mask: (B, W) - 1 for valid, 0 for padding

        Returns:
            Dict with:
                - embeddings: (B, W, hidden_dim) - last stage embeddings
                - all_hidden_states: Tuple of all layer hidden states
                - stage_outputs: List of outputs from each stage
                - concat_embeddings: (B, W, hidden_dim * 3) - concatenated stage outputs
                - recon_seq: (B, W, window_size, K, 2)
                - recon_feat: (B, W, window_size, F) or None
                - hoa_global: (B, W, action_feats, bins) or None
                - abs_pos: (B, W) - absolute positions
        """
        # 1) Patching
        tokens = self.patching_layer(keypoint_data, features)
        tokens = self.pre_drop(self.pre_norm(tokens))

        # 2) Absolute positions
        B, W, _ = tokens.shape
        if start_indices is None:
            abs_pos = torch.arange(W, device=tokens.device).unsqueeze(0).expand(B, -1)
        else:
            abs_pos = self._build_abs_positions(
                start_indices.to(tokens.device), W, tokens.device
            )

        # 3) Time embeddings
        if self.use_time_embed and self.time_embedding_layer is not None:
            tokens = self.time_embedding_layer(tokens, abs_pos)
        tokens = self.post_drop(self.post_norm(tokens))
        tokens = self.pre_backbone_proj(tokens)

        # 4) Backbone with progressive attention (3 independent stages)
        if attention_mask is not None:
            attention_mask = attention_mask.to(dtype=torch.long, device=tokens.device)

        last, all_hidden_states, stage_outputs = self.backbone(
            tokens,
            attention_mask=attention_mask,
            output_hidden_states=True,
        )

        # 5) Concatenate stage outputs for reconstruction
        concat_embeddings = torch.cat(stage_outputs, dim=-1)  # (B, W, hidden_dim * 3)

        # 6) Reconstruction from concatenated embeddings
        recon_seq, recon_feat = self.reconstruction_head(concat_embeddings)

        # 7) Global HoA from last stage only
        hoa_global = self.hoa_head(last) if self.hoa_head is not None else None

        # 8) Optional contrastive
        contrastive_emb = (
            self.contrastive_head(last) if self.contrastive_head is not None else None
        )

        return {
            "embeddings": last,
            "all_hidden_states": all_hidden_states,
            "stage_outputs": stage_outputs,
            "concat_embeddings": concat_embeddings,
            "extracted_embeddings": {
                f"stage_{i+1}": stage_outputs[i] for i in range(len(stage_outputs))
            },
            "recon_seq": recon_seq,
            "recon_feat": recon_feat,
            "hoa_global": hoa_global,
            "contrastive": contrastive_emb,
            "abs_pos": abs_pos,
        }
