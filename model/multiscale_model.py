import torch
import torch.nn as nn
from typing import Optional, Dict, List, Any
from .model import MouseFoundationModel, HoAHead

class MultiScaleMouseFoundationModel(MouseFoundationModel):
    """
    MouseFoundationModel with multiple HoA heads attached to different layers
    of the backbone, predicting HoA with different horizons.
    """
    def __init__(
        self,
        hoa_horizons: List[int],
        hoa_layers: List[int],
        hoa_directions: List[str],
        **kwargs
    ):
        # Disable the parent's single HoA head; the parent still computes
        # self.action_feats regardless of hoa_enable.
        super().__init__(**kwargs, hoa_enable=False)
        
        self.hoa_horizons = hoa_horizons
        self.hoa_layers = hoa_layers
        self.hoa_directions = hoa_directions
        
        assert len(hoa_horizons) == len(hoa_layers) == len(hoa_directions), \
            "hoa_horizons, hoa_layers, and hoa_directions must have the same length"

        # One HoA head per (horizon, layer, direction) triple.
        self.hoa_heads = nn.ModuleList()
        hidden_dim = kwargs.get('hidden_dim', 42)
        hoa_bins = kwargs.get('hoa_bins', 32)
        
        for _ in range(len(hoa_horizons)):
            self.hoa_heads.append(
                HoAHead(hidden_dim, self.action_feats, num_bins=hoa_bins)
            )

    def forward(
        self,
        keypoint_data: torch.Tensor,
        features: Optional[torch.Tensor] = None,
        start_indices: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs
    ) -> Dict[str, Any]:
        
        # 1) Patching to tokens
        tokens = self.patching_layer(keypoint_data, features)
        tokens = self.pre_drop(self.pre_norm(tokens))

        # 2) Absolute positions
        B, W, _ = tokens.shape
        if start_indices is None:
            abs_pos = torch.arange(W, device=tokens.device).unsqueeze(0).expand(B, -1)
        else:
            abs_pos = self._build_abs_positions(start_indices.to(tokens.device), W, tokens.device)

        # 3) Time embeddings
        if self.use_time_embed and self.time_embedding_layer is not None:
            tokens = self.time_embedding_layer(tokens, abs_pos)
        tokens = self.post_drop(self.post_norm(tokens))
        tokens_42 = self.pre_backbone_proj(tokens)

        # 4) Backbone
        if attention_mask is not None:
            attention_mask = attention_mask.to(dtype=torch.long, device=tokens_42.device)
            
        all_hidden_states = []
        curr = tokens_42
        
        for i, stage in enumerate(self.backbone_stages):
            out = stage(
                curr,
                attention_mask=attention_mask,
                output_hidden_states=True
            )
            curr = out.last_hidden_state
            if i == 0:
                all_hidden_states.extend(out.hidden_states)
            else:
                all_hidden_states.extend(out.hidden_states[1:])
        
        last = curr

        # 5) Heads
        # Reconstruction Head (from parent)
        if self.head is not None:
             recon_seq, recon_feat = self.head(last)
        else:
             recon_seq, recon_feat = None, None

        results = {
            "embeddings": last,
            "abs_pos": abs_pos,
            "all_hidden_states": tuple(all_hidden_states),
            "recon_seq": recon_seq,
            "recon_feat": recon_feat
        }
        
        # Run each HoA head on its corresponding layer
        hoa_preds = {}
        for i, (layer_idx, horizon, direction) in enumerate(zip(self.hoa_layers, self.hoa_horizons, self.hoa_directions)):
            # layer_idx indexes all_hidden_states (0 = embeddings); -1 selects the last layer.
            if layer_idx == -1:
                feat = last
            else:
                # Clamp to valid range
                idx = min(layer_idx, len(all_hidden_states) - 1)
                feat = all_hidden_states[idx]
            
            head_out = self.hoa_heads[i](feat)
            key = f"hoa_{direction}_{horizon}"
            hoa_preds[key] = head_out
            
        results["hoa_preds"] = hoa_preds
        
        # Optional Contrastive Head (on last layer)
        if self.contrastive_head is not None:
            results["contrastive"] = self.contrastive_head(last)
            
        return results
