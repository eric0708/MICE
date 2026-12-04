import os
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd


def map_indices_to_files(indices, file_sequence_list):
    grouped_sequences = [[] for _ in range(len(file_sequence_list))]
    cumulative = 0
    for file_idx, sequences in enumerate(file_sequence_list):
        for seq_idx in range(len(sequences)):
            global_idx = cumulative + seq_idx
            if global_idx in indices:
                grouped_sequences[file_idx].append(sequences[seq_idx])
        cumulative += len(sequences)
    return grouped_sequences


def transform_to_windows(keypoint_data: torch.Tensor, window_size: int, window_stride: int, pad_mode: str = 'replicate') -> torch.Tensor:
    """
    Slice along time WITH padding to ensure output length matches input length.
    Each output window is centered on the corresponding input frame.

    Input : (B, T, ...)
    Output: (B, T, window_size, ...) when stride=1
            (B, num_windows, window_size, ...) when stride>1

    Args:
        keypoint_data: Input tensor of shape (B, T, ...)
        window_size: Size of each window
        window_stride: Stride between windows (use 1 for frame-level output)
        pad_mode: Padding mode ('replicate', 'reflect', 'constant')

    With stride=1 and padding, num_windows = T (one window centered on each frame)
    """
    B, T = keypoint_data.shape[0], keypoint_data.shape[1]
    shape_rest = keypoint_data.shape[2:]

    if T == 0:
        return keypoint_data.new_zeros((B, 0, window_size, *shape_rest))

    # Calculate padding for centered windows
    # For window_size=5: pad_left=2, pad_right=2 (window centered on each frame)
    pad_left = (window_size - 1) // 2
    pad_right = window_size - 1 - pad_left

    # Reshape for F.pad: need to pad the time dimension (dim 1)
    # F.pad pads from last dim backwards, so we need to handle this carefully
    # For (B, T, ...), we want to pad T dimension

    # Flatten all dimensions after T for padding
    if len(shape_rest) > 0:
        data_flat = keypoint_data.view(B, T, -1)  # (B, T, D)
    else:
        data_flat = keypoint_data.unsqueeze(-1)  # (B, T, 1)

    # Transpose to (B, D, T) for F.pad (pads last dimensions)
    data_transposed = data_flat.transpose(1, 2)  # (B, D, T)

    # Pad along time dimension (now the last dim)
    # F.pad format: (left, right) for last dim
    if pad_mode == 'constant':
        data_padded = F.pad(data_transposed, (pad_left, pad_right), mode='constant', value=0)
    else:
        data_padded = F.pad(data_transposed, (pad_left, pad_right), mode=pad_mode)

    # Transpose back to (B, T_padded, D)
    data_padded = data_padded.transpose(1, 2)  # (B, T + pad_left + pad_right, D)
    T_padded = data_padded.shape[1]

    # Now create windows - with padding, we can create T windows (one per original frame)
    # Window i is centered on original frame i, which is now at position i + pad_left in padded data
    num_windows = (T_padded - window_size) // window_stride + 1

    # For stride=1, num_windows should equal T
    starts = range(0, T_padded - window_size + 1, window_stride)
    windows = [data_padded[:, s:s + window_size] for s in starts]
    windowed = torch.stack(windows, dim=1)  # (B, num_windows, window_size, D)

    # Reshape back to original shape
    if len(shape_rest) > 0:
        windowed = windowed.view(B, windowed.shape[1], window_size, *shape_rest)
    else:
        windowed = windowed.squeeze(-1)

    return windowed



def emd2_loss(pred_hist: torch.Tensor, tgt_hist: torch.Tensor):
    pred_cdf = torch.cumsum(pred_hist, dim=-1)
    tgt_cdf = torch.cumsum(tgt_hist, dim=-1)
    diff = pred_cdf - tgt_cdf
    return (diff * diff).sum(dim=-1).mean()


class HoALoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, pred_hist, tgt_hist):
        return emd2_loss(pred_hist, tgt_hist)


def compute_actions_from_seq(seq_xy: torch.Tensor):
    dxy = seq_xy[:, 1:] - seq_xy[:, :-1]
    dxy = torch.cat([dxy, torch.zeros_like(dxy[:, :1])], dim=1)
    return dxy.view(seq_xy.shape[0], seq_xy.shape[1], -1)


@torch.no_grad()
def get_hoa_kernel(L: int, direction: str, device: torch.device, dtype: torch.dtype):
    """
    Constructs a 1D convolution kernel for HoA summation.
    Kernel size is 2*L + 1.
    """
    kernel_size = 2 * L + 1
    kernel = torch.zeros(kernel_size, device=device, dtype=dtype)
    # Indices: 0 to 2L. Center is L.
    # Past: 0 to L-1. Future: L+1 to 2L.
    if direction == 'centered':
        kernel[:L] = 1
        kernel[L+1:] = 1
    elif direction == 'future':
        kernel[L+1:] = 1
    elif direction == 'past':
        kernel[:L] = 1
    elif direction == 'global':
        # Global kernel: covers the entire window (past + future)
        # We set it to all ones.
        kernel[:] = 1
    else:
        raise ValueError("direction must be 'future', 'past', 'centered', or 'global'")
    
    return kernel.view(1, 1, -1)

@torch.no_grad()
def build_hoa_targets_conv(one_hot_actions: torch.Tensor, L: int, direction: str = 'future'):
    """
    Convolution-based HoA target generation.
    one_hot_actions: (B, T, N, K)
    returns: (B, T, N, K) normalized histograms
    """
    B, T, N, K = one_hot_actions.shape
    device = one_hot_actions.device
    dtype = one_hot_actions.dtype
    
    # Reshape for Conv1d: (B, N*K, T)
    # Permute (B, T, N, K) -> (B, N, K, T) -> (B, N*K, T)
    x = one_hot_actions.permute(0, 2, 3, 1).reshape(B, N*K, T)
    
    # Get kernel
    kernel = get_hoa_kernel(L, direction, device, dtype) # (1, 1, 2L+1)
    # Expand kernel for groups=N*K
    weight = kernel.repeat(N*K, 1, 1) # (N*K, 1, 2L+1)
    
    # Apply convolution with padding=L (same padding)
    # Output shape: (B, N*K, T)
    y = F.conv1d(x, weight, padding=L, groups=N*K)
    
    # Reshape back: (B, N*K, T) -> (B, N, K, T) -> (B, T, N, K)
    y = y.reshape(B, N, K, T).permute(0, 3, 1, 2)
    
    # Normalize
    denom = y.sum(dim=-1, keepdim=True).clamp_min_(1e-8)
    return y / denom

@torch.no_grad()
def build_hoa_targets(actions: torch.Tensor, L: int, K: int, vmin: float, vmax: float, direction: str = 'future'):
    """
    Bucketize actions into K bins over [vmin, vmax] and build HoA targets
    with build_hoa_targets_conv.
    """
    device = actions.device
    dtype = actions.dtype
    
    # Bucketize
    edges = torch.linspace(vmin, vmax, steps=K + 1, device=device, dtype=dtype)
    bins = torch.bucketize(actions, edges) - 1
    bins = bins.clamp_(0, K - 1)
    
    # One-hot: (B, T, N, K)
    one_hot = F.one_hot(bins.long(), num_classes=K).to(dtype)
    
    return build_hoa_targets_conv(one_hot, L, direction)

def build_multiscale_hoa_targets(actions: torch.Tensor,
                                 horizons: list,
                                 bins: int,
                                 vmin: float,
                                 vmax: float,
                                 directions: list = ['future']):
    """
    Optimized multiscale target generation using convolution and shared one-hot encoding.
    """
    targets = {}
    device = actions.device
    dtype = actions.dtype
    
    # 1. Pre-compute one-hot encoding once
    # Assuming bins is int (same for all scales)
    K = bins if isinstance(bins, int) else bins[0]
    
    edges = torch.linspace(vmin, vmax, steps=K + 1, device=device, dtype=dtype)
    bins_idx = torch.bucketize(actions, edges) - 1
    bins_idx = bins_idx.clamp_(0, K - 1)
    
    one_hot = F.one_hot(bins_idx.long(), num_classes=K).to(dtype) # (B, T, N, K)
    
    # 2. Compute targets for each scale using convolution
    for horizon in horizons:
        for direction in directions:
            key = f"{direction}_{horizon}"
            targets[key] = build_hoa_targets_conv(one_hot, L=horizon, direction=direction)
        
    return targets


def compute_multiscale_hoa_loss(pred_dict: dict,
                                target_dict: dict,
                                hoa_loss_fn,
                                loss_weights: dict = None):
    total_loss = 0.0
    loss_breakdown = {}

    for key in target_dict.keys():
        if key not in pred_dict:
            continue

        pred = pred_dict[key]
        target = target_dict[key]
        weight = 1.0 if loss_weights is None else loss_weights.get(key, 1.0)
        loss = hoa_loss_fn(pred, target)
        weighted_loss = weight * loss
        total_loss += weighted_loss
        loss_breakdown[key] = loss.item()

    loss_breakdown['total'] = total_loss.item() if isinstance(total_loss, torch.Tensor) else total_loss
    return total_loss, loss_breakdown


def create_multiscale_hoa_masks(seq_length: int,
                                horizons: list,
                                directions: list,
                                device: torch.device):
    masks = {}
    t_indices = torch.arange(seq_length, device=device)

    for horizon in horizons:
        for direction in directions:
            key = f"{direction}_{horizon}"
            if direction == 'future':
                valid = t_indices < (seq_length - horizon)
            elif direction == 'past':
                valid = t_indices >= horizon
            elif direction == 'global':
                # For global, all frames are valid predictors of the global histogram
                valid = torch.ones_like(t_indices, dtype=torch.bool)
            else:
                # centered or others
                valid = (t_indices >= horizon) & (t_indices < (seq_length - horizon))
            masks[key] = valid.view(1, seq_length, 1, 1).float()

    return masks


def plot_losses(losses_dict, title='Loss Curves', xlabel='Epochs', ylabel='Loss', save_path=None):
    plt.figure(figsize=(10, 5))
    for label, losses in losses_dict.items():
        plt.plot(range(1, len(losses) + 1), losses, label=label)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(True)

    if save_path:
        dir_path = os.path.dirname(save_path)
        if dir_path and not os.path.exists(dir_path):
            os.makedirs(dir_path)
            print(f"Created directory: {dir_path}")
        plt.savefig(save_path)
        print(f"Plot saved at {save_path}")
    plt.show()


def save_model(model, save_dir, epoch, mask_probability):
    os.makedirs(save_dir, exist_ok=True)
    model_save_path = os.path.join(save_dir,
                                   f"mouse_foundation_model_epoch_{epoch}_unmask_main_joint_contrastive_hoa_supervise_linear_features_mixed_mask_{int(mask_probability * 100)}.pth")
    torch.save(model.module.state_dict() if hasattr(model, 'module') else model.state_dict(), model_save_path)
    print(f"Model saved to {model_save_path}")

def format_prediction_string(intervals, video_id):
    """Helper to format intervals for debug printing"""
    output = []
    # Sort by start_frame
    sorted_ints = sorted(intervals, key=lambda x: x['start_frame'])
    for i in sorted_ints:
        # e.g. "Mouse1->Mouse2: Attack (100-150)"
        line = f"  {i['agent_id']}->{i['target_id']}: {i['action']} ({i['start_frame']}-{i['stop_frame']})"
        output.append(line)
    return "\n".join(output)

def predictions_to_intervals(pred_logits_dict, mouse_ids, video_id, global_start_frame, time_indices=None, threshold=0.5):
    """
    Converts dictionary of logits to list of intervals.
    pred_logits_dict:
        - key 'action': (M, T) for single
        - key 'action': (M, M, T) for pair
    """
    intervals = []
    
    # Process each action independently (Multi-Label)
    for action, logits in pred_logits_dict.items():
        # Determine if single or pair based on dimensions
        dims = logits.ndim
        
        # Helper to process a single time series
        def process_series(prob_seq, agent_id, target_id=None):
            # prob_seq: (T,) logits; frames with sigmoid > threshold are active.
            # time_indices, if given, maps local index -> window index.
            
            # Convert to numpy
            probs = torch.sigmoid(prob_seq).detach().cpu().numpy()
            is_active = (probs > threshold).astype(int)
            
            # RLE
            # Pad
            trace = np.concatenate(([-1], is_active, [-1]))
            changes = np.where(trace[1:] != trace[:-1])[0]
            
            for k in range(0, len(changes)-1, 2):
                # trace starts at -1 (idx 0 corresponds to original -1)
                # trace[changes[k]+1] is the value of the segment starting at changes[k]
                seg_val = trace[changes[k] + 1]
                if seg_val == 1:
                    start_local = changes[k]
                    end_local = changes[k+1] # Exclusive
                    
                    # Map to global
                    if time_indices is not None:
                        # Map the first and last active frame through time_indices.
                        try:
                            s_idx = time_indices[start_local].item()
                            e_idx = time_indices[end_local-1].item() + 1
                        except:
                            s_idx = start_local
                            e_idx = end_local
                    else:
                        s_idx = start_local
                        e_idx = end_local
                        
                    # Target ID handling:
                    # If target_id is None (Single Action), MABe expects 'self' in the key string.
                    final_target = target_id if target_id else 'self'
                        
                    intervals.append({
                        'video_id': video_id,
                        'agent_id': agent_id,
                        'target_id': final_target, 
                        'action': action,
                        'start_frame': global_start_frame + int(s_idx),
                        'stop_frame': global_start_frame + int(e_idx)
                    })

        if dims == 2: # (M, T) - Single
            num_mice = logits.shape[0]
            for i in range(num_mice):
                process_series(logits[i], mouse_ids[i], target_id=None)
                
        elif dims == 3: # (M, M, T) - Pair
            num_mice = logits.shape[0]
            for i in range(num_mice):
                for j in range(num_mice):
                    if i == j: continue
                    process_series(logits[i, j], mouse_ids[i], target_id=mouse_ids[j])
                    
    return intervals

def dense_targets_per_action(annotations, mouse_map, seq_len, single_actions, pair_actions, device):
    """
    Generates dictionary of dense targets.
    targets['action_name'] -> (M, T) or (M, M, T)
    """
    num_mice = len(mouse_map)
    targets = {}
    
    # Initialize zero tensors
    for act in single_actions:
        targets[act] = torch.zeros((num_mice, seq_len), device=device)
    for act in pair_actions:
        targets[act] = torch.zeros((num_mice, seq_len), device=device)
    
    # Pair actions are (M, M, T)
    for act in pair_actions:
        targets[act] = torch.zeros((num_mice, num_mice, seq_len), device=device)

    for anno in annotations:
        action = anno['action']
        if isinstance(action, str):
             action = action.strip().strip("'").strip('"')
             
        agent = anno['agent_id']
        target = anno['target_id']
        
        if agent not in mouse_map: continue
        a_idx = mouse_map[agent]
        
        start = int(anno['start_frame'])
        stop = int(anno['stop_frame'])
        start = max(0, start)
        stop = min(seq_len, stop)
        if start >= stop: continue

        if action in single_actions:
            # Single actions apply to agent
            targets[action][a_idx, start:stop] = 1.0
            
        elif action in pair_actions:
            if target not in mouse_map: continue
            t_idx = mouse_map[target]
            targets[action][a_idx, t_idx, start:stop] = 1.0
            
    return targets