#!/usr/bin/env python3
"""Per-latent behavioural lift of the social encoder's latent codebook.

Reproduces the latent-specialisation table (Table 16, Appendix J.4). The
Perceiver's latents are read immediately after Encode (the latents'
cross-attention over the animals followed by LayerNorm), giving one vector per
latent per frame. For each latent m, the `--top-k` test frames (default 100)
where that latent's activation norm is largest are selected, and the lift of
each behaviour class c is

    lift(m, c) = P(c | top-k frames of m) / P(c)

so lift > 1 means the latent is most active on frames of that behaviour more
often than chance. Every test frame is scored exactly once (experiments/
common.py geometry). The output holds the lift and P(c | top-k) matrices per
corpus, the most-enriched class of each latent, and optionally a heatmap.

Example:
  python experiments/latent_lift.py \
      --ind-ckpt runs/mice/individual_encoder_epoch500.pt \
      --soc-ckpt runs/mice/social_encoder_epoch500.pt \
      --corpus calms21 data/calms21_train.json data/calms21_test.json \
      --corpus crim13  data/crim13_train.json  data/crim13_test.json \
      --out results/latent_lift.json --plot-dir results/latent_lift
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402


@torch.no_grad()
def latent_norms(smodel, chunks: np.ndarray, tok_idx, device, bs: int) -> np.ndarray:
    """Activation norm of every latent after Encode, at the scored test frames: (F, L)."""
    cap = {}
    h = smodel.social_encoder.encode_norm.register_forward_hook(
        lambda _m, _i, out: cap.__setitem__("lat", out))
    out = []
    try:
        for i in range(0, len(chunks), bs):
            b = torch.from_numpy(np.ascontiguousarray(chunks[i:i + bs])).float()
            b = torch.nan_to_num(b.permute(0, 2, 1, 3, 4).contiguous().to(device), nan=0.0)
            smodel(b)
            lat = cap["lat"]                                  # (B*W, L, D)
            B = b.shape[0]
            W = lat.shape[0] // B
            n = lat.norm(dim=-1).reshape(B, W, -1).cpu().numpy()
            for j in range(B):
                out.append(n[j, tok_idx[i + j]])
    finally:
        h.remove()
    return np.concatenate(out, 0)


def lift_matrix(norms: np.ndarray, y: np.ndarray, n_cls: int, top_k: int):
    prior = np.bincount(y, minlength=n_cls) / float(len(y))
    L = norms.shape[1]
    freq = np.zeros((L, n_cls))
    for m in range(L):
        top = np.argsort(-norms[:, m])[:top_k]
        freq[m] = np.bincount(y[top], minlength=n_cls) / float(len(top))
    return freq / np.maximum(prior, 1e-6), freq, prior


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_model_args(p)
    C.add_data_args(p)
    p.add_argument("--top-k", type=int, default=100)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--plot-dir", type=Path, default=None)
    p.set_defaults(n_train=1)
    a = p.parse_args()
    device = C.get_device(a.device)
    if a.soc_ckpt is None:
        raise SystemExit("--soc-ckpt is required")
    ind, smodel, cfg = C.load_mice(a.ind_ckpt, a.soc_ckpt, device, a.seq_len)
    if cfg["social_mode"] != "perceiver":
        raise SystemExit(f"social_mode={cfg['social_mode']} has no latent codebook")
    corpora = C.load_corpora(a, cfg["seq_len"])
    res = {"model": cfg, "top_k": a.top_k, "corpora": {}}
    for name, c in corpora.items():
        norms = latent_norms(smodel, c.val_chunks, c.val_tok, device, a.extract_bs)
        y = c.y_val
        scored = y != C.IGNORE
        norms, y = norms[scored], y[scored]
        lift, freq, prior = lift_matrix(norms, y, c.n_classes, a.top_k)
        best = lift.argmax(1)
        res["corpora"][name] = {
            "label_names": c.label_names, "n_frames": int(len(y)),
            "prior": prior.tolist(), "lift": lift.tolist(), "p_class_given_top": freq.tolist(),
            "most_enriched": [{"latent": m, "class": c.label_names[best[m]],
                               "lift": float(lift[m, best[m]]),
                               "p_class_given_top": float(freq[m, best[m]])}
                              for m in range(lift.shape[0])]}
        print(f"\n[{name}] {len(y)} test frames, top-{a.top_k} per latent")
        print(f"  {'latent':<8}{'class':<18}{'lift':>8}{'P(c|top)':>10}")
        for e in res["corpora"][name]["most_enriched"]:
            print(f"  L{e['latent'] + 1:<7}{e['class']:<18}{e['lift']:8.2f}"
                  f"{e['p_class_given_top']:10.2f}")
        if a.plot_dir is not None:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            from matplotlib.colors import TwoSlopeNorm
            fig, ax = plt.subplots(figsize=(1.0 * c.n_classes + 3, 0.3 * lift.shape[0] + 1.5))
            im = ax.imshow(lift, aspect="auto", cmap="RdBu_r",
                           norm=TwoSlopeNorm(vcenter=1.0, vmin=0.0, vmax=max(2.0, lift.max())))
            ax.set_xticks(range(c.n_classes))
            ax.set_xticklabels(c.label_names, rotation=45, ha="right")
            ax.set_yticks(range(lift.shape[0]))
            ax.set_yticklabels([f"L{m + 1}" for m in range(lift.shape[0])], fontsize=7)
            ax.set_title(f"{name}: lift = P(c | top-{a.top_k}) / P(c)")
            fig.colorbar(im, ax=ax, fraction=0.04)
            fig.tight_layout()
            a.plot_dir.mkdir(parents=True, exist_ok=True)
            fig.savefig(a.plot_dir / f"{name}_lift.png", dpi=150)
            plt.close(fig)
        C.save_json(res, a.out)


if __name__ == "__main__":
    main()
