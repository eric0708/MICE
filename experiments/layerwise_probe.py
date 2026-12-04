#!/usr/bin/env python3
"""Layer-wise probing of MICE at every depth point.

Reproduces the layer-wise figure (Figure 4, Appendix H). MICE is probed at
num_stages * layers_per_stage points inside the individual encoder (12 for the
paper model: the output of every ALBERT layer iteration) and at
2 + num_social_layers points inside the social encoder (4 for the paper model):

  Encode      after the latents' cross-attention over the animals + LayerNorm
  Process k   after the k-th latent self-attention layer
  Decode out  after the temporal attention across tokens

Each social point is read out through the social encoder's Decode
cross-attention with its residual connection, i.e. the per-animal output the
encoder would produce if it were truncated at that point. Embeddings are per
frame and concatenated over animals; each depth point gets its own probe
(experiments/common.py), and per-class F1 is reported for every class so that
individual behaviours (e.g. CalMS21 investigation / attack / mount) can be
plotted against depth. The x-axis of the figure is depth as a percentage of
the total number of probe points.

Example:
  python experiments/layerwise_probe.py \
      --ind-ckpt runs/mice/individual_encoder_epoch500.pt \
      --soc-ckpt runs/mice/social_encoder_epoch500.pt \
      --corpus calms21 data/calms21_train.json data/calms21_test.json \
      --n-train 5000 --out results/layerwise.json --plot results/layerwise.png \
      --plot-classes investigation attack mount
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from model.social_encoder import _causal_time_mask  # noqa: E402


def depth_names(cfg: dict, smodel) -> List[str]:
    names = []
    for s in range(int(cfg["num_stages"])):
        for l in range(int(cfg["layers_per_stage"])):
            names.append(f"ind_stage{s + 1}_layer{l + 1}")
    if smodel is not None:
        names.append("soc_encode")
        for k in range(len(smodel.social_encoder.latent_self_attn_layers)):
            names.append(f"soc_process{k + 1}")
        names.append("soc_decode_out")
    return names


@torch.no_grad()
def perceiver_intermediates(enc, x_proj: torch.Tensor) -> List[torch.Tensor]:
    """Decoded per-animal output after each Perceiver sub-stage.

    x_proj (B, N, W, D) -> list of (B, N, W, D): [encode, process_1..L, temporal].
    """
    B, N, W, D = x_proj.shape
    x_bw = x_proj.permute(0, 2, 1, 3).reshape(B * W, N, D)
    lat = enc.latent_queries.unsqueeze(0).expand(B * W, -1, -1)

    def decode(l):
        out, _ = enc.decode_cross_attn(query=x_bw, key=l, value=l)
        return enc.decode_norm(x_bw + out).reshape(B, W, N, D).permute(0, 2, 1, 3)

    res = []
    e, _ = enc.encode_cross_attn(query=lat, key=x_bw, value=x_bw)
    lat = enc.encode_norm(lat + e)
    res.append(decode(lat))
    for layer in enc.latent_self_attn_layers:
        lat = layer(lat)
        res.append(decode(lat))
    L = enc.num_latents
    lb = lat.reshape(B, W, L, D).permute(0, 2, 1, 3).reshape(B * L, W, D)
    mask = _causal_time_mask(W, lb.device) if enc.causal else None
    lb = enc.temporal_attn(lb, src_mask=mask)
    lat = lb.reshape(B, L, W, D).permute(0, 2, 1, 3).reshape(B * W, L, D)
    res.append(decode(lat))
    return res


@torch.no_grad()
def extract_depth(ind, smodel, chunks: np.ndarray, depth: int, n_ind: int, device,
                  bs: int) -> np.ndarray:
    """(C, T, A, K, 2) -> (C, W, A*D) embedding at one depth point."""
    out = []
    for i in range(0, len(chunks), bs):
        b = torch.from_numpy(np.ascontiguousarray(chunks[i:i + bs])).float()
        b = torch.nan_to_num(b.permute(0, 2, 1, 3, 4).contiguous().to(device), nan=0.0)
        B, A = b.shape[:2]
        if depth < n_ind:
            hs = [ind(b[:, a])["all_hidden_states"][depth + 1] for a in range(A)]
            h = torch.stack(hs, 1)                                   # (B, A, W, D)
        else:
            if smodel.social_mode != "perceiver":
                raise SystemExit("social depth points are defined for the Perceiver encoder")
            ind_emb = smodel.encode_individual(b)                    # (B, A, W, D)
            W = ind_emb.shape[2]
            centres = (torch.arange(W, device=device) * smodel.window_stride
                       + smodel.window_size // 2).clamp(0, b.shape[2] - 1)
            kc = b[:, :, centres].reshape(B, A, W, -1)
            x = torch.cat([ind_emb, kc], -1) if smodel.fuse_keypoints else ind_emb
            x_proj = smodel.input_proj(x)
            h = perceiver_intermediates(smodel.social_encoder, x_proj)[depth - n_ind]
        Bn, An, W, D = h.shape
        out.append(h.permute(0, 2, 1, 3).reshape(Bn, W, An * D).float().cpu().numpy())
    return np.concatenate(out, 0)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_model_args(p)
    C.add_data_args(p)
    C.add_probe_args(p)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--plot", type=Path, default=None)
    p.add_argument("--plot-classes", nargs="+", default=None,
                   help="class names to plot (default: all)")
    p.set_defaults(n_train=5000)
    a = p.parse_args()
    device = C.get_device(a.device)

    ind, smodel, cfg = C.load_mice(a.ind_ckpt, a.soc_ckpt, device, a.seq_len)
    corpora = C.load_corpora(a, cfg["seq_len"])
    names = depth_names(cfg, smodel)
    n_ind = int(cfg["total_layers"])
    if smodel is not None:
        # the last social depth point must reproduce the social encoder's own output
        c0 = next(iter(corpora.values()))
        x = c0.val_chunks[:4]
        ref = C.encode(ind, smodel, x, device, 4, ("soc",))["soc"]           # (B, A, W, D)
        ref = ref.transpose(0, 2, 1, 3).reshape(len(x), ref.shape[2], -1)
        got = extract_depth(ind, smodel, x, len(names) - 1, n_ind, device, 4)
        if not np.allclose(ref, got, atol=1e-4):
            raise RuntimeError("social depth-point readout does not match the encoder output")
    res = {"model": cfg, "depth_points": names, "seeds": a.seeds, "corpora": {}}
    for cname, c in corpora.items():
        print(f"\n=== {cname} ===", flush=True)
        ent = {**c.summary(), "depth": {}}
        for d, dn in enumerate(names):
            Xtr = C.train_tokens(extract_depth(ind, smodel, c.train_chunks, d, n_ind, device,
                                               a.extract_bs))
            Xte = C.val_tokens(extract_depth(ind, smodel, c.val_chunks, d, n_ind, device,
                                             a.extract_bs), c.val_tok)
            runs = [C.mlp_probe(Xtr, c.y_train, Xte, c.y_val, c.n_classes, device,
                                epochs=a.probe_epochs, seed=s, groups=c.train_groups,
                                n_groups=c.n_train_recordings, patience=a.probe_patience,
                                batch_size=a.probe_batch_size, lr=a.probe_lr)
                    for s in a.seeds]
            pc = np.array([r["per_class"] for r in runs])
            ent["depth"][dn] = {
                "index": d + 1, "depth_pct": 100.0 * (d + 1) / len(names),
                **C.mean_sd([r["macro_f1"] for r in runs]),
                "per_class": {cl: C.mean_sd(pc[:, k].tolist())
                              for k, cl in enumerate(c.label_names)}}
            print(f"  {d + 1:2d} {dn:<22} macro-F1 {ent['depth'][dn]['mean']:6.2f}  " +
                  "  ".join(f"{cl} {pc[:, k].mean():5.1f}" for k, cl in enumerate(c.label_names)),
                  flush=True)
        res["corpora"][cname] = ent
        C.save_json(res, a.out)

    if a.plot is not None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        cn = list(res["corpora"])
        fig, axes = plt.subplots(1, len(cn), figsize=(5 * len(cn), 3.5), squeeze=False)
        for ax, n in zip(axes[0], cn):
            e = res["corpora"][n]
            x = [e["depth"][d]["depth_pct"] for d in names]
            classes = a.plot_classes or e["label_names"]
            for cl in classes:
                if cl not in e["label_names"]:
                    continue
                ax.plot(x, [e["depth"][d]["per_class"][cl]["mean"] for d in names], "o-",
                        ms=3, label=cl)
            if smodel is not None:
                ax.axvline(100.0 * n_ind / len(names), color="grey", ls="--", lw=0.8)
            ax.set_xlabel("probe depth (% of encoder depth)")
            ax.set_ylabel("F1 (%)")
            ax.set_title(n)
            ax.legend(fontsize=8)
        fig.tight_layout()
        a.plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(a.plot, dpi=150)
        print(f"[out] wrote {a.plot}")


if __name__ == "__main__":
    main()
