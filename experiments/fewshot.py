#!/usr/bin/env python3
"""Label efficiency: probe macro-F1 at reduced fractions of the training labels.

Reproduces the few-shot figure (Figure 3): the frozen MICE encoder feeds the
same probe as experiments/linear_probe.py, retrained on a class-stratified
subsample of the training frames at each labelled fraction (default
1, 5, 10, 25, 50, 100 %), for several seeds, and scored on the full test set.
The paper runs this on CalMS21 and CRIM13 with the `ind+soc_cat` readout.

Each seed draws its own subsample (at least one frame per class is kept) and
initialises its own probe. Embeddings are extracted once per corpus.

Example:
  python experiments/fewshot.py \
      --ind-ckpt runs/mice/individual_encoder_epoch500.pt \
      --soc-ckpt runs/mice/social_encoder_epoch500.pt \
      --corpus calms21 data/calms21_train.json data/calms21_test.json \
      --corpus crim13  data/crim13_train.json  data/crim13_test.json \
      --out results/fewshot.json --plot results/fewshot.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402


def stratified_subsample(y: np.ndarray, frac: float, seed: int) -> np.ndarray:
    """Indices of a class-stratified `frac` subsample of the scored frames of `y`
    (>= 1 per class); frames labelled IGNORE are never drawn."""
    if frac >= 1.0:
        return np.flatnonzero(y != C.IGNORE)
    rng = np.random.default_rng(seed)
    keep = []
    for c in np.unique(y[y != C.IGNORE]):
        idx = np.flatnonzero(y == c)
        n = max(1, int(round(len(idx) * frac)))
        keep.append(rng.choice(idx, size=n, replace=False))
    return np.sort(np.concatenate(keep))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_model_args(p)
    C.add_data_args(p)
    C.add_probe_args(p)
    p.add_argument("--fractions", type=float, nargs="+",
                   default=[0.01, 0.05, 0.10, 0.25, 0.50, 1.00])
    p.add_argument("--variant", default="ind+soc_cat", choices=C.VARIANTS)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--plot", type=Path, default=None, help="optional figure path")
    a = p.parse_args()
    device = C.get_device(a.device)

    ind, smodel, cfg = C.load_mice(a.ind_ckpt, a.soc_ckpt, device, a.seq_len)
    corpora = C.load_corpora(a, cfg["seq_len"])
    want = ("ind", "soc") if smodel is not None else ("ind",)
    res = {"model": cfg, "variant": a.variant, "fractions": a.fractions,
           "seeds": a.seeds, "corpora": {}}
    for name, c in corpora.items():
        print(f"\n=== {name} ===", flush=True)
        Etr = C.encode(ind, smodel, c.train_chunks, device, a.extract_bs, want)
        Ete = C.encode(ind, smodel, c.val_chunks, device, a.extract_bs, want)
        Xtr_all = C.train_tokens(C.readout(Etr, a.variant))
        Xte = C.val_tokens(C.readout(Ete, a.variant), c.val_tok)
        del Etr, Ete
        ytr_all, yte, g_all = c.y_train, c.y_val, c.train_groups
        ent = {**c.summary(), "fractions": {}}
        for frac in a.fractions:
            runs = []
            for s in a.seeds:
                idx = stratified_subsample(ytr_all, frac, seed=1000 + s)
                r = C.mlp_probe(Xtr_all[idx], ytr_all[idx], Xte, yte, c.n_classes, device,
                                epochs=a.probe_epochs, seed=s, groups=g_all[idx],
                                n_groups=c.n_train_recordings, patience=a.probe_patience,
                                batch_size=a.probe_batch_size, lr=a.probe_lr)
                runs.append({"seed": s, "n_train_frames": int(len(idx)),
                             "macro_f1": r["macro_f1"],
                             "per_class": dict(zip(c.label_names, r["per_class"]))})
            ms = C.mean_sd([r["macro_f1"] for r in runs])
            ent["fractions"][str(frac)] = {**ms, "runs": runs}
            print(f"  frac {frac:>5.2f}: macro-F1 {ms['mean']:6.2f} +- {ms['sd']:.2f} "
                  f"({runs[0]['n_train_frames']} train frames)", flush=True)
        res["corpora"][name] = ent
        C.save_json(res, a.out)

    if a.plot is not None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        names = list(res["corpora"])
        fig, axes = plt.subplots(1, len(names), figsize=(4.2 * len(names), 3.4), squeeze=False)
        for ax, n in zip(axes[0], names):
            fr = [float(f) for f in res["corpora"][n]["fractions"]]
            m = np.array([res["corpora"][n]["fractions"][str(f)]["mean"] for f in a.fractions])
            sd = np.array([res["corpora"][n]["fractions"][str(f)]["sd"] for f in a.fractions])
            x = np.array(fr) * 100
            ax.plot(x, m, "o-", label=f"MICE ({a.variant})")
            ax.fill_between(x, m - sd, m + sd, alpha=0.2)
            ax.set_xscale("log")
            ax.set_xlabel("labelled training data (%)")
            ax.set_ylabel("macro-F1 (%)")
            ax.set_title(n)
            ax.legend(fontsize=8)
        fig.tight_layout()
        a.plot.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(a.plot, dpi=150)
        print(f"[out] wrote {a.plot}")


if __name__ == "__main__":
    main()
