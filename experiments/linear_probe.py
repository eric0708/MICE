#!/usr/bin/env python3
"""Frozen-encoder probe of MICE embeddings, per corpus and readout variant.

Reproduces the linear-probe tables: macro-F1 per corpus for the six readout
variants ind_mean / ind_cat / soc_mean / soc_cat / ind+soc_mean / ind+soc_cat,
mean and standard deviation over probe seeds (Table 1 and the embedding-variant
table, Table 12). The same engine is used by the cross-dataset transfer,
leave-one-dataset-out, train-time social ablation, vanilla-transformer and
loss-weight-sweep experiments, which only change the checkpoints probed and,
for the social ablation, `--partner-condition`.

Protocol (see experiments/common.py): per-frame readout, a pool of
`--n-train` random-offset training chunks per corpus, every test frame scored
exactly once, one-hidden-layer MLP probe with early stopping on held-out
training recordings. Each probe seed changes the probe's initialisation and
its held-out recording split; the embeddings are extracted once.

`--partner-condition` changes what the SOCIAL encoder sees, in both the probe's
training and test inputs (the individual readouts always see the real data):
  intact   the recorded partners
  shuffle  each chunk's partners replaced by those of another chunk with the
           same number of animals, pooled over all corpora given
  mask     partner slots zeroed

Output JSON: per corpus, per variant, the per-seed macro-F1, mean/sd, mean
per-class F1, and the macro-F1 restricted to test frames from chunks with a
given number of animals present (`by_n_present`, used by aggregate_by_n.py).

Example:
  python experiments/linear_probe.py \
      --ind-ckpt runs/mice/individual_encoder_epoch500.pt \
      --soc-ckpt runs/mice/social_encoder_epoch500.pt \
      --corpora-file experiments/corpora.txt \
      --out results/linear_probe.json
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Dict, Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402


def probe_corpus(corpus: "C.Corpus", ind, smodel, variants: Sequence[str], seeds: Sequence[int],
                 a: argparse.Namespace, device, soc_inputs=(None, None),
                 train_subset: Optional[np.ndarray] = None) -> Dict[str, dict]:
    """Probe one corpus for every variant and seed.

    `soc_inputs` = (train, val) chunks for the social encoder under a partner
    condition, or (None, None). `train_subset` restricts the probe's training
    frames (indices into the flattened token list), e.g. for label-fraction
    experiments.
    """
    want = ("ind", "soc") if smodel is not None else ("ind",)
    t0 = time.time()
    Etr = C.encode(ind, smodel, corpus.train_chunks, device, a.extract_bs, want,
                   soc_chunks=soc_inputs[0])
    Ete = C.encode(ind, smodel, corpus.val_chunks, device, a.extract_bs, want,
                   soc_chunks=soc_inputs[1])
    print(f"  [{corpus.name}] embeddings extracted in {time.time() - t0:.0f}s", flush=True)
    ytr, yte = corpus.y_train, corpus.y_val
    groups = corpus.train_groups
    if train_subset is not None:
        ytr, groups = ytr[train_subset], groups[train_subset]
    n_present = corpus.val_present_count()
    out: Dict[str, dict] = {}
    for v in variants:
        if smodel is None and not v.startswith("ind_"):
            continue
        Xtr = C.train_tokens(C.readout(Etr, v))
        Xte = C.val_tokens(C.readout(Ete, v), corpus.val_tok)
        if train_subset is not None:
            Xtr = Xtr[train_subset]
        runs = []
        for s in seeds:
            r = C.mlp_probe(Xtr, ytr, Xte, yte, corpus.n_classes, device,
                            epochs=a.probe_epochs, seed=s, groups=groups,
                            n_groups=corpus.n_train_recordings,
                            patience=a.probe_patience, batch_size=a.probe_batch_size,
                            lr=a.probe_lr)
            runs.append(r)
        f1s = [r["macro_f1"] for r in runs]
        ent = {"seeds": list(seeds), "macro_f1": f1s, **C.mean_sd(f1s),
               "train_f1": [r["train_f1"] for r in runs],
               "n_pred_classes": [r["n_pred_classes"] for r in runs],
               "per_class_mean": dict(zip(corpus.label_names,
                                          np.mean([r["per_class"] for r in runs], 0).tolist())),
               "dim": int(Xtr.shape[1])}
        ns = np.unique(n_present)
        if len(ns) > 1:
            ent["by_n_present"] = {}
            for n in ns:
                sel = n_present == n
                vals = [C.macro_f1(yte[sel], r["pred"][sel], corpus.n_classes) for r in runs]
                ent["by_n_present"][str(int(n))] = {"n_frames": int((sel & (yte != C.IGNORE)).sum()),
                                                    **C.mean_sd(vals)}
        out[v] = ent
        print(f"  [{corpus.name}] {v:<13} macro-F1 {ent['mean']:6.2f} +- {ent['sd']:.2f}  "
              f"(dim {ent['dim']}, seeds {len(seeds)})", flush=True)
        del Xtr, Xte
    return out


def probe_checkpoint(ind_ckpt, soc_ckpt, corpora: "OrderedDict[str, C.Corpus]",
                     variants: Sequence[str], a: argparse.Namespace, device,
                     partner: str = "intact", seq_len: Optional[int] = None) -> dict:
    """Load one MICE checkpoint pair and probe every corpus."""
    ind, smodel, cfg = C.load_mice(ind_ckpt, soc_ckpt, device, seq_len)
    if smodel is None and partner != "intact":
        raise SystemExit("--partner-condition needs a social checkpoint")
    soc_in, stats = C.partner_condition(corpora, partner, seed=a.data_seed)
    res = {"model": cfg, "partner_condition": partner, "partner_stats": stats,
           "corpora": OrderedDict()}
    for name, corpus in corpora.items():
        print(f"\n=== {name} ===", flush=True)
        res["corpora"][name] = {**corpus.summary(),
                                "variants": probe_corpus(corpus, ind, smodel, variants,
                                                         a.seeds, a, device, soc_in[name])}
    res["mean_over_corpora"] = {
        v: float(np.mean([c["variants"][v]["mean"] for c in res["corpora"].values()
                          if v in c["variants"]]))
        for v in variants if any(v in c["variants"] for c in res["corpora"].values())}
    return res


def print_table(res: dict, variants: Sequence[str]) -> None:
    names = list(res["corpora"])
    vs = [v for v in variants if v in res["mean_over_corpora"]]
    print("\nmacro-F1 (%), mean over probe seeds")
    print(f"  {'variant':<14}" + "".join(f"{n[:14]:>16}" for n in names) + f"{'mean':>10}")
    for v in vs:
        row = ""
        for n in names:
            e = res["corpora"][n]["variants"].get(v)
            row += f"{e['mean']:9.2f}+-{e['sd']:4.2f}" if e else f"{'-':>16}"
        print(f"  {v:<14}{row}{res['mean_over_corpora'][v]:10.2f}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_model_args(p)
    C.add_data_args(p)
    C.add_probe_args(p)
    p.add_argument("--variants", nargs="+", default=list(C.VARIANTS), choices=C.VARIANTS)
    p.add_argument("--partner-condition", choices=["intact", "shuffle", "mask"],
                   default="intact")
    p.add_argument("--out", type=Path, required=True)
    return p


def main() -> None:
    a = build_parser().parse_args()
    device = C.get_device(a.device)
    if a.ind_ckpt is None and a.soc_ckpt is None:
        raise SystemExit("pass --ind-ckpt (and --soc-ckpt for social readouts)")
    ind_path = a.ind_ckpt or C.recorded_ind_ckpt(a.soc_ckpt)
    _, saved, _ = C.read_ckpt(ind_path)
    seq_len = a.seq_len or int(saved.get("seq_len", 64))
    corpora = C.load_corpora(a, seq_len)
    res = probe_checkpoint(a.ind_ckpt, a.soc_ckpt, corpora, a.variants, a, device,
                           partner=a.partner_condition, seq_len=seq_len)
    res["protocol"] = {"n_train_chunks": a.n_train, "seq_len": seq_len,
                       "probe_epochs": a.probe_epochs, "probe_patience": a.probe_patience,
                       "seeds": a.seeds, "test": "every test frame once"}
    print_table(res, a.variants)
    C.save_json(res, a.out)


if __name__ == "__main__":
    main()
