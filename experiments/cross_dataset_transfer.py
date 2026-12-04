#!/usr/bin/env python3
"""Cross-dataset transfer matrix: every pretraining source probed on every corpus.

Reproduces the transfer table (Table 3). Each source is a MICE checkpoint pair
pretrained on one corpus (see experiments/launch/single_dataset_pretrain.sh)
or on all corpora jointly; every source is probed on every target corpus with
the protocol of experiments/linear_probe.py (frozen encoder, same probe, same
data, `--seeds` probe seeds). Because all corpora live in the universal
12-keypoint space, a source checkpoint reads any target without changing its
input layer. The diagonal is in-domain probing; a "combined" source gives the
joint-pretraining row.

Example:
  python experiments/cross_dataset_transfer.py \
      --source calms21  runs/single_calms21/individual_encoder_epoch500.pt \
                        runs/single_calms21/social_encoder_epoch500.pt \
      --source crim13   runs/single_crim13/individual_encoder_epoch500.pt \
                        runs/single_crim13/social_encoder_epoch500.pt \
      --source combined runs/mice/individual_encoder_epoch500.pt \
                        runs/mice/social_encoder_epoch500.pt \
      --corpora-file experiments/corpora.txt --out results/transfer.json
"""
from __future__ import annotations

import argparse
import sys
from collections import OrderedDict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402
from linear_probe import probe_checkpoint  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", nargs=3, action="append", required=True,
                   metavar=("NAME", "IND_CKPT", "SOC_CKPT"),
                   help="a pretraining source; repeatable")
    p.add_argument("--device", default=None)
    p.add_argument("--extract-bs", type=int, default=16)
    C.add_data_args(p)
    C.add_probe_args(p)
    p.add_argument("--variants", nargs="+", default=["ind+soc_cat"], choices=C.VARIANTS)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    device = C.get_device(a.device)

    _, saved, _ = C.read_ckpt(Path(a.source[0][1]))
    seq_len = a.seq_len or int(saved.get("seq_len", 64))
    corpora = C.load_corpora(a, seq_len)
    res = {"targets": list(corpora), "sources": OrderedDict(), "matrix": {}}
    for name, ind_ck, soc_ck in a.source:
        print(f"\n##### source {name} #####", flush=True)
        r = probe_checkpoint(Path(ind_ck), Path(soc_ck), corpora, a.variants, a, device,
                             seq_len=seq_len)
        res["sources"][name] = r
        for v in a.variants:
            res["matrix"].setdefault(v, OrderedDict())[name] = {
                t: {"mean": r["corpora"][t]["variants"][v]["mean"],
                    "sd": r["corpora"][t]["variants"][v]["sd"]}
                for t in corpora if v in r["corpora"][t]["variants"]}
        C.save_json(res, a.out)

    for v, rows in res["matrix"].items():
        print(f"\n{v}: macro-F1 (%), rows = pretraining source, columns = probe corpus")
        print(f"  {'source':<14}" + "".join(f"{t[:14]:>16}" for t in corpora))
        for s, row in rows.items():
            print(f"  {s:<14}" + "".join(
                f"{row[t]['mean']:9.2f}+-{row[t]['sd']:4.2f}" if t in row else f"{'-':>16}"
                for t in corpora))
    C.save_json(res, a.out)


if __name__ == "__main__":
    main()
