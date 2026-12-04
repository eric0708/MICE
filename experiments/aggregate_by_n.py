#!/usr/bin/env python3
"""Regroup linear-probe results by the number of animals N.

Reproduces the variable-N tables (Tables 10 and 11) from the output of
experiments/linear_probe.py (no model is run). Each corpus contributes to the
column of its animal count; corpora whose test recordings mix group sizes
(e.g. AdaptableSnail with 3- and 4-animal recordings) are split by the number
of animals present in each test chunk, using the `by_n_present` scores the
probe stores, so that every column contains only frames at that N. A column is
the mean over its contributing corpora (or corpus subsets); "avg" is the mean
over the non-empty columns. For N=1 the individual readout is used
(`--n1-variant`, default ind_cat), since a lone animal has no social context.

Several probe results (e.g. combined and single-dataset pretraining) can be
given; each becomes one row.

Example:
  python experiments/aggregate_by_n.py \
      --result combined=results/linear_probe.json \
      --result single=results/linear_probe_single.json \
      --variant ind+soc_cat --out results/by_n.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402


def buckets(res: dict, variant: str, n1_variant: str, stratify: bool, min_frames: int):
    """{N: [(label, score), ...]} for one linear_probe.py result."""
    out = {}
    for name, c in res["corpora"].items():
        sub = c["variants"].get(variant, {}).get("by_n_present")
        if stratify and sub and len(sub) > 1:
            for n_str in sub:
                n = int(n_str)
                vv = n1_variant if n == 1 else variant
                s = c["variants"].get(vv, {}).get("by_n_present", {}).get(n_str)
                if n < 1 or s is None or s["n_frames"] < min_frames:
                    continue
                out.setdefault(n, []).append((f"{name}-N{n}", s["mean"]))
        else:
            vv = n1_variant if int(c["n_mice"]) == 1 else variant
            e = c["variants"].get(vv)
            if e is not None:
                out.setdefault(int(c["n_mice"]), []).append((name, e["mean"]))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--result", action="append", required=True, metavar="LABEL=JSON",
                   help="a linear_probe.py output; repeatable")
    p.add_argument("--variant", default="ind+soc_cat", choices=C.VARIANTS)
    p.add_argument("--n1-variant", default="ind_cat", choices=C.VARIANTS)
    p.add_argument("--no-stratify", action="store_true",
                   help="bucket every corpus by its maximum animal count only")
    p.add_argument("--min-frames", type=int, default=100,
                   help="ignore an N-subset of a corpus with fewer test frames")
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()

    table = OrderedDict()
    for spec in a.result:
        label, path = spec.split("=", 1)
        res = json.loads(Path(path).read_text())
        b = buckets(res, a.variant, a.n1_variant, not a.no_stratify, a.min_frames)
        row = {"columns": {}, "members": {}}
        for n in sorted(b):
            row["columns"][str(n)] = float(np.mean([s for _, s in b[n]]))
            row["members"][str(n)] = [{"corpus": m, "macro_f1": s} for m, s in b[n]]
        row["avg"] = float(np.mean(list(row["columns"].values()))) if row["columns"] else float("nan")
        table[label] = row

    ns = sorted({int(n) for r in table.values() for n in r["columns"]})
    print(f"\nmacro-F1 (%) by animal count; variant {a.variant} (N=1: {a.n1_variant})")
    print(f"  {'model':<16}" + "".join(f"{'N=' + str(n):>10}" for n in ns) + f"{'avg':>10}")
    for label, r in table.items():
        print(f"  {label:<16}" + "".join(
            f"{r['columns'][str(n)]:10.2f}" if str(n) in r["columns"] else f"{'-':>10}"
            for n in ns) + f"{r['avg']:10.2f}")
    for label, r in table.items():
        for n, mem in r["members"].items():
            print(f"    {label} N={n}: " + ", ".join(f"{m['corpus']} {m['macro_f1']:.2f}"
                                                   for m in mem))
    if a.out is not None:
        C.save_json({"variant": a.variant, "n1_variant": a.n1_variant, "rows": table}, a.out)


if __name__ == "__main__":
    main()
