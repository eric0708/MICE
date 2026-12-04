#!/usr/bin/env python3
"""Inference latency and throughput of the MICE encoders.

Reproduces the timing table (Table 22). The encoders are rebuilt from the
checkpoints' saved args and loaded strictly (experiments/common.py), then a
batch of `--batch` clips x `seq_len` frames x N animals (random keypoints in
the universal space) is pushed through

  individual only       the individual encoder applied to every animal
  individual + social   the full MICE forward pass

for `--iters` timed iterations after `--warmup` untimed ones, for each N in
`--n-mice` (default 1..4). Reported per N: milliseconds per batch for both,
their difference (the social stage), and animal-sequences per second for the
full model. On CUDA the device is synchronised around the timed loop.

Example:
  python experiments/inference_timing.py \
      --ind-ckpt runs/mice/individual_encoder_epoch500.pt \
      --soc-ckpt runs/mice/social_encoder_epoch500.pt \
      --device cuda --out results/inference_timing.json
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402


def time_fn(fn, iters: int, warmup: int, device) -> float:
    with torch.no_grad():
        for _ in range(warmup):
            fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            fn()
        if device.type == "cuda":
            torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_model_args(p)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--n-mice", type=int, nargs="+", default=[1, 2, 3, 4])
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()
    device = C.get_device(a.device)
    if a.soc_ckpt is None:
        raise SystemExit("--soc-ckpt is required")
    ind, smodel, cfg = C.load_mice(a.ind_ckpt, a.soc_ckpt, device)
    T, K = cfg["seq_len"], cfg["num_keypoints"]
    g = torch.Generator().manual_seed(a.seed)
    gpu = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    res = {"model": cfg, "device": str(device), "device_name": gpu, "batch": a.batch,
           "seq_len": T, "iters": a.iters, "warmup": a.warmup, "rows": []}
    print(f"\nbatch={a.batch} clips x {T} frames, device={gpu}")
    print(f"  {'N':>2} {'individual ms':>14} {'ind+soc ms':>12} {'social ms':>10} "
          f"{'animal-seq/s':>13}")
    for N in a.n_mice:
        x = torch.rand(a.batch, N, T, K, 2, generator=g).to(device)
        t_ind = time_fn(lambda: smodel.encode_individual(x), a.iters, a.warmup, device)
        t_all = time_fn(lambda: smodel(x), a.iters, a.warmup, device)
        row = {"n_mice": N, "individual_ms": 1e3 * t_ind, "full_ms": 1e3 * t_all,
               "social_ms": 1e3 * (t_all - t_ind),
               "animal_sequences_per_s": a.batch * N / t_all}
        res["rows"].append(row)
        print(f"  {N:>2} {row['individual_ms']:14.2f} {row['full_ms']:12.2f} "
              f"{row['social_ms']:10.2f} {row['animal_sequences_per_s']:13.1f}", flush=True)
    if a.out is not None:
        C.save_json(res, a.out)


if __name__ == "__main__":
    main()
