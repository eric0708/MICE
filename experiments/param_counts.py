#!/usr/bin/env python3
"""Parameter counts of the MICE inference encoders.

Reproduces the parameter-count table (Table 21). Both encoders are rebuilt from
the checkpoints' saved args and strictly loaded (experiments/common.py), and
parameters are counted on the live modules, split into

  individual encoder    the representation path of stage 1 (patching layer,
                        projections, the ALBERT stages and their norms)
  social encoder        the input projection plus the Perceiver (or the
                        variant the checkpoint was trained with)
  training heads        stage-1 reconstruction / HoA heads, the stage-2
                        pairwise projection, pairwise HoA and distance heads,
                        and the mask token -- used only during pretraining

The MICE encoder size is individual + social; training heads are reported
separately and are not part of it.

Example:
  python experiments/param_counts.py \
      --ind-ckpt runs/mice/individual_encoder_epoch500.pt \
      --soc-ckpt runs/mice/social_encoder_epoch500.pt \
      --out results/param_counts.json
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402


def n_params(module, skip=()) -> int:
    return int(sum(p.numel() for n, p in module.named_parameters() if not n.startswith(skip)))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    C.add_model_args(p)
    p.add_argument("--out", type=Path, default=None)
    a = p.parse_args()
    ind, smodel, cfg = C.load_mice(a.ind_ckpt, a.soc_ckpt, C.get_device("cpu"))

    ind_enc = n_params(ind, C.IND_HEAD_PREFIXES)
    ind_heads = n_params(ind) - ind_enc
    out = {"model": cfg, "individual_encoder": ind_enc, "individual_training_heads": ind_heads}
    if smodel is not None:
        soc_enc = n_params(smodel.social_encoder) + n_params(smodel.input_proj)
        soc_heads = (n_params(smodel, ("individual_encoder.",))
                     - soc_enc)
        out.update(social_encoder=soc_enc, social_training_heads=soc_heads,
                   mice_encoder=ind_enc + soc_enc,
                   all_parameters_including_heads=ind_enc + ind_heads + soc_enc + soc_heads)
    else:
        out.update(mice_encoder=ind_enc,
                   all_parameters_including_heads=ind_enc + ind_heads)
    print("\nparameters")
    for k in ("individual_encoder", "social_encoder", "mice_encoder",
              "individual_training_heads", "social_training_heads",
              "all_parameters_including_heads"):
        if k in out:
            print(f"  {k:<34}{out[k]:>12,}")
    if a.out is not None:
        C.save_json(out, a.out)


if __name__ == "__main__":
    main()
