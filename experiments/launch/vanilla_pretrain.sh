#!/usr/bin/env bash
# Vanilla-transformer individual encoder: the stage-1 recipe with the hierarchy
# removed -- one stage of 12 transformer layers, full attention in every layer
# (local and global window = the 64-frame sequence), hidden 96 so that the
# output width matches MICE's 3 x 32 concatenation. Probe ind_cat with
# experiments/linear_probe.py --variants ind_cat and compare with the MICE
# stage-1 checkpoint at the same epoch.
#
#   CORPORA_FILE=experiments/corpora.txt \
#     bash experiments/launch/vanilla_pretrain.sh runs/vanilla
set -euo pipefail
. "$(dirname "$0")/recipe.sh"
RUN=${1:?usage: vanilla_pretrain.sh <run_dir>}
ARCH_ARGS=$(echo "$ARCH_ARGS" | sed -e "s/--hidden-dim [0-9]*/--hidden-dim 96/" \
  -e "s/--num-stages [0-9]*/--num-stages 1/" -e "s/--layers-per-stage [0-9]*/--layers-per-stage 12/" \
  -e "s/--local-window [0-9-]*/--local-window 64/" -e "s/--global-window [0-9-]*/--global-window 64/")
DATA=$(mice_data_args)
mice_stage1 "$RUN" "$DATA"
echo "DONE: $RUN/individual_encoder_epoch${EPOCHS_IND}.pt (vanilla)"
