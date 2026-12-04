#!/usr/bin/env bash
# Joint pretraining of MICE on every corpus in CORPORA_FILE (both stages).
#
# This produces the combined-regime model read by the linear-probe,
# segmentation, few-shot, layer-wise, variable-N, relational-geometry, latent
# lift, parameter-count and timing experiments, and the "combined" row of the
# transfer table.
#
#   CORPORA_FILE=experiments/corpora.txt bash experiments/launch/pretrain_mice.sh runs/mice
#
# Outputs: runs/mice/individual_encoder_epoch${EPOCHS_IND}.pt and
#          runs/mice/social_encoder_epoch${EPOCHS_SOC}.pt.
# See recipe.sh for the environment variables.
set -euo pipefail
. "$(dirname "$0")/recipe.sh"
RUN=${1:?usage: pretrain_mice.sh <run_dir>}
DATA=$(mice_data_args)
mice_stage1 "$RUN" "$DATA"
mice_stage2 "$RUN" "$DATA" "$RUN/individual_encoder_epoch${EPOCHS_IND}.pt"
echo "DONE: $RUN/individual_encoder_epoch${EPOCHS_IND}.pt + $RUN/social_encoder_epoch${EPOCHS_SOC}.pt"
