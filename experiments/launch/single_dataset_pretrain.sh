#!/usr/bin/env bash
# Single-dataset pretraining: both stages on one corpus of CORPORA_FILE.
#
# These checkpoints are the rows of the cross-dataset transfer matrix and the
# single-dataset regime of the linear-probe table. They are trained in the same
# universal keypoint space as the combined model, so each one can be probed on
# every corpus.
#
#   CORPORA_FILE=experiments/corpora.txt \
#     bash experiments/launch/single_dataset_pretrain.sh calms21 runs/single_calms21
set -euo pipefail
. "$(dirname "$0")/recipe.sh"
CORPUS=${1:?usage: single_dataset_pretrain.sh <corpus> <run_dir>}
RUN=${2:?usage: single_dataset_pretrain.sh <corpus> <run_dir>}
DATA=$(mice_data_args_only "$CORPUS")
mice_stage1 "$RUN" "$DATA"
mice_stage2 "$RUN" "$DATA" "$RUN/individual_encoder_epoch${EPOCHS_IND}.pt"
echo "DONE: $RUN (pretrained on $CORPUS only)"
