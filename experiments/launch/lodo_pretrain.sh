#!/usr/bin/env bash
# Leave-one-dataset-out pretraining: both stages on every corpus of
# CORPORA_FILE except the held-out one, which is then probed with
# experiments/linear_probe.py (see the README).
#
# Hold out only corpora whose keypoints are covered by the remaining corpora;
# otherwise the probe measures skeleton novelty rather than transfer.
#
#   CORPORA_FILE=experiments/corpora.txt \
#     bash experiments/launch/lodo_pretrain.sh calms21 runs/lodo_calms21
set -euo pipefail
. "$(dirname "$0")/recipe.sh"
HOLD=${1:?usage: lodo_pretrain.sh <held_out_corpus> <run_dir>}
RUN=${2:?usage: lodo_pretrain.sh <held_out_corpus> <run_dir>}
mice_corpus_names | grep -x "$HOLD" >/dev/null || { echo "FATAL: $HOLD not in $CORPORA_FILE"; exit 1; }
DATA=$(mice_data_args "$HOLD")
echo "[lodo] held out: $HOLD"
mice_stage1 "$RUN" "$DATA"
mice_stage2 "$RUN" "$DATA" "$RUN/individual_encoder_epoch${EPOCHS_IND}.pt"
echo "DONE: $RUN (pretrained without $HOLD)"
