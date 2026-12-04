#!/usr/bin/env bash
# Train-time social ablation: retrain stage 2 on a shared, frozen stage-1
# encoder under one partner condition.
#
#   none     partners intact (matched control)
#   shuffle  each partner slot replaced by the same slot of another sample in
#            the batch (--partner-intervention shuffle); batches hold one animal
#            count, so partners keep their marginals but are mis-paired
#   mask     partner slots zeroed (--partner-intervention mask)
#   nton     partners intact, social stage = direct animal-to-animal attention
#            instead of the latent codebook (--social-mode nton)
#
# Every arm loads the same stage-1 checkpoint, so the individual readout is
# identical across arms. Probe each arm under its own condition with
# experiments/linear_probe.py --partner-condition {intact,shuffle,mask}
# (nton -> intact); see the README.
#
#   CORPORA_FILE=experiments/corpora.txt \
#     bash experiments/launch/social_ablation.sh shuffle runs/ablation_shuffle \
#          runs/mice/individual_encoder_epoch500.pt
set -euo pipefail
. "$(dirname "$0")/recipe.sh"
USAGE="usage: social_ablation.sh none|shuffle|mask|nton RUN_DIR INDIVIDUAL_CKPT"
[ $# -eq 3 ] || { echo "$USAGE"; exit 2; }
ARM=$1; RUN=$2; IND=$3
case "$ARM" in
  none)    FLAGS="--partner-intervention none --social-mode perceiver" ;;
  shuffle) FLAGS="--partner-intervention shuffle --social-mode perceiver" ;;
  mask)    FLAGS="--partner-intervention mask --social-mode perceiver" ;;
  nton)    FLAGS="--partner-intervention none --social-mode nton" ;;
  *) echo "$USAGE"; exit 2 ;;
esac
DATA=$(mice_data_args)
# shellcheck disable=SC2086
mice_stage2 "$RUN" "$DATA" "$IND" $FLAGS
echo "DONE: $RUN/social_encoder_epoch${EPOCHS_SOC}.pt (arm $ARM)"
