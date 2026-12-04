#!/usr/bin/env bash
# Stage-1 loss-weight sweep: retrain the individual encoder with a different
# weighting of its self-supervised losses, then probe ind_cat with
# experiments/linear_probe.py --variants ind_cat (no social checkpoint).
#
# Named variants (HoA weight / keypoint-reconstruction weight):
#   rec0p00  1.0 / 0.0     rec0p03  1.0 / 0.03    rec0p10  1.0 / 0.1
#   rec0p30  1.0 / 0.3     rec1p00  1.0 / 1.0     reconly  0.0 / 1.0
# or "custom" with HOA_W and KPR_W set in the environment.
#
#   CORPORA_FILE=experiments/corpora.txt \
#     bash experiments/launch/stage1_loss_sweep.sh rec0p10 runs/sweep_rec0p10
set -euo pipefail
. "$(dirname "$0")/recipe.sh"
VAR=${1:?usage: stage1_loss_sweep.sh <variant> <run_dir>}
RUN=${2:?usage: stage1_loss_sweep.sh <variant> <run_dir>}
case "$VAR" in
  rec0p00) W="--hoa-weight 1.0 --kp-recon-weight 0.0" ;;
  rec0p03) W="--hoa-weight 1.0 --kp-recon-weight 0.03" ;;
  rec0p10) W="--hoa-weight 1.0 --kp-recon-weight 0.1" ;;
  rec0p30) W="--hoa-weight 1.0 --kp-recon-weight 0.3" ;;
  rec1p00) W="--hoa-weight 1.0 --kp-recon-weight 1.0" ;;
  reconly) W="--hoa-weight 0.0 --kp-recon-weight 1.0" ;;
  custom)  W="--hoa-weight ${HOA_W:?set HOA_W} --kp-recon-weight ${KPR_W:?set KPR_W}" ;;
  *) echo "unknown variant $VAR"; exit 2 ;;
esac
DATA=$(mice_data_args)
# later flags override the recipe's defaults
# shellcheck disable=SC2086
mice_stage1 "$RUN" "$DATA" $W
echo "DONE: $RUN/individual_encoder_epoch${EPOCHS_IND}.pt ($VAR: $W)"
