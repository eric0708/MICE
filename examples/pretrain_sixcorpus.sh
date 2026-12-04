#!/usr/bin/env bash
# Six-corpus MICE pretraining: the configuration of the released checkpoint in
# weights/ (3000 stage-1 epochs; stage 2 on the probe-selected stage-1 encoder).
#   hidden_dim 32 x num_stages 3  -> 96 individual dims per animal
#   d_model 96                    -> 96 social dims per animal
#   window_size 3 at the patching layer, full-sequence attention at stage 3
#
# --pretrain-subsample / --social-subsample set the fraction of the chunk pool
# drawn per epoch; the epoch counts below are sized for these fractions.
#
# DATA is the output directory of data_prep/prepare_all.sh, which holds
# <corpus>_{train,test}.json for the six corpora. Set MICE_DATA_ROOT to the same
# directory so the in-training probe finds the corpora.
#
# For the 500 + 500-epoch schedule used for the paper's comparisons, see
# experiments/launch/recipe.sh.
#
# MABE22 selects the MABe22 corpus: mabe22_goodkp_seg (default, quality-filtered
# event clips), mabe22_clips (unfiltered event clips) or mabe22_full (the MABe22
# corpus the released checkpoint was trained on).
set -euo pipefail
cd "$(dirname "$0")/.."

DATA=${DATA:?set DATA to the data_prep output directory}
export MICE_DATA_ROOT=${MICE_DATA_ROOT:-$DATA}
MABE22=${MABE22:-mabe22_goodkp_seg}
RUN=${RUN:-runs/mice_sixcorpus}
mkdir -p "$RUN"

NGPU=$(python -c "import torch;print(torch.cuda.device_count())")
if [ "$NGPU" -gt 1 ]; then
  LAUNCH="python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=$NGPU"
  DDP="--ddp"
else
  LAUNCH="python"; DDP=""
fi
echo "=== $NGPU GPU(s) ==="

ARCH="--hidden-dim 32 --token-dim 48 --num-stages 3 --layers-per-stage 4 \
  --albert-heads 8 --d-model 96 --num-latents 16 --num-social-layers 2 \
  --seq-len 64 --window-size 3 --window-stride 1 \
  --local-window 3 --global-window -1 \
  --hoa-bins 32 --hoa-weight 1.0 --recon-weight 1.0 --kp-recon-weight 1.0 \
  --mask-frac 0.25 --mask-min-span 4 --mask-max-span 12 \
  --mask-frac-social 0.25 --mask-min-span-social 2 --mask-max-span-social 6 \
  --batch-size 256 --weight-decay 1e-4 --seed 0"

# Stage 1 has no validation loader (its "val_loss" is the training loss), so
# checkpoints are selected on the in-training probe. See README "Reading a run".
PROBE="--fprobe-every 100 --fprobe-n-train 1200 --fprobe-n-test 700 \
  --fprobe-epochs 200 --fprobe-extract-bs 16 \
  --early-stop-patience 1000 --early-stop-min-delta 0.05"

DATASETS="--dataset multi \
  --multi-dataset-names calms21 crim13 adaptablesnail niftygoldfinch mouse_lockbox $MABE22 \
  --multi-dataset-train-jsons \
    $DATA/calms21_train.json $DATA/crim13_train.json \
    $DATA/adaptablesnail_train.json $DATA/niftygoldfinch_train.json \
    $DATA/mouse_lockbox_train.json $DATA/${MABE22}_train.json \
  --multi-dataset-test-jsons \
    $DATA/calms21_test.json $DATA/crim13_test.json \
    $DATA/adaptablesnail_test.json $DATA/niftygoldfinch_test.json \
    $DATA/mouse_lockbox_test.json $DATA/${MABE22}_test.json"

# ---------------- stage 1: per-animal encoder ----------------
if [ ! -f "$RUN/.stage1_done" ]; then
  RESUME=""
  LAST=$(ls -1 "$RUN"/individual_encoder_epoch*.pt 2>/dev/null \
         | sed 's/.*epoch\([0-9]*\)\.pt/\1/' | sort -n | tail -1)
  if [ -n "${LAST:-}" ]; then
    RESUME="--individual-ckpt $RUN/individual_encoder_epoch${LAST}.pt \
            --start-epoch-individual $((LAST+1))"
    echo "=== resuming stage 1 from epoch $LAST ==="
  fi
  $LAUNCH train_mice.py $DATASETS $ARCH $PROBE $DDP \
    --out-dir "$RUN" --skip-downstream --skip-social-training \
    --epochs-individual 3000 --epochs-social 0 \
    --pretrain-subsample 0.05 --num-workers-social 6 --save-every 50 \
    $RESUME
  touch "$RUN/.stage1_done"
fi

# bestprobe is selected on mean downstream macro-F1; best is selected on the
# training loss. Prefer bestprobe -- see README "Reading a run".
IND=$RUN/individual_encoder_bestprobe.pt
[ -f "$IND" ] || IND=$RUN/individual_encoder_best.pt
[ -f "$IND" ] || { echo "FATAL: no stage-1 checkpoint"; exit 1; }
echo "=== stage 2 loads $IND ==="

# ---------------- stage 2: social encoder ----------------
RESUME=""
LAST=$(ls -1 "$RUN"/social_encoder_epoch*.pt 2>/dev/null \
       | sed 's/.*epoch\([0-9]*\)\.pt/\1/' | sort -n | tail -1)
if [ -n "${LAST:-}" ]; then
  RESUME="--social-ckpt $RUN/social_encoder_epoch${LAST}.pt \
          --start-epoch-social $((LAST+1))"
  echo "=== resuming stage 2 from epoch $LAST ==="
fi
$LAUNCH train_mice.py $DATASETS $ARCH $PROBE $DDP \
  --out-dir "$RUN" --skip-downstream \
  --individual-ckpt "$IND" --skip-individual-pretrain \
  --epochs-social 3000 --social-subsample 0.1 \
  --num-workers-social 6 --save-every 25 \
  $RESUME

echo "DONE -- encoders in $RUN"
