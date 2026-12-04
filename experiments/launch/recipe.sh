# Shared pretraining recipe for the launchers in this directory. Source it.
#
# Environment:
#   CORPORA_FILE   text file, one 'NAME TRAIN_JSON TEST_JSON' line per corpus
#                  (relative paths resolve against the file's directory). Required.
#   PYTHON         interpreter (default: python)
#   EPOCHS_IND     stage-1 epochs (default 500)
#   EPOCHS_SOC     stage-2 epochs (default 500)
#   SUB_IND        fraction of the stage-1 window pool drawn per epoch (default 0.05)
#   SUB_SOC        fraction of the stage-2 window pool drawn per epoch (default 0.1)
#   SAVE_EVERY     checkpoint period in epochs (default 10)
#   ARCH_ARGS      architecture/optimisation flags (default: the paper model below)
#   EXTRA_ARGS     appended to every train_mice.py call (e.g. "--device cpu")
#
# The paper model: individual encoder with 3 stages x 4 ALBERT layers, hidden 32
# per stage (96 concatenated), token 48, 8 heads, patch window 3 / stride 1,
# attention windows growing linearly from 3 to the full 64-frame sequence;
# social encoder with d_model 96, 16 latents, 2 latent self-attention layers;
# HoA with 32 bins; 12 universal keypoints.
#
# Each stage writes <run>/individual_encoder_epoch<N>.pt or
# <run>/social_encoder_epoch<N>.pt; the experiments read the final epoch.

MICE_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
PYTHON=${PYTHON:-python}
EPOCHS_IND=${EPOCHS_IND:-500}
EPOCHS_SOC=${EPOCHS_SOC:-500}
SUB_IND=${SUB_IND:-0.05}
SUB_SOC=${SUB_SOC:-0.1}
SAVE_EVERY=${SAVE_EVERY:-10}
EXTRA_ARGS=${EXTRA_ARGS:-}

PAPER_ARCH="--hidden-dim 32 --token-dim 48 --num-stages 3 --layers-per-stage 4 --albert-heads 8 \
  --d-model 96 --num-latents 16 --num-social-layers 2 \
  --seq-len 64 --window-size 3 --window-stride 1 --local-window 3 --global-window -1 \
  --hoa-bins 32 --hoa-weight 1.0 --recon-weight 1.0 --kp-recon-weight 1.0 \
  --mask-frac 0.25 --mask-min-span 4 --mask-max-span 12 \
  --mask-frac-social 0.25 --mask-min-span-social 2 --mask-max-span-social 6 \
  --batch-size 256 --weight-decay 1e-4 --seed 0"
ARCH_ARGS=${ARCH_ARGS:-$PAPER_ARCH}

: "${CORPORA_FILE:?set CORPORA_FILE to a file of 'NAME TRAIN_JSON TEST_JSON' lines}"
[ -f "$CORPORA_FILE" ] || { echo "FATAL: $CORPORA_FILE not found"; exit 1; }
_CORPORA_BASE=$(cd "$(dirname "$CORPORA_FILE")" && pwd)

_abs() { case "$1" in /*) echo "$1" ;; *) echo "$_CORPORA_BASE/$1" ;; esac; }

# corpus names in the file, in order
mice_corpus_names() {
  sed -e 's/#.*//' "$CORPORA_FILE" | awk 'NF==3 {print $1}'
}

# train_mice.py data flags for every corpus except those named as arguments
mice_data_args() {
  local skip=" $* " name tr te names="" trs="" tes=""
  while read -r name tr te; do
    [ -n "${te:-}" ] || continue
    case "$skip" in *" $name "*) continue ;; esac
    names="$names $name"; trs="$trs $(_abs "$tr")"; tes="$tes $(_abs "$te")"
  done < <(sed -e 's/#.*//' "$CORPORA_FILE" | awk 'NF==3')
  [ -n "$names" ] || { echo "FATAL: no corpus left after excluding:$*" >&2; return 1; }
  echo "--dataset multi --multi-dataset-names$names --multi-dataset-train-jsons$trs --multi-dataset-test-jsons$tes"
}

# train_mice.py data flags for one corpus only
mice_data_args_only() {
  local keep="$1" n skip=""
  mice_corpus_names | grep -x "$keep" >/dev/null || { echo "FATAL: corpus $keep not in $CORPORA_FILE" >&2; return 1; }
  for n in $(mice_corpus_names); do [ "$n" = "$keep" ] || skip="$skip $n"; done
  mice_data_args $skip
}

# one process per visible GPU under torchrun, else a single process
mice_launcher() {
  local n
  n=$("$PYTHON" -c "import torch;print(torch.cuda.device_count())" 2>/dev/null || echo 0)
  if [ "${n:-0}" -gt 1 ]; then
    LAUNCH="$PYTHON -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=$n"
    DDP="--ddp"
  else
    LAUNCH="$PYTHON"; DDP=""
  fi
}

_last_epoch() {   # _last_epoch <run> <prefix>
  { ls -1 "$1"/"$2"_epoch*.pt 2>/dev/null || true; } \
    | sed "s/.*$2_epoch\([0-9]*\)\.pt/\1/" | sort -n | tail -1
}

# mice_stage1 <run_dir> <data flags> [extra flags...]
# Trains (or resumes) stage 1 to EPOCHS_IND; echoes nothing, leaves
# <run_dir>/individual_encoder_epoch${EPOCHS_IND}.pt.
mice_stage1() {
  local run="$1" data="$2"; shift 2
  local final="$run/individual_encoder_epoch${EPOCHS_IND}.pt" resume="" last
  mkdir -p "$run"
  [ -f "$final" ] && { echo "[stage 1] $final exists, skipping"; return 0; }
  last=$(_last_epoch "$run" individual_encoder)
  [ -z "${last:-}" ] || resume="--individual-ckpt $run/individual_encoder_epoch${last}.pt --start-epoch-individual $((last + 1))"
  mice_launcher
  echo "[stage 1] $run  epochs=$EPOCHS_IND  $*"
  # shellcheck disable=SC2086
  $LAUNCH "$MICE_ROOT/train_mice.py" $data $ARCH_ARGS $DDP "$@" \
    --out-dir "$run" --skip-downstream \
    --epochs-individual "$EPOCHS_IND" --epochs-social 0 \
    --pretrain-subsample "$SUB_IND" --save-every "$SAVE_EVERY" $resume $EXTRA_ARGS
  [ -f "$final" ] || { echo "FATAL: stage 1 did not write $final"; return 1; }
}

# mice_stage2 <run_dir> <data flags> <individual ckpt> [extra flags...]
# Trains (or resumes) stage 2 on a frozen individual encoder to EPOCHS_SOC;
# leaves <run_dir>/social_encoder_epoch${EPOCHS_SOC}.pt.
mice_stage2() {
  local run="$1" data="$2" ind="$3"; shift 3
  local final="$run/social_encoder_epoch${EPOCHS_SOC}.pt" resume="" last
  mkdir -p "$run"
  [ -f "$ind" ] || { echo "FATAL: missing individual checkpoint $ind"; return 1; }
  [ -f "$final" ] && { echo "[stage 2] $final exists, skipping"; return 0; }
  last=$(_last_epoch "$run" social_encoder)
  [ -z "${last:-}" ] || resume="--social-ckpt $run/social_encoder_epoch${last}.pt --start-epoch-social $((last + 1))"
  mice_launcher
  echo "[stage 2] $run  on $ind  epochs=$EPOCHS_SOC  $*"
  # shellcheck disable=SC2086
  $LAUNCH "$MICE_ROOT/train_mice.py" $data $ARCH_ARGS $DDP "$@" \
    --out-dir "$run" --skip-downstream \
    --individual-ckpt "$ind" --skip-individual-pretrain \
    --epochs-social "$EPOCHS_SOC" --social-subsample "$SUB_SOC" \
    --save-every "$SAVE_EVERY" $resume $EXTRA_ARGS
  [ -f "$final" ] || { echo "FATAL: stage 2 did not write $final"; return 1; }
}
