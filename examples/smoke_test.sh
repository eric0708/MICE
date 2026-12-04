#!/usr/bin/env bash
# Five-minute end-to-end check on the synthetic demo corpus.
#
# Run this before any real training. It exercises the loader, the universal
# keypoint scatter, both pretraining stages, checkpoint writing and the
# in-training probe, and checks that a checkpoint was written.
#
# The demo corpus is synthetic (labels are a function of inter-animal
# distance); use it to verify the installation, not to measure behaviour.
set -euo pipefail
cd "$(dirname "$0")/.."

DATA=${DATA:-data/demo}
RUN=${RUN:-runs/smoke}

echo "=== 1/3  build the demo corpus ==="
python tools/make_mice_json.py demo --out-dir "$DATA" \
  --n-train 8 --n-test 3 --seq-frames 400

echo
echo "=== 2/3  validate it ==="
python tools/validate_mice_json.py --json "$DATA/demo_train.json" \
  --dataset-name demo --seq-len 64

echo
echo "=== 3/3  train both stages (5 + 5 epochs) ==="
python train_mice.py \
  --dataset multi \
  --multi-dataset-names demo \
  --multi-dataset-train-jsons "$DATA/demo_train.json" \
  --multi-dataset-test-jsons  "$DATA/demo_test.json" \
  --hidden-dim 32 --token-dim 48 --num-stages 3 --layers-per-stage 4 \
  --albert-heads 8 --d-model 96 --num-latents 16 --num-social-layers 2 \
  --seq-len 64 --window-size 3 --window-stride 1 \
  --local-window 3 --global-window -1 \
  --hoa-bins 32 --batch-size 32 \
  --epochs-individual 5 --epochs-social 5 \
  --skip-downstream --save-every 5 \
  --out-dir "$RUN"

echo
echo "=== checkpoints in $RUN ==="
ls -la "$RUN"/*.pt 2>/dev/null || { echo "FATAL: no checkpoint written"; exit 1; }
echo "SMOKE TEST PASSED"
