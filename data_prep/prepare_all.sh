#!/usr/bin/env bash
# Convert the six raw corpora into the JSON files MICE trains and evaluates on,
# validate each one, and compare it against reference_checksums.txt.
#
#   data_prep/prepare_all.sh <RAW_ROOT> <OUT_ROOT>
#
# Expected raw layout (see data_prep/README.md for where each piece comes from):
#
#   <RAW_ROOT>/calms21/task1_classic_classification.zip
#   <RAW_ROOT>/mabe2025/train.csv
#   <RAW_ROOT>/mabe2025/train_tracking/{CRIM13,AdaptableSnail,NiftyGoldfinch}/*.parquet
#   <RAW_ROOT>/mabe2025/train_annotation/{CRIM13,AdaptableSnail,NiftyGoldfinch}/*.parquet
#   <RAW_ROOT>/mouse_lockbox/mlb-labeled-mouse291.tar
#   <RAW_ROOT>/mouse_lockbox/mlb-labeled-mouse324.tar
#   <RAW_ROOT>/mabe22/mouse_triplet_test.npy        (or submission_data.npy)
#   <RAW_ROOT>/mabe22/mouse_triplets_test_labels.npy
#   <RAW_ROOT>/mabe22_video/mouse_submission_keypoints.npy
#   <RAW_ROOT>/mabe22_video/mouse_submission_labels.npy
#   <RAW_ROOT>/mabe22_full/{train,test}/<video_id>.pt  (optional MABe22 window cache; when
#                                                    absent, mabe22_full is unpacked from
#                                                    data_prep/mabe22_full_data/)
#
# Output: <OUT_ROOT>/<corpus>_{train,test}.json for corpus in calms21 crim13
# adaptablesnail niftygoldfinch mouse_lockbox mabe22_clips mabe22_goodkp_seg
# mabe22_full. The six-corpus pretraining set uses mabe22_goodkp_seg, the
# quality-filtered MABe22 event clips; mabe22_clips is the unfiltered version;
# mabe22_full is the full-recording MABe22 version the released checkpoint was
# trained on.
#
# Environment variables:
#   PYTHON            interpreter for the converters (default: python)
#   CORPORA           space-separated subset to build (default: all eight)
#   LOCKBOX_POSE_DIR  directory of existing DeepLabCut pose files for the lockbox;
#                     when set, DeepLabCut is not run
#   LOCKBOX_WORK_DIR  where lockbox videos, labels and pose are written
#                     (default: <OUT_ROOT>/mouse_lockbox_work)
#   SEQ_LEN           training window length the validator checks against (default: 64)
set -uo pipefail

if [ $# -ne 2 ]; then
  sed -n '2,37p' "$0"; exit 2
fi
mkdir -p "$2"
RAW=$(cd "$1" && pwd) || { echo "no such raw directory: $1"; exit 2; }
OUT=$(cd "$2" && pwd)
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
PY=${PYTHON:-python}
CORPORA=${CORPORA:-"calms21 crim13 adaptablesnail niftygoldfinch mouse_lockbox mabe22_clips mabe22_goodkp_seg mabe22_full"}
SEQ_LEN=${SEQ_LEN:-64}

want() { [[ " $CORPORA " == *" $1 "* ]]; }
FAILED=()
SKIPPED=()

run() {  # run <label> <command...>; record a failure without stopping
  local label=$1
  echo; echo "=== $label"
  shift
  "$@" || FAILED+=("$label")
}

# ---------------- conversion ----------------
want calms21 && run "convert calms21" \
  "$PY" "$HERE/prep_calms21.py" --raw-dir "$RAW/calms21" --out-dir "$OUT"

want crim13 && run "convert crim13" \
  "$PY" "$HERE/prep_crim13.py" --raw-dir "$RAW/mabe2025" --out-dir "$OUT"

LABS=()
want adaptablesnail && LABS+=(AdaptableSnail)
want niftygoldfinch && LABS+=(NiftyGoldfinch)
if [ ${#LABS[@]} -gt 0 ]; then
  run "convert ${LABS[*]}" \
    "$PY" "$HERE/prep_mabe2025.py" --raw-dir "$RAW/mabe2025" --out-dir "$OUT" --labs "${LABS[@]}"
fi

if want mouse_lockbox; then
  LB_ARGS=(--raw-dir "$RAW/mouse_lockbox" --out-dir "$OUT"
           --work-dir "${LOCKBOX_WORK_DIR:-$OUT/mouse_lockbox_work}")
  if [ -n "${LOCKBOX_POSE_DIR:-}" ]; then
    LB_ARGS+=(--skip-pose --pose-dir "$LOCKBOX_POSE_DIR")
  fi
  run "convert mouse_lockbox" "$PY" "$HERE/prep_mouse_lockbox.py" "${LB_ARGS[@]}"
fi

want mabe22_clips && run "convert mabe22_clips" \
  "$PY" "$HERE/prep_mabe22_clips.py" --raw-dir "$RAW/mabe22" --out-dir "$OUT"

want mabe22_goodkp_seg && run "convert mabe22_goodkp_seg" \
  "$PY" "$HERE/prep_mabe22_goodkp.py" --raw-dir "$RAW/mabe22_video" --out-dir "$OUT"

if want mabe22_full; then
  if [ -d "$RAW/mabe22_full" ]; then
    run "convert mabe22_full" \
      "$PY" "$HERE/prep_mabe22_full.py" --raw-dir "$RAW/mabe22_full" --out-dir "$OUT"
  elif [ -f "$HERE/mabe22_full_data/mabe22_full_train.json.gz" ]; then
    echo; echo "=== unpack mabe22_full from data_prep/mabe22_full_data/"
    for _s in train test; do
      gunzip -c "$HERE/mabe22_full_data/mabe22_full_${_s}.json.gz" > "$OUT/mabe22_full_${_s}.json" \
        || FAILED+=("unpack mabe22_full $_s")
    done
  else
    echo; echo "=== skip mabe22_full: no window cache at $RAW/mabe22_full and no bundled copy"
    SKIPPED+=(mabe22_full)
  fi
fi

# ---------------- validation ----------------
# Every corpus must pass tools/validate_mice_json.py. For corpora whose keypoint
# names come from the loader's built-in list (calms21, crim13) or whose names
# share universal slots (mouse_lockbox), the number of distinct universal slots
# the loader fills is also checked.

expected_slots() {
  case "$1" in
    calms21|crim13) echo 7 ;;
    mouse_lockbox)  echo 12 ;;
    *)              echo "" ;;
  esac
}

loader_check() {  # loader_check <name> <json> <expected distinct slots>
  (cd "$ROOT" && "$PY" -c "
import sys
from pathlib import Path
from dataset.multi_dataset_loader import load_calms21_json_spec
_, spec = load_calms21_json_spec(Path(sys.argv[2]), sys.argv[1])
slots = sorted(set(u for u in spec.kp_mapping if u >= 0))
print(f'  loader fills {len(slots)} universal slots for {sys.argv[1]}: {slots}')
sys.exit(0 if len(slots) == int(sys.argv[3]) else 1)
" "$1" "$2" "$3")
}

BUILT=""
for name in $CORPORA; do
  [[ " ${SKIPPED[*]:-} " == *" $name "* ]] || BUILT="$BUILT $name"
done

for name in $BUILT; do
  for split in train test; do
    f="$OUT/${name}_${split}.json"
    [ -f "$f" ] || { echo "MISSING $f"; FAILED+=("missing $name $split"); continue; }
    echo; echo "=== validate $name $split"
    (cd "$ROOT" && "$PY" tools/validate_mice_json.py --json "$f" \
       --dataset-name "$name" --seq-len "$SEQ_LEN") || FAILED+=("validate $name $split")
    slots=$(expected_slots "$name")
    if [ -n "$slots" ]; then
      loader_check "$name" "$f" "$slots" || FAILED+=("loader check $name $split")
    fi
  done
done

# ---------------- checksums ----------------
echo; echo "=== checksums against the published corpus"
[ -n "$BUILT" ] && "$PY" "$HERE/check_checksums.py" --out-dir "$OUT" --names $BUILT

echo
if [ ${#FAILED[@]} -gt 0 ]; then
  echo "FAILED steps:"; printf '  %s\n' "${FAILED[@]}"; exit 1
fi
[ ${#SKIPPED[@]} -gt 0 ] && echo "Skipped (input not present): ${SKIPPED[*]}"
echo "All conversions and validations passed. Corpora in $OUT"
