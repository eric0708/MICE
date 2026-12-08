# MICE: Multi-animal Interaction Context Encoder

[![arXiv](https://img.shields.io/badge/arXiv-2611.11644-b31b1b.svg)](https://arxiv.org/abs/2611.11644)

A hierarchical self-supervised foundation model for mouse behavior from pose.

MICE pretrains jointly on six mouse-pose corpora (one to four mice, 7 to 27
keypoints per mouse) mapped into a shared 12-keypoint vocabulary. It has two
stages:

- **Individual encoder** (`model/progressive_attention_model.py`): each mouse's
  pose sequence is patched into tokens and passed through three ALBERT-style
  transformer stages whose attention windows widen with depth. The three stage
  outputs are concatenated into a 96-dimensional embedding per mouse per frame.
  Trained with two histogram-of-activities (HoA) losses and span-masked
  keypoint reconstruction.
- **Social encoder** (`model/social_encoder.py`): the frozen individual
  embedding of every mouse is fused with its raw keypoints and passed through a
  Perceiver with a learned latent codebook (16 latents) that attends across
  animals, so one checkpoint serves any number of mice. Trained with pairwise
  HoA and pairwise-distance losses.

Paper: [*MICE: Multi-animal Interaction Context Encoder — A Hierarchical
Foundation Model for Mouse Behavior*](https://arxiv.org/abs/2611.11644),
NeurIPS 2026 ([PDF](https://arxiv.org/pdf/2611.11644)).

---

## Contents

1. [Repository layout](#repository-layout)
2. [Installation](#installation)
3. [Pretrained weights](#pretrained-weights)
4. [Datasets: download and preprocessing](#datasets-download-and-preprocessing)
5. [Quick check on synthetic data](#quick-check-on-synthetic-data)
6. [Training](#training)
7. [Testing and paper experiments](#testing-and-paper-experiments)
8. [Using your own data](#using-your-own-data)
9. [Citation](#citation)

---

## Repository layout

```
MICE/
  train_mice.py              two-stage pretraining (individual, then social)
  mice_pipeline.py           single-corpus data loading helpers used by train_mice.py
  evaluate.py                per-window probe for MICE and the Progressive / Multiscale ablations
  model/                     individual encoder, social encoder, ablation backbones
  trainer/social_trainer.py  training loops and self-supervised losses for both stages
  dataset/                   multi-corpus loader, universal keypoint space, social dataset
  utils/                     in-training probe, metrics, logging
  visualization/             embedding / prediction visualisation helpers
  weights/                   released pretrained checkpoints
  data_prep/                 download instructions and converters for the six corpora
  experiments/               scripts reproducing every MICE experiment in the paper
  tools/                     write and validate corpora in the MICE JSON format
  examples/                  smoke test and the six-corpus pretraining script
  docs/DATA_FORMAT.md        the corpus JSON format
```

---

## Installation

```bash
git clone https://github.com/eric0708/MICE.git && cd MICE
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Python 3.9+ and PyTorch 2.0+. A GPU is needed for pretraining at full scale;
the smoke test and the experiment scripts also run on CPU.

Optional packages:

| package | needed for |
|---|---|
| `wandb` | `--wandb` logging in `train_mice.py` |
| `transformers` | the Multiscale ablation backbone (`model/model.py`) |
| [`bams`](https://github.com/nerdslab/bams) | single-corpus training on the cached MABe22 layout (`--dataset mabe`) |
| `keypoint-moseq` | the Keypoint-MoSeq comparison (`experiments/kpms_segmentation.py`) |
| `pyarrow pandas tables opencv-python` | the data converters in `data_prep/` |

---

## Pretrained weights

`weights/` contains the combined six-corpus model:

| file | contents | inference parameters |
|---|---|---|
| `weights/mice_individual_encoder.pt` | individual encoder | 159,712 |
| `weights/mice_social_encoder.pt` | social encoder + input projection (also stores a copy of the frozen individual encoder) | 423,552 |

Both files store the training arguments under `args`, so the architecture is
rebuilt from the checkpoint itself. They are a matched pair: the social encoder
was trained on top of exactly this individual encoder.

**Training configuration.** Six corpora (CalMS21, CRIM13, AdaptableSnail,
NiftyGoldfinch, MouseLockbox, MABe22), architecture as in the paper (3 stages ×
4 layers, hidden 32 per stage, token 48, 8 heads, patch window 3 / stride 1,
16 latents, 2 social layers, 32 HoA bins, 64-frame sequences). Stage 1 ran for
3000 epochs at a 5% pool fraction per epoch; the stage-1 checkpoint was
selected by downstream probe (epoch 2000), and the social encoder is epoch
500 of the social stage trained on top of it. This is a longer schedule than
the 500 + 500 epochs used for the comparisons in the paper, so numbers measured
with these weights can differ from the paper's tables. For MABe22 this model
was pretrained on `mabe22_full` (full, unlabelled MABe22 recordings tracked
with a multi-mouse DeepLabCut model) rather than the labelled event-clip corpus
`mabe22_goodkp_seg`; see [Datasets](#datasets-download-and-preprocessing).

**Loading.**

```python
import torch
from experiments.common import load_mice, encode, readout

ind, soc, cfg = load_mice("weights/mice_individual_encoder.pt",
                          "weights/mice_social_encoder.pt", device="cpu")

# chunks: (C, T=64, A, 12, 2) keypoints in the universal 12-slot space, as
# produced by the multi-corpus loader (docs/DATA_FORMAT.md); A = number of mice.
E = encode(ind, soc, chunks, device="cpu")     # {"ind": (C, A, 64, 96), "soc": (C, A, 64, 96)}
X = readout(E, "ind+soc_cat")                  # (C, 64, A * 192), one row per frame
```

`load_mice` rebuilds both encoders from the saved `args` and loads them
strictly: it stops if any encoder tensor is missing or has the wrong shape
(only the self-supervised training heads may be skipped).

Readouts used throughout the code: `ind` = individual encoder, `soc` = social
encoder, `ind+soc` = both concatenated; `_cat` concatenates the per-animal
vectors, `_mean` averages them.

---

## Datasets: download and preprocessing

The six corpora of the training set are built from public downloads.
[`data_prep/README.md`](data_prep/README.md) gives the download source, licence,
expected raw layout and converter for each one;
the converters reproduce the reference corpora byte-for-byte and
`data_prep/reference_checksums.txt` lets you check.

| corpus name | mice | keypoints | source |
|---|---|---|---|
| `calms21` | 2 | 7 | [CalMS21](https://data.caltech.edu/records/s0vdx-0k302), task 1 |
| `crim13` | 2 | 7 | CRIM13 track of the [MABe 2025 Kaggle challenge](https://kaggle.com/competitions/MABe-mouse-behavior-detection) |
| `adaptablesnail` | 3–4 | 10 | AdaptableSnail track, MABe 2025 |
| `niftygoldfinch` | 2 | per sequence | NiftyGoldfinch track, MABe 2025 |
| `mouse_lockbox` | 1 | 27 (12 used) | [Mouse Lockbox](https://doi.org/10.14279/depositonce-23850), pose from DeepLabCut SuperAnimal |
| `mabe22_goodkp_seg` | 3 | 12 | [MABe22 mouse triplets](https://data.caltech.edu/records/rdsa8-rde65), video release; quality-filtered event clips (**default MABe22 corpus**) |
| `mabe22_clips` | 3 | 12 | [MABe22 mouse triplets](https://data.caltech.edu/records/rdsa8-rde65), keypoint release; unfiltered event clips |
| `mabe22_full` | 3 | 12 | MABe22 mouse-triplet videos, full recordings tracked with a multi-mouse DeepLabCut model; unlabelled |

MABe22 has three versions:

- **`mabe22_goodkp_seg`** (default) — labelled event clips from the MABe22
  video release, built from the public CaltechDATA files. Only frames where all
  three mice are well tracked are kept (all 12 keypoints present, plausible body
  length, no position jumps; short gaps of up to 8 frames bridged), clips are cut
  from those stretches without padding, and clips containing only `huddles` are
  reduced. 118,153 train / 50,699 test frames. This is the MABe22 corpus of the
  six-corpus training set and of MABe22 evaluation. Probes score MABe22 on
  behaviour frames only (frames labelled only `other` are dropped; macro-F1
  over the four behaviours); see the shared protocol in
  [`experiments/README.md`](experiments/README.md).
- **`mabe22_clips`** — labelled event clips from the MABe22 keypoint release,
  without quality filtering (518,264 train / 217,809 test frames).
- **`mabe22_full`** — the MABe22 corpus the released weights were pretrained
  on; full recordings with no labels (pretraining only). Its keypoints come from
  a separate DeepLabCut tracking of the MABe22 videos, so it cannot be rebuilt
  from the public MABe22 download; the two JSON files are distributed in
  `data_prep/mabe22_full_data/`.

With the downloads arranged as described in `data_prep/README.md`:

```bash
bash data_prep/prepare_all.sh /path/to/raw /path/to/corpora
```

This converts every corpus to `<corpus>_{train,test}.json`, validates each
file with `tools/validate_mice_json.py`, and compares checksums with the
reference. `mabe22_full` is unpacked from the bundled copy in
`data_prep/mabe22_full_data/`. Point the in-training probe and the experiment
scripts at the output directory:

```bash
export MICE_DATA_ROOT=/path/to/corpora
```

---

## Quick check on synthetic data

```bash
bash examples/smoke_test.sh
```

Builds a small synthetic two-mouse corpus, validates it, and trains both
stages for a few epochs on CPU or GPU. It ends with `SMOKE TEST PASSED` and
writes checkpoints to `runs/smoke/`. The synthetic data only checks that the
installation works.

---

## Training

Everything is driven by `train_mice.py`.

**Released-checkpoint configuration** (3000 stage-1 epochs, probe-selected
stage-1 encoder, then the social stage):

```bash
DATA=/path/to/corpora bash examples/pretrain_sixcorpus.sh
# with the exact MABe22 corpus of the released weights:
DATA=/path/to/corpora MABE22=mabe22_full bash examples/pretrain_sixcorpus.sh
```

**Paper comparison configuration** (500 + 500 epochs), used by every
pretraining experiment in `experiments/`:

```bash
# corpus list: one 'NAME TRAIN_JSON TEST_JSON' line per corpus
sed "s#data/#$MICE_DATA_ROOT/#g" experiments/corpora.example.txt > experiments/corpora.txt
CORPORA_FILE=experiments/corpora.txt bash experiments/launch/pretrain_mice.sh runs/mice
```

Both scripts resume from the latest epoch checkpoint when restarted and use
all visible GPUs (`torchrun` + `--ddp`) when more than one is present.

**Direct invocation.** Corpora are passed as three parallel lists:

```bash
python train_mice.py --dataset multi \
  --multi-dataset-names calms21 crim13 \
  --multi-dataset-train-jsons $MICE_DATA_ROOT/calms21_train.json $MICE_DATA_ROOT/crim13_train.json \
  --multi-dataset-test-jsons  $MICE_DATA_ROOT/calms21_test.json  $MICE_DATA_ROOT/crim13_test.json \
  --hidden-dim 32 --token-dim 48 --num-stages 3 --layers-per-stage 4 --albert-heads 8 \
  --d-model 96 --num-latents 16 --num-social-layers 2 \
  --seq-len 64 --window-size 3 --window-stride 1 --local-window 3 --global-window -1 \
  --hoa-bins 32 --batch-size 256 \
  --epochs-individual 500 --epochs-social 500 \
  --pretrain-subsample 0.05 --social-subsample 0.1 \
  --skip-downstream --out-dir runs/mine
```

Main options:

| flag | meaning |
|---|---|
| `--hidden-dim`, `--num-stages` | per-stage width and number of stages; embedding dim = product (96) |
| `--layers-per-stage`, `--albert-heads`, `--token-dim` | individual-encoder depth, heads and patch-embedding width |
| `--window-size`, `--window-stride` | patching window and token stride |
| `--local-window`, `--global-window` | first-layer attention window and last-layer window (≤ 0 = full sequence) |
| `--d-model`, `--num-latents`, `--num-social-layers` | social encoder width (must equal the embedding dim), latents, Perceiver layers |
| `--hoa-bins`, `--hoa-weight`, `--kp-recon-weight` | HoA histogram bins and stage-1 loss weights |
| `--mask-frac`, `--mask-min-span`, `--mask-max-span` | stage-1 span masking (`*-social` for stage 2) |
| `--pretrain-subsample`, `--social-subsample` | fraction of the chunk pool used per epoch in each stage |
| `--social-mode {perceiver,nton,solo}` | Perceiver latents, direct animal-to-animal attention, or no cross-animal attention |
| `--partner-intervention` | train the social stage with correct, mis-paired or removed partners |
| `--individual-ckpt` + `--skip-individual-pretrain` | train only the social stage on an existing individual encoder |
| `--skip-social-training` | train only the individual encoder |
| `--fprobe-every N` | run the in-training downstream probe every N epochs (corpora resolved under `$MICE_DATA_ROOT`) |
| `--save-every N` | epoch-checkpoint interval |

Each stage writes into `--out-dir`:
`{individual,social}_encoder_epoch<N>.pt` every `--save-every` epochs,
`*_latest.pt`, `*_final.pt`, `*_best.pt` (lowest training loss) and, when the
in-training probe is enabled, `*_bestprobe.pt` (highest probe macro-F1).
Probe records are appended to `fprobe_history.jsonl`.

**Single-dataset pretraining** (each corpus on its native skeleton) uses
`--dataset calms21`, `crim13`, `mouse_lockbox` or `mabe_json` (any MABe22
corpus JSON, e.g. `mabe22_goodkp_seg_*.json`); see
`experiments/launch/single_dataset_pretrain.sh`.

---

## Testing and paper experiments

[`experiments/README.md`](experiments/README.md) documents one script per
experiment in the paper, each with the table or figure it reproduces and the
exact command. All scripts rebuild the encoders from the checkpoint `args`,
load them strictly, and take corpora via `--datasets NAME ...` (resolved under
`$MICE_DATA_ROOT`), `--corpus NAME TRAIN TEST`, or `--corpora-file FILE`.

| paper | script |
|---|---|
| Table 1, Table 12 — frozen-embedding probe, readout variants | `experiments/linear_probe.py` |
| Table 2, Table 8 — unsupervised segmentation | `experiments/segmentation.py` |
| Table 9 — Keypoint-MoSeq comparison | `experiments/kpms_segmentation.py` |
| Table 3 — cross-dataset transfer | `experiments/cross_dataset_transfer.py`, `launch/single_dataset_pretrain.sh` |
| Figure 3 — label efficiency | `experiments/fewshot.py` |
| Figure 4, Appendix H — layer-wise probing | `experiments/layerwise_probe.py` |
| Table 4, Table 13 — social-stage ablations | `experiments/launch/social_ablation.sh` + `linear_probe.py` |
| Table 5 — leave-one-dataset-out | `experiments/launch/lodo_pretrain.sh` + `linear_probe.py` |
| Tables 10, 11 — results by animal count | `experiments/aggregate_by_n.py` |
| Table 14 — stage-1 loss weights | `experiments/launch/stage1_loss_sweep.sh` |
| Table 15 — relational geometry | `experiments/social_geometry_probe.py` |
| Table 16 — per-latent lift | `experiments/latent_lift.py` |
| Table 19 — vanilla-transformer encoder | `experiments/launch/vanilla_pretrain.sh` |
| Table 20 — supervised reference | `experiments/supervised_reference.py` |
| Table 21, Table 22 — parameters, inference time | `experiments/param_counts.py`, `experiments/inference_timing.py` |

For example, probing the released weights on all six corpora:

```bash
python experiments/linear_probe.py \
  --ind-ckpt weights/mice_individual_encoder.pt \
  --soc-ckpt weights/mice_social_encoder.pt \
  --datasets calms21 crim13 adaptablesnail niftygoldfinch mouse_lockbox mabe22_goodkp_seg \
  --out results/linear_probe.json
```

`evaluate.py` is a separate per-window evaluator (one majority label per
window) that also accepts checkpoints of the Progressive and Multiscale
ablation architectures (`--progressive-ckpt`, `--multiscale-ckpt`).

The external baselines (BAMS, TBERT, hBehaveMAE, PointNet) are not part of
this repository.

---

## Using your own data

Corpora are JSON files in a CalMS21-style layout, one per split;
[`docs/DATA_FORMAT.md`](docs/DATA_FORMAT.md) is the full specification.
Keypoint **names** decide the universal slot each keypoint is placed in, so
they must be supplied (or be one of the built-in corpus names).

```bash
# write a corpus from per-recording .npz files
python tools/make_mice_json.py from-npz --in-dir raw/train --out data/mine_train.json \
  --keypoint-names nose left_ear right_ear tail_base --vocab other sniff mount
# check it before training
python tools/validate_mice_json.py --json data/mine_train.json --dataset-name mine --seq-len 64
```

To include the corpus in the in-training probe, register it before training
(paths relative to `$MICE_DATA_ROOT`):

```python
from utils.periodic_probe import register_corpus
register_corpus("mine", "mine_train.json", "mine_test.json")
```

---

## Citation

```bibtex
@inproceedings{su2026mice,
  title     = {{MICE}: Multi-animal Interaction Context Encoder --- A Hierarchical Foundation Model for Mouse Behavior},
  author    = {Su, Yen-Shuo and Li, Weihan and Wu, Anqi},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026},
  url       = {https://arxiv.org/abs/2611.11644}
}
```

The code is released under the MIT License (`LICENSE`). The re-estimated
Mouse Triplet pose in `data_prep/mabe22_full_data/` is distributed separately
under CC BY-NC-SA, the license of MABe22.
