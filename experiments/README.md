# Reproducing the MICE experiments

This directory holds the scripts behind every MICE result in the paper. Each
section below names the table or figure it reproduces and gives the command.
Only MICE is evaluated here; the external baselines are not part of this
release.

```
experiments/
  common.py                  shared: checkpoint loading, corpora, embeddings, probe
  linear_probe.py            Table 1, Table 12 (and the probe for Tables 3, 4, 5, 13, 14, 19)
  segmentation.py            Table 2, Table 8
  kpms_segmentation.py       Table 9 (optional, needs keypoint-moseq)
  cross_dataset_transfer.py  Table 3
  fewshot.py                 Figure 3
  layerwise_probe.py         Figure 4 / Appendix H
  aggregate_by_n.py          Tables 10, 11
  social_geometry_probe.py   Table 15 / Appendix J.3
  latent_lift.py             Table 16 / Appendix J.4
  supervised_reference.py    Table 20 / Appendix J.7
  param_counts.py            Table 21
  inference_timing.py        Table 22
  launch/                    pretraining launchers (recipe.sh + one script per regime)
  corpora.example.txt        template corpus list
```

## Setup

**Corpora.** Convert each corpus to the MICE JSON format
([`docs/DATA_FORMAT.md`](../docs/DATA_FORMAT.md)) and list them in a corpus
file, one `NAME TRAIN_JSON TEST_JSON` line each (see
[`corpora.example.txt`](corpora.example.txt); relative paths resolve against
the file's directory). Every script accepts the corpora in any of three ways:

| flag | meaning |
|---|---|
| `--corpora-file FILE` | every corpus listed in FILE |
| `--corpus NAME TRAIN_JSON TEST_JSON` | one corpus, repeatable |
| `--datasets NAME ...` with `--data-root DIR` | names registered in `utils/periodic_probe.py` (`_SPLITS` / `register_corpus`), resolved under DIR (default `$MICE_DATA_ROOT`, else the working directory) |

The examples below use `CORPORA=experiments/corpora.txt` (your copy of the
template) and a combined model in `runs/mice`.

**Checkpoints.** `--ind-ckpt` is a stage-1 checkpoint
(`individual_encoder_epoch<N>.pt`), `--soc-ckpt` a stage-2 checkpoint
(`social_encoder_epoch<N>.pt`) trained on top of it. The encoders are always
rebuilt from the architecture saved in the checkpoints' `args` and loaded
strictly: every encoder tensor must load, or the script stops. Only the
self-supervised training heads may be absent. If `--ind-ckpt` is omitted, the
individual checkpoint recorded in the social checkpoint is used; if the social
checkpoint stores the frozen individual weights and they differ from
`--ind-ckpt`, the script stops.

**Device.** Scripts use CUDA when available; `--device cpu` forces the CPU.

## Shared protocol

All probing scripts use the geometry and probe in [`common.py`](common.py),
which follow `utils/periodic_probe.py`:

- The encoder emits one token per frame; token *t* of a chunk starting at
  frame *s* carries the label of frame *s+t*. Chunks are `seq_len` = 64 frames
  (the checkpoint's training length).
- Training data: `--n-train` (default 20,000) random-offset chunks per corpus;
  every token is a training example.
- Test data: every test frame is scored exactly once (chunks at stride 32,
  middle 32 tokens of each).
- Readouts (`trainer.social_trainer.fuse_embeddings`): `ind` = individual
  encoder, `soc` = social encoder, `ind+soc` = both concatenated; `_mean`
  averages over animals, `_cat` concatenates over animals. Animal slots are
  the corpus's own animal count.
- Probe: one hidden layer of 256 ReLU units on standardised features,
  class-balanced cross-entropy, AdamW (lr 1e-3, weight decay 1e-4), at most
  `--probe-epochs` (default 300) epochs with early stopping (patience 20) on
  macro-F1 over 15% of the training recordings held out; the test set is
  scored once. `--seeds` (default 0-4) re-draw the probe initialisation and the
  held-out recordings. Reported: macro-F1 (%), mean and standard deviation over
  seeds.
- Scored frames: the MABe22 corpora (`mabe22_goodkp_seg`, `mabe22_clips`) are
  probed on behaviour frames only. Frames with none of the four behaviours
  (`other`) are dropped from probe training, early stopping and test, and
  macro-F1 averages over `chases`, `huddles`, `oral_contact` and
  `oral_genital_contact`; a frame with several behaviours takes the first in
  that order. This applies to every corpus whose metadata lists
  `macro_exclude` labels. `--all-frames` (or `MICE_PROBE_ALL_FRAMES=1` for the
  in-training probe) scores every frame with `other` as a fifth class.
  Segmentation (section 2) always uses every frame.

## Pretraining

[`launch/recipe.sh`](launch/recipe.sh) holds the paper recipe (architecture:
3 stages x 4 layers, hidden 32 per stage, token 48, 8 heads, patch window 3 /
stride 1, attention windows growing 3 -> 64; social d_model 96, 16 latents,
2 social layers; HoA 32 bins; 500 + 500 epochs at pool fractions 0.05 / 0.1).
Each launcher reads `CORPORA_FILE` and trains with `train_mice.py`; runs resume
from their last checkpoint. Environment overrides: `PYTHON`, `EPOCHS_IND`,
`EPOCHS_SOC`, `SUB_IND`, `SUB_SOC`, `SAVE_EVERY`, `ARCH_ARGS`, `EXTRA_ARGS`.
With more than one visible GPU, training runs under `torchrun` with `--ddp`.

```bash
CORPORA_FILE=$CORPORA bash experiments/launch/pretrain_mice.sh runs/mice
# -> runs/mice/individual_encoder_epoch500.pt, runs/mice/social_encoder_epoch500.pt
IND=runs/mice/individual_encoder_epoch500.pt
SOC=runs/mice/social_encoder_epoch500.pt
```

---

## 1. Linear-probe classification — Table 1, Table 12

Macro-F1 per corpus for the six readouts `ind_mean`, `ind_cat`, `soc_mean`,
`soc_cat`, `ind+soc_mean`, `ind+soc_cat`, five probe seeds. Table 12 is the
CalMS21 row of the same output.

```bash
python experiments/linear_probe.py --ind-ckpt $IND --soc-ckpt $SOC \
    --corpora-file $CORPORA --out results/linear_probe_combined.json
```

The single-dataset regime of Table 1 probes each single-dataset model
(section 3) on its own corpus:

```bash
python experiments/linear_probe.py \
    --ind-ckpt runs/single_calms21/individual_encoder_epoch500.pt \
    --soc-ckpt runs/single_calms21/social_encoder_epoch500.pt \
    --corpus calms21 data/calms21_train.json data/calms21_test.json \
    --out results/linear_probe_single_calms21.json
```

`evaluate.py` at the repository root is a separate, window-level evaluator
(one majority label per 64-frame window, two-hidden-layer probe, one seed); it
does not implement this protocol.

## 2. Unsupervised segmentation — Table 2, Table 8; Keypoint-MoSeq — Table 9

Per test recording: display windows of 20 frames at stride 4, each embedded as
the token mean of its 64-frame context chunk; K-means with K=50; each cluster
mapped to its majority ground-truth class; ARI, NMI and Boundary-F1 (a
predicted change point counts if within 2 windows of a true one); averaged over
recordings and over 5 clustering seeds. Table 2 is the mean over the four
frame-labelled corpora, Table 8 the per-corpus breakdown.

```bash
python experiments/segmentation.py --ind-ckpt $IND --soc-ckpt $SOC \
    --corpus calms21 data/calms21_train.json data/calms21_test.json \
    --corpus crim13 data/crim13_train.json data/crim13_test.json \
    --corpus adaptablesnail data/adaptablesnail_train.json data/adaptablesnail_test.json \
    --corpus niftygoldfinch data/niftygoldfinch_train.json data/niftygoldfinch_test.json \
    --variants ind_cat ind+soc_cat ind+soc_mean --out results/segmentation.json
```

`--clustering dec --n-clusters 10` runs Deep Embedded Clustering (K-means
initialisation refined by self-training) instead of K-means.

**Keypoint-MoSeq (optional).** Requires `pip install keypoint-moseq` (JAX).
The script imports neither torch nor MICE, so it can run in its own
environment. Two protocols: `trainfit` (one model fitted on the training
recordings, applied to each test recording) and `per-recording` (one model per
test recording). Scoring is identical to `segmentation.py`, per animal; the
headline is the best animal per recording.

```bash
for P in trainfit per-recording; do
  python experiments/kpms_segmentation.py --protocol $P \
      --corpus calms21 data/calms21_train.json data/calms21_test.json \
      --out results/kpms/calms21_$P.json
done
```

`--dry-run` checks the data preparation without keypoint-moseq installed.

## 3. Cross-dataset transfer — Table 3

Train one model per corpus, then probe every model on every corpus. All models
share the universal keypoint space, so no input layer is retrained.

```bash
for C in calms21 crim13 adaptablesnail niftygoldfinch mouse_lockbox mabe22_goodkp_seg; do
  CORPORA_FILE=$CORPORA bash experiments/launch/single_dataset_pretrain.sh $C runs/single_$C
done
python experiments/cross_dataset_transfer.py \
    $(for C in calms21 crim13 adaptablesnail niftygoldfinch mouse_lockbox mabe22_goodkp_seg; do
        echo --source $C runs/single_$C/individual_encoder_epoch500.pt runs/single_$C/social_encoder_epoch500.pt; done) \
    --source combined $IND $SOC \
    --corpora-file $CORPORA --variants ind+soc_cat --out results/transfer.json
```

## 4. Few-shot label efficiency — Figure 3

Probe retrained on class-stratified subsamples of the training frames at
1, 5, 10, 25, 50 and 100 %, five seeds, full test set.

```bash
python experiments/fewshot.py --ind-ckpt $IND --soc-ckpt $SOC \
    --corpus calms21 data/calms21_train.json data/calms21_test.json \
    --corpus crim13 data/crim13_train.json data/crim13_test.json \
    --variant ind+soc_cat --out results/fewshot.json --plot results/fewshot.png
```

## 5. Layer-wise probing — Figure 4, Appendix H

16 depth points for the paper model: the output of each of the 12 ALBERT layer
iterations of the individual encoder, then Encode, Process 1, Process 2 and the
temporal attention of the social encoder, each social point read out through
Decode with its residual. Per-class F1 at every depth, five seeds.

```bash
python experiments/layerwise_probe.py --ind-ckpt $IND --soc-ckpt $SOC \
    --corpus calms21 data/calms21_train.json data/calms21_test.json \
    --n-train 5000 --out results/layerwise.json \
    --plot results/layerwise.png --plot-classes investigation attack mount
```

## 6. Train-time social ablation — Table 4; direct animal-to-animal attention — Table 13

Stage 2 is retrained on the shared, frozen stage-1 encoder under each arm, and
each arm is probed with the social encoder's input under the same condition
(both the probe's training and test inputs; the individual readout always sees
the real data). `nton` replaces the latent codebook with direct N-to-N
attention between animals (`--social-mode nton`).

| arm | training flag | probe condition |
|---|---|---|
| partners correct | `--partner-intervention none` | `intact` |
| partners mis-paired | `--partner-intervention shuffle` | `shuffle` |
| partners removed | `--partner-intervention mask` | `mask` |
| N-to-N attention | `--social-mode nton` | `intact` |

```bash
for ARM in none shuffle mask nton; do
  CORPORA_FILE=$CORPORA bash experiments/launch/social_ablation.sh $ARM runs/ablation_$ARM $IND
done
for ARM in none:intact shuffle:shuffle mask:mask nton:intact; do
  python experiments/linear_probe.py --ind-ckpt $IND \
      --soc-ckpt runs/ablation_${ARM%%:*}/social_encoder_epoch500.pt \
      --partner-condition ${ARM##*:} --variants ind_cat soc_cat ind+soc_cat \
      --corpora-file $CORPORA --out results/ablation_${ARM%%:*}.json
done
```

The probe-time shuffle pools all corpora passed, groups chunks by the number of
animals present and gives each chunk the partners of another chunk in its
group, as the training-time shuffle does across a batch.

## 7. Leave-one-dataset-out pretraining — Table 5

Pretrain on every corpus but one, then probe the held-out corpus; compare with
the combined model on the same corpus (section 1). Hold out only corpora whose
keypoints are covered by the remaining corpora.

```bash
CORPORA_FILE=$CORPORA bash experiments/launch/lodo_pretrain.sh calms21 runs/lodo_calms21
python experiments/linear_probe.py \
    --ind-ckpt runs/lodo_calms21/individual_encoder_epoch500.pt \
    --soc-ckpt runs/lodo_calms21/social_encoder_epoch500.pt \
    --corpus calms21 data/calms21_train.json data/calms21_test.json \
    --out results/lodo_calms21.json
```

## 8. Results by animal count — Tables 10, 11

Regroups linear-probe outputs by N. Corpora whose recordings mix group sizes
are split by the number of animals present in each test chunk; N=1 uses
`ind_cat`.

```bash
python experiments/aggregate_by_n.py \
    --result combined=results/linear_probe_combined.json \
    --variant ind+soc_cat --out results/by_n.json
```

Pass one `--result LABEL=FILE` per model to compare (e.g. a merged
single-dataset result as a second row).

## 9. Stage-1 loss-weight sweep — Table 14

Retrain stage 1 with other weights on the HoA and keypoint-reconstruction
losses, then probe `ind_cat`.

```bash
for V in rec0p00 rec0p03 rec0p10 rec0p30 rec1p00 reconly; do
  CORPORA_FILE=$CORPORA bash experiments/launch/stage1_loss_sweep.sh $V runs/sweep_$V
  python experiments/linear_probe.py --ind-ckpt runs/sweep_$V/individual_encoder_epoch500.pt \
      --variants ind_cat --corpora-file $CORPORA --out results/sweep_$V.json
done
```

`custom` with `HOA_W=... KPR_W=...` sets arbitrary weights.

## 10. Relational geometry — Table 15, Appendix J.3

Ridge regression (R^2) of six per-frame quantities (inter-animal distance,
relative body orientation, approach rate, partner speed, focal speed, focal
body spread) from `ind_cat` vs `soc_cat`.

```bash
python experiments/social_geometry_probe.py --ind-ckpt $IND --soc-ckpt $SOC \
    --corpus calms21 data/calms21_train.json data/calms21_test.json \
    --out results/social_geometry.json
```

## 11. Per-latent lift — Table 16, Appendix J.4

For each latent after Encode, the 100 test frames with the largest activation
norm; lift = P(class | top-100) / P(class).

```bash
python experiments/latent_lift.py --ind-ckpt $IND --soc-ckpt $SOC \
    --corpus calms21 data/calms21_train.json data/calms21_test.json \
    --corpus crim13 data/crim13_train.json data/crim13_test.json \
    --top-k 100 --out results/latent_lift.json --plot-dir results/latent_lift
```

## 12. Vanilla-transformer individual encoder — Table 19, Appendix J.6

One stage of 12 layers with full attention in every layer, hidden 96 (the same
output width as MICE's 3 x 32). Compare its `ind_cat` with the MICE stage-1
checkpoint at the same epoch.

```bash
CORPORA_FILE=$CORPORA bash experiments/launch/vanilla_pretrain.sh runs/vanilla
for M in runs/vanilla runs/mice; do
  python experiments/linear_probe.py --ind-ckpt $M/individual_encoder_epoch500.pt \
      --variants ind_cat --corpora-file $CORPORA --out results/vanilla_cmp_$(basename $M).json
done
```

## 13. Supervised end-to-end reference — Table 20, Appendix J.7

The MICE individual encoder architecture (read from `--arch-ckpt`, weights not
loaded), randomly initialised and trained end to end with labels on the same
data and test frames as the probe.

```bash
for C in calms21 crim13 adaptablesnail niftygoldfinch mouse_lockbox mabe22_goodkp_seg; do
  python experiments/supervised_reference.py --arch-ckpt $IND \
      --corpus $C data/${C}_train.json data/${C}_test.json \
      --seed 0 --out results/supervised/$C.json
done
```

## 14. Parameter counts — Table 21; inference timing — Table 22

Parameters of the inference encoders (training heads reported separately and
excluded from the MICE total); latency for batches of 32 clips x 64 frames,
200 timed iterations after 20 warm-up, N = 1..4 animals.

```bash
python experiments/param_counts.py --ind-ckpt $IND --soc-ckpt $SOC --out results/param_counts.json
python experiments/inference_timing.py --ind-ckpt $IND --soc-ckpt $SOC \
    --device cuda --batch 32 --iters 200 --warmup 20 --n-mice 1 2 3 4 \
    --out results/inference_timing.json
```

---

## Checking the pipeline on synthetic data

Every script runs end to end on the demo corpus (numbers from it mean nothing):

```bash
python tools/make_mice_json.py demo --out-dir /tmp/mice_demo --n-train 6 --n-test 3 --seq-frames 400
printf "demo /tmp/mice_demo/demo_train.json /tmp/mice_demo/demo_test.json\n" > /tmp/mice_demo/corpora.txt
CORPORA_FILE=/tmp/mice_demo/corpora.txt EPOCHS_IND=2 EPOCHS_SOC=2 SUB_IND=0.3 SUB_SOC=0.3 \
  SAVE_EVERY=1 bash experiments/launch/pretrain_mice.sh /tmp/mice_demo/run
python experiments/linear_probe.py \
    --ind-ckpt /tmp/mice_demo/run/individual_encoder_epoch2.pt \
    --soc-ckpt /tmp/mice_demo/run/social_encoder_epoch2.pt \
    --corpora-file /tmp/mice_demo/corpora.txt --n-train 200 --seeds 0 \
    --probe-epochs 5 --out /tmp/mice_demo/linear_probe.json
```
