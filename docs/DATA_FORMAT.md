# Data format

MICE reads one JSON file per split per corpus, in the CalMS21 JSON layout.
This document is the complete contract; `tools/validate_mice_json.py` checks
every rule in it.

```
python tools/validate_mice_json.py --json data/mine_train.json \
    --dataset-name mycorpus --seq-len 64
```

Run that before launching anything. Most format problems are accepted by the
loader without an error but change what it reads.

---

## 1. File layout

```json
{
  "annotator-id_0": {
    "session_01": {
      "keypoints":   [[[[0.41, 0.52], ...]]],
      "annotations": [0, 0, 1, 2, ...],
      "metadata": {
        "vocab": {"other": 0, "sniff": 1, "mount": 2},
        "n_mice": 2,
        "keypoint_names": ["nose", "left_ear", "right_ear", "tail_base"],
        "mutually_exclusive": true
      }
    },
    "session_02": { ... }
  }
}
```

| field | shape / type | notes |
|---|---|---|
| top-level key | one string | Anything; `annotator-id_0` by convention. **Only the first key is read** — extra keys are silently ignored. |
| sequence key | string | One continuous recording. Not a clip: see §4. |
| `keypoints` | `(T, n_mice, n_kp, 2)` | float, normalised to `[0,1]`. `(T, n_mice, 2, n_kp)` is also accepted and transposed. |
| `annotations` | `(T,)` or `(T, n_labels)` | `(T,)` = integer class index per frame. `(T, n_labels)` = multi-hot. One row per frame, always. |
| `metadata.vocab` | `{name: index}` | Indices contiguous from 0. |
| `metadata.n_mice` | int | ≤ 4 (`N_MAX`). Inferred from the array if absent. |
| `metadata.keypoint_names` | list of `n_kp` strings | **Decides anatomy.** See §2. `bodypart_names` also accepted. |
| `metadata.mutually_exclusive` | bool | `true` = one label per frame, `false` = multi-label. |
| `metadata.macro_exclude` | list of vocab names | Optional. Labels that are not behaviours (e.g. a background class). Probes drop frames carrying none of the other labels and report macro-F1 over the other labels only. |

### Metadata is read from the first sequence only

`dataset/multi_dataset_loader.py` takes `keypoint_names`, `vocab`, `n_mice`,
`mutually_exclusive` and `macro_exclude` from whichever sequence happens to be first, then applies
them to every sequence in the file. A recording with a different skeleton or a
different label set does not get its own treatment — it gets misread. Put it in
a separate corpus. The validator flags divergent metadata as an error.

---

## 2. Keypoint names decide anatomy

Every corpus is projected into a shared 12-slot universal skeleton, defined by
the MABe 2022 mouse:

```
 0 nose           4 left_forepaw    8 right_hindpaw
 1 left_ear       5 right_forepaw   9 tail_base
 2 right_ear      6 mouse_center   10 mid_backend
 3 head_midpoint  7 left_hindpaw   11 tail_end
```

Each of your keypoints is placed at the universal slot its **name** matches,
via `KP_SYNONYMS` in `dataset/multi_dataset_loader.py`. This is a scatter, not
a reshape — slot 7 means "left hindpaw" in every corpus, which is what lets one
encoder read a 7-keypoint corpus and a 12-keypoint corpus in the same space.

Three consequences:

- **An unmatched name is dropped,** with a warning. A corpus whose names all
  fail to match trains on all-zero input. Check what the validator prints.
- **A zero-padded array is not the same as a scattered one.** If you place your
  keypoints at indices 0..n-1 and pad the rest, you get a scrambled animal.
  Supply names and let the loader scatter.
- **Two names mapping to one slot** means the later silently overwrites the
  earlier. The validator errors on this.

Already-handled synonyms include `l_ear`/`ear_left` → `left_ear`, `neck` →
`head_midpoint`, `body_center`/`centroid` → `mouse_center`, `left_hip`/`l_body`
/`lateral_left` → `left_hindpaw`, `tail_midpoint` → `mid_backend`. Add your own
to `KP_SYNONYMS` rather than renaming your data.

The approximations are real approximations: a shoulder mapped to a forepaw slot
is the closest available slot, not the same body part. The mapping is printed at
load time; read it once for your corpus.

---

## 3. Coordinates

Normalise to `[0,1]` yourself. The loader rescales anything whose maximum
absolute value exceeds 1.5, but:

- with a frame size registered in `_DATASET_IMG_SIZE` it divides x by W and y by
  H, which is correct;
- **without one it divides isotropically by the observed maximum** — aspect
  ratio survives, but the scale of your whole corpus is then set by its single
  largest outlier.

Keypoint reconstruction, the raw-keypoint fusion into the social stage, and the
pairwise distance loss are all scale-dependent, so every corpus should be on the
same `[0,1]` scale.

### `(0, 0)` means "absent"

The origin is the missing-data sentinel: `pad_keypoints_to_universal` zero-fills
unused animal slots and unmapped keypoints, and the SSL losses treat a
zero-valued keypoint as untracked. So:

- if your tracker writes `(0,0)` for a dropped detection, that is correct and
  nothing is needed;
- if the arena origin is a position an animal can genuinely occupy, those frames
  become bogus reconstruction targets. Shift the coordinate frame so no real
  keypoint lands on the origin.

The validator reports what fraction of your corpus sits exactly at the origin
and warns above `--zero-report-frac` (default 2%).

### Non-finite values

Interpolate or zero-fill NaN and inf before writing the JSON; NaN propagates
through the loss. The converter refuses to write non-finite coordinates.

---

## 4. Sequences are recordings, not clips

A sequence should be a **continuous recording**, as long as you have. The loader
slides a window of `--seq-len` frames over each one (step `--window-stride`), so:

- a sequence shorter than `--seq-len` yields no windows and is skipped without
  an error;
- the in-training probe's validation builder additionally keeps only the middle
  `seq_len//2` tokens of each chunk.

The validator warns when any sequence is too short and errors when more than a
quarter of your sequences are.

If your data only exists as short clips, either lower `--seq-len` or resample
the clips to reach it.

---

## 5. Writing the file

`tools/make_mice_json.py` is both a CLI and a library.

```python
from tools.make_mice_json import write_mice_json

write_mice_json(
    "data/mine_train.json",
    sequences={"session_01": (kps, labels)},   # (T,M,K,2) float, (T,) int
    keypoint_names=["nose", "left_ear", "right_ear", "tail_base"],
    vocab={"other": 0, "sniff": 1, "mount": 2},
    n_mice=2,
)
```

It validates shapes, vocabulary contiguity and finiteness at write time, and
optionally divides by a frame size (`image_size=(W, H)`).

From a directory of `.npz` files, each holding `keypoints` and `annotations`:

```bash
python tools/make_mice_json.py from-npz \
    --in-dir raw/train --out data/mine_train.json \
    --keypoint-names nose left_ear right_ear tail_base \
    --vocab other sniff mount
```

To get a working corpus with no data at all:

```bash
python tools/make_mice_json.py demo --out-dir data/demo
```

---

## 6. Registering a corpus for the in-training probe

The periodic probe fits a small classifier on labelled frames every
`--fprobe-every` epochs and reports downstream macro-F1 during pretraining. It
needs to know where your splits are:

```python
from utils.periodic_probe import register_corpus
register_corpus("mycorpus", "data/mine_train.json", "data/mine_test.json")
```

Paths resolve against `$MICE_DATA_ROOT` (default: the working directory). An
unregistered corpus is skipped with a printed `[probe] <name>: no split
registered` line; the run continues.

A corpus with fewer than 300 labelled validation frames is also skipped.
Corpora listed in `_HIGH_VARIANCE` in `utils/periodic_probe.py` (single
recording per split) are reported but excluded from the "robust" mean used for
checkpoint selection.
