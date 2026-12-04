"""Shared helpers for the MICE data-preparation converters.

Every converter in this directory writes the CalMS21-style JSON described in
`docs/DATA_FORMAT.md`:

    {"annotator-id_0": {"<seq_id>": {"keypoints": ..., "annotations": ...,
                                     "metadata": {...}}}}

The functions here are deliberately byte-stable: the split and the JSON
serialisation must be identical from run to run, because the published
checkpoint was trained on one specific split of each corpus and
`reference_checksums.txt` pins the exact output files.
"""
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Dict, FrozenSet, List, Set, Tuple

ANNOTATOR_KEY = "annotator-id_0"


def stratified_split(
    seq_ids: List[str],
    label_sets: Dict[str, Set[int]],
    test_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[List[str], List[str]]:
    """Recording-level train/test split that keeps every label in both splits.

    Sequences are grouped by the exact set of labels they contain. Each group is
    shuffled with a `random.Random(seed)` stream and `round(n * test_ratio)`
    (at least 1) of its members go to test; a group of one goes to train. Then,
    for any label absent from test, one randomly chosen train sequence carrying
    it is moved to test, and vice versa for labels absent from train.

    The group iteration order is `sorted()` over (frozenset, list) pairs, and the
    RNG is consumed group by group, so the result depends on the input order of
    `seq_ids`; callers pass them sorted.
    """
    rng = random.Random(seed)
    groups: Dict[FrozenSet[int], List[str]] = {}
    for sid in seq_ids:
        key = frozenset(label_sets[sid])
        groups.setdefault(key, []).append(sid)

    train: List[str] = []
    test: List[str] = []
    for _key, seqs in sorted(groups.items()):
        shuffled = list(seqs)
        rng.shuffle(shuffled)
        if len(shuffled) == 1:
            train.extend(shuffled)
        else:
            n_test = max(1, round(len(shuffled) * test_ratio))
            test.extend(shuffled[:n_test])
            train.extend(shuffled[n_test:])

    all_labels = set(c for s in seq_ids for c in label_sets[s])

    # move one sequence into test for each label that test lacks
    for ci in all_labels - set(c for s in test for c in label_sets[s]):
        candidates = [s for s in train if ci in label_sets[s]]
        if candidates:
            rng.shuffle(candidates)
            moved = candidates[0]
            train.remove(moved)
            test.append(moved)

    # move one sequence into train for each label that train lacks
    for ci in all_labels - set(c for s in train for c in label_sets[s]):
        candidates = [s for s in test if ci in label_sets[s] and len(test) > 1]
        if candidates:
            rng.shuffle(candidates)
            moved = candidates[0]
            test.remove(moved)
            train.append(moved)

    return sorted(train), sorted(test)


def dump_json(sequences: Dict[str, dict], out_path: Path,
              allow_nan: bool = True) -> float:
    """Write `{ANNOTATOR_KEY: sequences}` with `json.dump` defaults.

    Returns the file size in MB. The default separators are kept so the output
    is byte-comparable with `reference_checksums.txt`.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({ANNOTATOR_KEY: sequences}, f, allow_nan=allow_nan)
    return out_path.stat().st_size / 1024 ** 2


def dump_json_chunked(sequences: Dict[str, dict], out_path: Path) -> float:
    """Serialise to one string, then write it in 16 MB pieces via a temp file.

    Produces the same bytes as `dump_json`; the temp-file rename means a crash
    never leaves a truncated JSON under the final name.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    blob = json.dumps({ANNOTATOR_KEY: sequences})
    tmp = out_path.with_suffix(".json.part")
    with open(tmp, "w", buffering=1 << 24) as f:
        for i in range(0, len(blob), 1 << 24):
            f.write(blob[i:i + (1 << 24)])
    tmp.replace(out_path)
    return out_path.stat().st_size / 1024 ** 2


def md5sum(path: Path, block: int = 1 << 24) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(block), b""):
            h.update(chunk)
    return h.hexdigest()
