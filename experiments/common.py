"""Shared machinery for the scripts in `experiments/`.

Everything the experiment scripts need that is not specific to one experiment
lives here, so that every script builds the encoders, reads the corpora and
probes the embeddings the same way:

* **Checkpoint loading.** `load_mice` rebuilds the individual encoder and the
  social encoder from the architecture stored in each checkpoint's saved
  `args` (never from command-line defaults), and loads them strictly: every
  encoder tensor must be present in the checkpoint with the right shape, or the
  load raises. Only the self-supervised training heads (reconstruction, HoA,
  pairwise heads) are allowed to be absent, because they are not part of the
  inference encoder.

* **Corpus loading.** Corpora are given either by name (resolved through
  `utils.periodic_probe`'s split registry under `--data-root`), explicitly with
  `--corpus NAME TRAIN_JSON TEST_JSON`, or through a `--corpora-file` with one
  `NAME TRAIN_JSON TEST_JSON` line per corpus. Keypoints are scattered into the
  universal 12-keypoint space and sliced to the corpus's own animal count.

* **Probe geometry** (the same as `utils/periodic_probe.py`). The encoder emits
  one token per frame (token t of a chunk starting at frame s is labelled with
  frame s+t). The probe's training set is a pool of random-offset chunks, every
  token of which is a training example. The test set covers every test frame
  exactly once: chunks at stride seq_len//2, keeping the middle seq_len//2
  tokens of each (the first and last seq_len//4 frames of a recording are taken
  from the first/last chunk).

* **Readout variants** (`trainer.social_trainer.fuse_embeddings`):
  `ind` = individual-encoder output, `soc` = social-encoder output,
  `ind+soc` = both concatenated; `_mean` averages over animals, `_cat`
  concatenates over animals. Every variant is per token, i.e. per frame.

* **Probe.** A one-hidden-layer MLP (256 ReLU units) on standardised features,
  class-balanced cross-entropy, AdamW, early stopping on macro-F1 over a
  held-out 15% of the training RECORDINGS; the test set is scored once with the
  selected weights. This is the probe of `utils.periodic_probe._probe`, extended
  to return per-class F1 and test predictions.

* **Scored frames.** Corpora whose metadata lists `macro_exclude` labels (the
  MABe22 corpora: `other`) are probed on behaviour frames only, with macro-F1
  over the behaviours (see "SCORED FRAMES" in `utils/periodic_probe.py`).
  Unscored frames carry the label `IGNORE`; they are excluded from probe
  training and from every F1, and their entry in the returned test
  predictions is `IGNORE`. `--all-frames` scores every frame instead.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from dataset.multi_dataset_loader import K_MAX, N_MAX  # noqa: E402
from model.progressive_attention_model import ProgressiveMultiScaleModel  # noqa: E402
from model.social_encoder import MultiAnimalFoundationModel  # noqa: E402
from trainer.social_trainer import fuse_embeddings  # noqa: E402
import utils.periodic_probe as PP  # noqa: E402

VARIANTS: Tuple[str, ...] = ("ind_mean", "ind_cat", "soc_mean", "soc_cat",
                             "ind+soc_mean", "ind+soc_cat")

# Tensors that belong to the self-supervised training heads. They are not part
# of the inference encoder, so they may be absent or differently shaped.
IND_HEAD_PREFIXES: Tuple[str, ...] = ("reconstruction_head.", "hoa_head.",
                                      "contrastive_head.")
SOC_HEAD_PREFIXES: Tuple[str, ...] = ("pairwise_proj.", "feature_hoa_head.",
                                      "kp_dist_head.", "mask_token")


# ════════════════════════════════════════════════════════════════════════════
# Small utilities
# ════════════════════════════════════════════════════════════════════════════
def get_device(name: Optional[str] = None) -> torch.device:
    if name:
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_json(obj, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def _default(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        raise TypeError(f"not JSON serialisable: {type(o)}")

    path.write_text(json.dumps(obj, indent=1, default=_default))
    print(f"[out] wrote {path}", flush=True)


def mean_sd(values: Sequence[float]) -> Dict[str, float]:
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)],
                   dtype=np.float64)
    if v.size == 0:
        return {"mean": float("nan"), "sd": float("nan"), "n": 0}
    return {"mean": float(v.mean()),
            "sd": float(v.std(ddof=1)) if v.size > 1 else 0.0,
            "n": int(v.size)}


# ════════════════════════════════════════════════════════════════════════════
# Checkpoints
# ════════════════════════════════════════════════════════════════════════════
def read_ckpt(path: Path) -> Tuple[dict, dict, dict]:
    """Return (state_dict, saved_args, raw) for a checkpoint written by train_mice.py."""
    raw = torch.load(str(path), map_location="cpu", weights_only=False)
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a checkpoint dict, got {type(raw)}")
    sd = raw.get("model_state_dict", raw.get("state_dict", raw))
    args = raw.get("args") or {}
    if not isinstance(args, dict):
        args = vars(args)
    return sd, args, raw


def window_schedule(saved: dict, seq_len: int) -> Tuple[bool, int, int, bool]:
    """Attention-window schedule the encoder was trained with.

    The schedule has no parameters, so it cannot be recovered from the weights;
    it is read from the saved args with the same rule train_mice.py uses:
    a per-layer linear schedule from --local-window to the token count
    W = ceil(seq_len / window_stride) unless --no-window-schedule was given.
    Returns (linear, local_window, global_window, causal).
    """
    stride = int(saved.get("window_stride", 1))
    w_tokens = -(-seq_len // stride)
    linear = bool(saved.get("linear_window_schedule", True))
    if "no_window_schedule" in saved:
        linear = not bool(saved["no_window_schedule"])
    local = int(saved.get("local_window", 3))
    glob = saved.get("global_window", -1)
    if glob is None or int(glob) <= 0:
        glob = w_tokens
    return linear, local, int(glob), bool(saved.get("causal_attention", False))


_REQUIRED_IND_ARGS = ("hidden_dim", "token_dim", "num_stages", "layers_per_stage",
                      "albert_heads", "window_size", "window_stride")


def _require_args(saved: dict, path: Path) -> None:
    missing = [k for k in _REQUIRED_IND_ARGS if k not in saved]
    if missing:
        raise SystemExit(
            f"FATAL: {path} has no saved architecture for {missing}. The encoder "
            f"must be built from the checkpoint's own args; pass a checkpoint "
            f"written by train_mice.py.")


def build_individual(saved: dict, seq_len: int, num_keypoints: int) -> ProgressiveMultiScaleModel:
    """Construct (without loading) the individual encoder described by `saved`."""
    lin, loc, glob, causal = window_schedule(saved, seq_len)
    hoa_bins = int(saved.get("hoa_bins", 32))
    return ProgressiveMultiScaleModel(
        seq_len=seq_len, num_keypoints=num_keypoints,
        window_size=int(saved["window_size"]), window_stride=int(saved["window_stride"]),
        hidden_dim=int(saved["hidden_dim"]), token_dim=int(saved["token_dim"]),
        num_stages=int(saved["num_stages"]),
        layers_per_stage=int(saved["layers_per_stage"]),
        albert_heads=int(saved["albert_heads"]),
        linear_window_schedule=lin, local_window=loc, global_window=glob,
        causal=causal, hoa_bins=hoa_bins,
    )


def infer_num_keypoints(sd: dict, saved: dict, seq_len: int) -> int:
    """Keypoint count the patching layer was built for.

    Multi-corpus checkpoints (`--dataset multi`) use the universal K_MAX=12.
    Otherwise the count is found by matching the patching layer's input width.
    """
    if saved.get("dataset", "multi") == "multi":
        return K_MAX
    key = "patching_layer.linear.weight"
    if key not in sd:
        return K_MAX
    want = tuple(sd[key].shape)
    for k in range(1, 64):
        m = build_individual(saved, seq_len, k)
        if tuple(m.state_dict()[key].shape) == want:
            return k
    raise SystemExit("FATAL: could not infer the keypoint count from the patching layer.")


def load_strict(module: nn.Module, sd: dict, skip_prefixes: Iterable[str],
                label: str) -> int:
    """Load `sd` into `module`; every tensor outside `skip_prefixes` must load.

    Raises when an encoder tensor is missing from the checkpoint or has the
    wrong shape, since that means the architecture was rebuilt incorrectly and
    the model would be partly random. Returns the number of tensors loaded.
    """
    skip = tuple(skip_prefixes)
    own = module.state_dict()
    bad = []
    for k, v in own.items():
        if k.startswith(skip):
            continue
        if k not in sd:
            bad.append(f"{k} (absent from checkpoint)")
        elif tuple(sd[k].shape) != tuple(v.shape):
            bad.append(f"{k} (checkpoint {tuple(sd[k].shape)} vs model {tuple(v.shape)})")
    if bad:
        raise RuntimeError(
            f"[load] {label}: {len(bad)} encoder tensor(s) did not load: "
            f"{bad[:6]}{' ...' if len(bad) > 6 else ''}")
    ok = {k: v for k, v in sd.items() if k in own and tuple(v.shape) == tuple(own[k].shape)}
    module.load_state_dict(ok, strict=False)
    n_enc = sum(1 for k in own if not k.startswith(skip))
    print(f"[load] {label}: all {n_enc} encoder tensors loaded", flush=True)
    return n_enc


def recorded_ind_ckpt(soc_ckpt: Optional[Path]) -> Optional[Path]:
    """Individual checkpoint that stage 2 was launched with, if recorded and present."""
    if soc_ckpt is None:
        return None
    _, saved, _ = read_ckpt(soc_ckpt)
    p = saved.get("individual_ckpt")
    if p and Path(p).exists():
        return Path(p)
    return None


def load_individual(ind_ckpt: Path, device, seq_len: Optional[int] = None):
    """Build + strictly load the individual encoder. Returns (model, cfg)."""
    sd, saved, _ = read_ckpt(ind_ckpt)
    _require_args(saved, ind_ckpt)
    ck_seq = int(saved.get("seq_len", 64))
    if seq_len is None:
        seq_len = ck_seq
    elif int(seq_len) != ck_seq:
        print(f"[warn] {ind_ckpt.name} was trained with seq_len={ck_seq}; "
              f"running with {seq_len}", flush=True)
    K = infer_num_keypoints(sd, saved, seq_len)
    model = build_individual(saved, seq_len, K)
    load_strict(model, sd, IND_HEAD_PREFIXES, f"individual encoder ({Path(ind_ckpt).name})")
    model.to(device).eval()
    lin, loc, glob, causal = window_schedule(saved, seq_len)
    cfg = {k: saved[k] for k in _REQUIRED_IND_ARGS}
    cfg.update(seq_len=int(seq_len), num_keypoints=K,
               hoa_bins=int(saved.get("hoa_bins", 32)),
               concat_dim=int(saved["hidden_dim"]) * int(saved["num_stages"]),
               total_layers=int(saved["num_stages"]) * int(saved["layers_per_stage"]),
               linear_window_schedule=lin, local_window=loc, global_window=glob,
               causal=causal, ind_ckpt=str(ind_ckpt))
    print(f"[model] individual: hidden={cfg['hidden_dim']} x {cfg['num_stages']} stages "
          f"x {cfg['layers_per_stage']} layers, token={cfg['token_dim']}, "
          f"heads={cfg['albert_heads']}, window {cfg['window_size']}/{cfg['window_stride']}, "
          f"attention {loc}->{glob} (linear={lin}, causal={causal}), K={K}", flush=True)
    return model, cfg


def load_mice(ind_ckpt: Optional[Path], soc_ckpt: Optional[Path], device,
              seq_len: Optional[int] = None):
    """Build + strictly load the full MICE encoder.

    Returns (individual_encoder, social_model_or_None, cfg). When `ind_ckpt` is
    None it is taken from the social checkpoint's recorded `individual_ckpt`.
    If the social checkpoint also stores the frozen individual encoder's
    weights (periodic `social_encoder_epoch*.pt` snapshots do), they are
    checked against `ind_ckpt` so that a mismatched pair cannot be probed.
    """
    if ind_ckpt is None:
        ind_ckpt = recorded_ind_ckpt(soc_ckpt)
        if ind_ckpt is None:
            raise SystemExit("FATAL: --ind-ckpt is required (the social checkpoint "
                             "does not record an existing individual checkpoint).")
        print(f"[model] individual checkpoint taken from the social checkpoint: {ind_ckpt}")
    ind, cfg = load_individual(Path(ind_ckpt), device, seq_len)
    if soc_ckpt is None:
        cfg["social_mode"] = None
        return ind, None, cfg

    _, saved_soc, raw_soc = read_ckpt(Path(soc_ckpt))
    rec = saved_soc.get("individual_ckpt")
    if rec and Path(rec).exists() and Path(rec).resolve() != Path(ind_ckpt).resolve():
        print(f"[warn] the social checkpoint was trained on top of {rec}, "
              f"but --ind-ckpt is {ind_ckpt}", flush=True)
    mode = saved_soc.get("social_mode", "perceiver")
    fuse_kp = not bool(saved_soc.get("no_kp_fusion", False))
    smodel = MultiAnimalFoundationModel(
        individual_encoder=ind,
        d_ind=cfg["concat_dim"], d_model=cfg["concat_dim"],
        num_latents=int(saved_soc.get("num_latents", 16)),
        num_social_layers=int(saved_soc.get("num_social_layers", 2)),
        num_keypoints=cfg["num_keypoints"], hoa_bins=cfg["hoa_bins"],
        window_size=int(cfg["window_size"]), window_stride=int(cfg["window_stride"]),
        freeze_individual=True, social_mode=mode, fuse_keypoints=fuse_kp,
        causal=cfg["causal"],
    )
    tag = Path(soc_ckpt).name
    if "social_encoder_state_dict" in raw_soc:
        load_strict(smodel.social_encoder, raw_soc["social_encoder_state_dict"], (),
                    f"social encoder ({tag})")
        if "input_proj_state_dict" not in raw_soc:
            raise RuntimeError(f"{soc_ckpt}: no input_proj_state_dict")
        load_strict(smodel.input_proj, raw_soc["input_proj_state_dict"], (),
                    f"input projection ({tag})")
    else:
        full = raw_soc.get("model_state_dict", {})
        load_strict(smodel, full, SOC_HEAD_PREFIXES + ("individual_encoder.",),
                    f"social model ({tag})")
    full = raw_soc.get("model_state_dict")
    if isinstance(full, dict):
        own = ind.state_dict()
        diff = [k[len("individual_encoder."):] for k, v in full.items()
                if k.startswith("individual_encoder.")
                and k[len("individual_encoder."):] in own
                and not k[len("individual_encoder."):].startswith(IND_HEAD_PREFIXES)
                and (tuple(v.shape) != tuple(own[k[len('individual_encoder.'):]].shape)
                     or not torch.equal(v.float().cpu(),
                                        own[k[len('individual_encoder.'):]].float().cpu()))]
        if diff:
            raise RuntimeError(
                f"{soc_ckpt} was trained on a different individual encoder than "
                f"{ind_ckpt} ({len(diff)} tensors differ, e.g. {diff[:3]}). Pass the "
                f"individual checkpoint stage 2 was trained with.")
    smodel.to(device).eval()
    cfg.update(social_mode=mode, fuse_keypoints=fuse_kp,
               num_latents=int(saved_soc.get("num_latents", 16)),
               num_social_layers=int(saved_soc.get("num_social_layers", 2)),
               soc_ckpt=str(soc_ckpt))
    print(f"[model] social: mode={mode}, d_model={cfg['concat_dim']}, "
          f"latents={cfg['num_latents']}, layers={cfg['num_social_layers']}, "
          f"keypoint fusion={fuse_kp}", flush=True)
    return ind, smodel, cfg


def add_model_args(p: argparse.ArgumentParser, social: bool = True,
                   required_ind: bool = False) -> None:
    p.add_argument("--ind-ckpt", type=Path, default=None, required=required_ind,
                   help="individual-encoder checkpoint (stage 1)")
    if social:
        p.add_argument("--soc-ckpt", type=Path, default=None,
                       help="social-encoder checkpoint (stage 2); omit for "
                            "individual-only readouts")
    p.add_argument("--device", default=None, help="default: cuda if available")
    p.add_argument("--extract-bs", type=int, default=16,
                   help="chunks per forward pass during embedding extraction")


# ════════════════════════════════════════════════════════════════════════════
# Corpora
# ════════════════════════════════════════════════════════════════════════════
def add_data_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("corpora")
    g.add_argument("--data-root", type=Path, default=None,
                   help="root that registered corpus names resolve against "
                        "(default: $MICE_DATA_ROOT, else the current directory)")
    g.add_argument("--datasets", nargs="+", default=None,
                   help="corpus names registered in utils/periodic_probe.py "
                        "(_SPLITS / register_corpus)")
    g.add_argument("--corpus", nargs=3, action="append", default=[],
                   metavar=("NAME", "TRAIN_JSON", "TEST_JSON"),
                   help="an explicit corpus; repeatable")
    g.add_argument("--corpora-file", type=Path, default=None,
                   help="text file with one 'NAME TRAIN_JSON TEST_JSON' line per "
                        "corpus ('#' comments allowed)")
    g.add_argument("--seq-len", type=int, default=None,
                   help="chunk length (default: the checkpoint's training seq_len)")
    g.add_argument("--n-train", type=int, default=20000,
                   help="random-offset training chunks drawn per corpus")
    g.add_argument("--min-val-frames", type=int, default=PP._MIN_PROBE_FRAMES,
                   help="skip corpora with fewer labelled test frames")
    g.add_argument("--data-seed", type=int, default=0,
                   help="seed for drawing the training chunk pool")
    g.add_argument("--all-frames", action="store_true",
                   help="score every frame, keeping macro_exclude labels (e.g. MABe22 "
                        "`other`) as classes; by default such corpora are scored on "
                        "behaviour frames only")


def read_corpora_file(path: Path) -> List[Tuple[str, str, str]]:
    out = []
    for line in Path(path).read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 3:
            raise SystemExit(f"{path}: expected 'NAME TRAIN_JSON TEST_JSON', got {line!r}")
        out.append(tuple(parts))
    return out


def resolve_corpora(a: argparse.Namespace) -> "OrderedDict[str, Tuple[Path, Path]]":
    """name -> (train_json, test_json) from --datasets / --corpus / --corpora-file."""
    root = a.data_root or Path(os.environ.get("MICE_DATA_ROOT", "."))
    out: "OrderedDict[str, Tuple[Path, Path]]" = OrderedDict()
    if getattr(a, "corpora_file", None):
        for name, tr, te in read_corpora_file(a.corpora_file):
            base = Path(a.corpora_file).resolve().parent
            trp, tep = Path(tr), Path(te)
            out[name] = (trp if trp.is_absolute() else (base / trp),
                         tep if tep.is_absolute() else (base / tep))
    for name, tr, te in getattr(a, "corpus", []) or []:
        out[name] = (Path(tr).resolve(), Path(te).resolve())
    for name in getattr(a, "datasets", None) or []:
        if name in out:
            continue
        if name not in PP._SPLITS:
            raise SystemExit(f"FATAL: corpus {name!r} is not registered; pass it "
                             f"with --corpus NAME TRAIN_JSON TEST_JSON")
        tr, te = PP._SPLITS[name]
        out[name] = (root / tr, root / te)
    if not out:
        raise SystemExit("FATAL: no corpora given (use --datasets, --corpus or --corpora-file)")
    for name, (tr, te) in out.items():
        for p in (tr, te):
            if not Path(p).exists():
                raise SystemExit(f"FATAL: {name}: missing {p}")
    return out


IGNORE = PP.IGNORE


def read_recordings(json_path: Path, name: str, all_frames: Optional[bool] = None):
    """[(kps (T, n_mice, K_MAX, 2), y (T,)), ...], spec -- universal keypoint space.

    y is IGNORE on frames that are not scored (see "Scored frames" above)."""
    seqs, spec = PP._read(Path("."), name, str(Path(json_path).resolve()),
                          all_frames=all_frames)
    if seqs is None:
        raise SystemExit(f"FATAL: could not read {json_path}")
    return seqs, spec


def _build_val_with_rec(seqs, seq_len: int):
    """`periodic_probe._build_val`, plus the recording index of each chunk."""
    parts, rec = [], []
    for r, s in enumerate(seqs):
        o = PP._build_val([s], seq_len)
        if o is None:
            continue
        parts.append(o)
        rec.append(np.full(len(o[0]), r, dtype=np.int64))
    if not parts:
        return None
    chunks = np.concatenate([p[0] for p in parts], 0)
    tok = [t for p in parts for t in p[1]]
    lab = [l for p in parts for l in p[2]]
    return chunks, tok, lab, np.concatenate(rec)


def present_animals(chunks: np.ndarray) -> np.ndarray:
    """(C, T, A, K, 2) -> (C, A) bool: animal slot holds any non-zero keypoint."""
    mag = np.nan_to_num(np.abs(chunks), nan=0.0)
    return mag.transpose(0, 2, 1, 3, 4).reshape(len(chunks), chunks.shape[2], -1).max(2) > 0


class Corpus:
    """One corpus in probe geometry.

    train_chunks (C, T, A, K, 2), train_labels (C, T), train_rec (C,)
    val_chunks   (V, T, A, K, 2), val_tok [V arrays of token indices],
    val_labels   [V arrays], val_rec (V,)
    """

    def __init__(self, name, spec, train, val, n_train_recordings):
        self.name = name
        self.spec = spec
        self.n_mice = int(getattr(spec, "n_mice", 2) or 2)
        self.label_names = list(getattr(spec, "label_names", []) or [])
        self.train_chunks, self.train_labels, self.train_rec = train
        self.val_chunks, self.val_tok, self.val_labels, self.val_rec = val
        self.n_train_recordings = int(n_train_recordings)
        n_cls = max(len(self.label_names),
                    int(self.train_labels.max()) + 1,
                    int(max(l.max() for l in self.val_labels)) + 1)
        self.n_classes = int(n_cls)
        if len(self.label_names) < n_cls:
            self.label_names += [str(i) for i in range(len(self.label_names), n_cls)]

    @property
    def y_train(self) -> np.ndarray:
        return self.train_labels.reshape(-1)

    @property
    def y_val(self) -> np.ndarray:
        return np.concatenate(self.val_labels, 0)

    @property
    def train_groups(self) -> np.ndarray:
        return np.repeat(self.train_rec, self.train_labels.shape[1])

    def val_present_count(self) -> np.ndarray:
        """Number of animals present in the chunk each val frame was scored from."""
        n = present_animals(self.val_chunks).sum(1)
        return np.concatenate([np.full(len(t), n[i]) for i, t in enumerate(self.val_tok)])

    def summary(self) -> dict:
        return {"n_mice": self.n_mice, "n_classes": self.n_classes,
                "label_names": self.label_names,
                "n_train_chunks": int(len(self.train_chunks)),
                "n_train_frames": PP.n_scored(self.train_labels),
                "n_train_recordings": self.n_train_recordings,
                "n_val_chunks": int(len(self.val_chunks)),
                "n_val_frames": PP.n_scored(self.val_labels)}


def load_corpus(name: str, train_json: Path, test_json: Path, seq_len: int,
                n_train: int, seed: int = 0, min_val_frames: int = 0,
                all_frames: Optional[bool] = None) -> Optional[Corpus]:
    rng = np.random.default_rng(seed)
    tr_seqs, spec = read_recordings(train_json, name, all_frames)
    te_seqs, _ = read_recordings(test_json, name, all_frames)
    tr = PP._build_train(tr_seqs, seq_len, n_train, rng)
    va = _build_val_with_rec(te_seqs, seq_len)
    if tr is None or va is None:
        print(f"[data] {name}: no recording reaches seq_len={seq_len}; skipped", flush=True)
        return None
    n_val = PP.n_scored(va[2])
    if n_val < min_val_frames:
        print(f"[data] {name}: only {n_val} labelled test frames "
              f"(< --min-val-frames {min_val_frames}); skipped", flush=True)
        return None
    c = Corpus(name, spec, tr[:3], va, tr[3])
    s = c.summary()
    print(f"[data] {name}: n_mice={c.n_mice} classes={c.n_classes} "
          f"train {s['n_train_chunks']} chunks ({s['n_train_recordings']} recordings), "
          f"test {s['n_val_frames']} scored frames once", flush=True)
    return c


def load_corpora(a: argparse.Namespace, seq_len: int) -> "OrderedDict[str, Corpus]":
    out: "OrderedDict[str, Corpus]" = OrderedDict()
    for name, (tr, te) in resolve_corpora(a).items():
        c = load_corpus(name, tr, te, seq_len, a.n_train, a.data_seed, a.min_val_frames,
                        True if getattr(a, "all_frames", False) else None)
        if c is not None:
            out[name] = c
    if not out:
        raise SystemExit("FATAL: no usable corpus")
    return out


# ════════════════════════════════════════════════════════════════════════════
# Embeddings
# ════════════════════════════════════════════════════════════════════════════
@torch.no_grad()
def encode(ind: nn.Module, smodel: Optional[nn.Module], chunks: np.ndarray, device,
           bs: int = 16, want: Sequence[str] = ("ind", "soc"),
           soc_chunks: Optional[np.ndarray] = None) -> Dict[str, np.ndarray]:
    """Per-animal, per-token embeddings.

    chunks (C, T, A, K, 2) -> {"ind": (C, A, W, D), "soc": (C, A, W, D)}.
    `soc_chunks`, if given, is what the social encoder sees instead of `chunks`
    (used for partner interventions); "ind" always reads `chunks`.
    """
    want = [w for w in want if w == "ind" or smodel is not None]
    outs: Dict[str, List[np.ndarray]] = {w: [] for w in want}
    for i in range(0, len(chunks), bs):
        b = torch.from_numpy(np.ascontiguousarray(chunks[i:i + bs])).float()
        b = b.permute(0, 2, 1, 3, 4).contiguous().to(device)        # (B, A, T, K, 2)
        b = torch.nan_to_num(b, nan=0.0)
        if "ind" in want:
            hs = [ind(b[:, a])["concat_embeddings"] for a in range(b.shape[1])]
            outs["ind"].append(torch.stack(hs, 1).float().cpu().numpy())
        if "soc" in want:
            sb = b
            if soc_chunks is not None:
                sb = torch.from_numpy(np.ascontiguousarray(soc_chunks[i:i + bs])).float()
                sb = torch.nan_to_num(sb.permute(0, 2, 1, 3, 4).contiguous().to(device), nan=0.0)
            outs["soc"].append(smodel(sb)["social"].float().cpu().numpy())
    return {k: np.concatenate(v, 0) for k, v in outs.items() if v}


def readout(E: Dict[str, np.ndarray], variant: str) -> np.ndarray:
    """(C, A, W, D) per-animal embeddings -> (C, W, D') for one readout variant."""
    if variant.startswith("soc") or variant.startswith("ind+soc"):
        if "soc" not in E:
            raise KeyError(f"{variant} needs a social checkpoint")
    ind = torch.from_numpy(E["ind"])
    soc = torch.from_numpy(E["soc"]) if "soc" in E else ind
    return fuse_embeddings(ind, soc, variant).numpy()


def train_tokens(F: np.ndarray) -> np.ndarray:
    """Every token of every training chunk: (C, W, D) -> (C*W, D)."""
    return F.reshape(-1, F.shape[-1])


def val_tokens(F: np.ndarray, tok_idx: List[np.ndarray]) -> np.ndarray:
    """Only the scored tokens of each test chunk."""
    return np.concatenate([F[i, tok_idx[i]] for i in range(len(tok_idx))], 0)


# ════════════════════════════════════════════════════════════════════════════
# Probe
# ════════════════════════════════════════════════════════════════════════════
def add_probe_args(p: argparse.ArgumentParser, default_seeds: int = 5) -> None:
    g = p.add_argument_group("probe")
    g.add_argument("--seeds", type=int, nargs="+", default=list(range(default_seeds)),
                   help="probe seeds (initialisation and held-out recording split)")
    g.add_argument("--probe-epochs", type=int, default=300,
                   help="maximum probe epochs; early stopping usually ends sooner")
    g.add_argument("--probe-patience", type=int, default=20)
    g.add_argument("--probe-batch-size", type=int, default=4096)
    g.add_argument("--probe-lr", type=float, default=1e-3)


def mlp_probe(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, yte: np.ndarray,
              n_cls: int, device, epochs: int = 300, seed: int = 0,
              groups: Optional[np.ndarray] = None, n_groups: int = 0,
              val_frac: float = 0.15, patience: int = 20, batch_size: int = 4096,
              lr: float = 1e-3, weight_decay: float = 1e-4, hidden: int = 256) -> dict:
    """One-hidden-layer MLP probe with early stopping on held-out recordings.

    Returns macro_f1 / per_class (percent), n_pred_classes, train_f1, best_epoch,
    and the test predictions (IGNORE where yte is IGNORE). Training frames
    labelled IGNORE are dropped.
    """
    from sklearn.metrics import f1_score
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    ktr = ytr != IGNORE
    Xtr, ytr = Xtr[ktr], ytr[ktr]
    if groups is not None:
        groups = groups[ktr]
    kte = yte != IGNORE
    mu, sd = Xtr.mean(0, keepdims=True), Xtr.std(0, keepdims=True) + 1e-6
    Xa = torch.tensor((Xtr - mu) / sd, dtype=torch.float32, device=device)
    Xte_t = torch.tensor((Xte - mu) / sd, dtype=torch.float32, device=device)
    ya = torch.tensor(ytr, dtype=torch.long, device=device)

    if groups is not None and n_groups > 1:
        gs = rng.permutation(np.unique(groups))
        n_hold = max(1, int(round(val_frac * len(gs))))
        vmask = np.isin(groups, gs[:n_hold])
        if vmask.all() or not vmask.any():
            vmask = np.zeros(len(groups), bool)
            vmask[rng.permutation(len(groups))[:max(1, int(val_frac * len(groups)))]] = True
    else:
        vmask = np.zeros(len(Xa), bool)
        vmask[rng.permutation(len(Xa))[:max(1, int(val_frac * len(Xa)))]] = True
    vi = torch.as_tensor(np.flatnonzero(vmask), device=device)
    ti = torch.as_tensor(np.flatnonzero(~vmask), device=device)
    Xt, yt, Xv, yv = Xa[ti], ya[ti], Xa[vi], ya[vi]
    yv_np = yv.cpu().numpy()

    cnt = torch.bincount(yt, minlength=n_cls).float().clamp_min(1)
    w = (cnt.sum() / (n_cls * cnt)).to(device)
    net = nn.Sequential(nn.Linear(Xa.shape[1], hidden), nn.ReLU(),
                        nn.Linear(hidden, n_cls)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    crit = nn.CrossEntropyLoss(weight=w)

    best, best_sd, bad, best_ep = -1.0, None, 0, 0
    for ep in range(epochs):
        net.train()
        pm = torch.randperm(len(Xt), device=device)
        for j in range(0, len(pm), batch_size):
            k = pm[j:j + batch_size]
            opt.zero_grad()
            crit(net(Xt[k]), yt[k]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            pv = net(Xv).argmax(1).cpu().numpy()
        f1v = f1_score(yv_np, pv, average="macro", zero_division=0)
        if f1v > best:
            best, bad, best_ep = f1v, 0, ep
            best_sd = {k2: v.detach().clone() for k2, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_sd is not None:
        net.load_state_dict(best_sd)
    net.eval()
    with torch.no_grad():
        pte = torch.cat([net(Xte_t[i:i + 65536]).argmax(1) for i in range(0, len(Xte_t), 65536)]).cpu().numpy()
        ptr = torch.cat([net(Xt[i:i + 65536]).argmax(1) for i in range(0, len(Xt), 65536)]).cpu().numpy()
    pte[~kte] = IGNORE
    labels = list(range(n_cls))
    return {
        "macro_f1": float(100 * f1_score(yte[kte], pte[kte], average="macro", labels=labels,
                                         zero_division=0)),
        "per_class": [float(v) for v in 100 * f1_score(yte[kte], pte[kte], average=None,
                                                       labels=labels, zero_division=0)],
        "n_pred_classes": int(len(np.unique(pte[kte]))),
        "train_f1": float(100 * f1_score(yt.cpu().numpy(), ptr, average="macro",
                                         labels=labels, zero_division=0)),
        "best_epoch": int(best_ep),
        "pred": pte,
    }


def macro_f1(y: np.ndarray, p: np.ndarray, n_cls: int) -> float:
    """Macro-F1 (percent) over classes 0..n_cls-1, on frames where y is not IGNORE."""
    from sklearn.metrics import f1_score
    k = y != IGNORE
    y, p = y[k], p[k]
    return float(100 * f1_score(y, p, average="macro", labels=list(range(n_cls)),
                                zero_division=0))


# ════════════════════════════════════════════════════════════════════════════
# Partner interventions applied at probe time (social-encoder input only)
# ════════════════════════════════════════════════════════════════════════════
def mask_partners(chunks: np.ndarray) -> np.ndarray:
    """Zero every animal slot except the focal slot 0 (the encoding of an absent animal)."""
    out = chunks.copy()
    out[:, :, 1:] = 0.0
    return out


def shuffle_partners_across_corpora(arrays: Dict[str, np.ndarray], seed: int):
    """Replace each chunk's partners with those of another chunk, pooled over corpora.

    Matches the training-time shuffle: chunks are grouped by their number of
    present animals m, and within each group one cyclic derangement replaces
    partner slots 1..m-1 by those of a different chunk (possibly from another
    corpus), so no chunk keeps its own partners and partner marginals are
    unchanged. Chunks whose occupied slots are not a prefix are deranged
    per slot within their corpus. Returns (dict of shuffled arrays, stats).
    """
    rng = np.random.default_rng(seed)
    out = {ds: a.copy() for ds, a in arrays.items()}
    groups: Dict[int, List[Tuple[str, int]]] = {}
    stats = {"nonprefix_chunks": 0}
    for ds, a in arrays.items():
        N = a.shape[2]
        if N < 2:
            continue
        pres = present_animals(a)
        m = pres.sum(1)
        prefix = np.all(pres == (np.arange(N)[None, :] < m[:, None]), 1)
        for i in np.flatnonzero(prefix & (m >= 2)):
            groups.setdefault(int(m[i]), []).append((ds, int(i)))
        npx = np.flatnonzero(~prefix & (m >= 1))
        stats["nonprefix_chunks"] += int(len(npx))
        for j in range(1, N):
            have = npx[pres[npx, j]]
            if len(have) < 2:
                if len(have) == 1:
                    out[ds][have, :, j] = 0.0
                continue
            order = rng.permutation(have)
            out[ds][order, :, j] = a[np.roll(order, -1), :, j]
    for m, grp in groups.items():
        if len(grp) < 2:
            (dd, di), = grp
            out[dd][di, :, 1:m] = 0.0
            continue
        order = rng.permutation(len(grp))
        src = np.roll(order, -1)
        same = 0
        for d_k, s_k in zip(order, src):
            (dd, di), (sd_, si) = grp[d_k], grp[s_k]
            out[dd][di, :, 1:m] = arrays[sd_][si, :, 1:m]
            same += dd == sd_
        stats[f"n{m}_chunks"] = len(grp)
        stats[f"n{m}_same_corpus_frac"] = same / max(1, len(grp))
    return out, stats


def partner_condition(corpora: "OrderedDict[str, Corpus]", condition: str, seed: int = 0):
    """Social-encoder inputs under a probe-time partner condition.

    Returns ({name: (train_soc_chunks or None, val_soc_chunks or None)}, stats).
    `intact` returns None (the social encoder reads the real chunks).
    """
    if condition == "intact":
        return {n: (None, None) for n in corpora}, {}
    if condition == "mask":
        return {n: (mask_partners(c.train_chunks), mask_partners(c.val_chunks))
                for n, c in corpora.items()}, {}
    if condition == "shuffle":
        tr, st_tr = shuffle_partners_across_corpora(
            {n: c.train_chunks for n, c in corpora.items()}, seed)
        va, st_va = shuffle_partners_across_corpora(
            {n: c.val_chunks for n, c in corpora.items()}, seed + 1)
        return {n: (tr[n], va[n]) for n in corpora}, {"train": st_tr, "val": st_va}
    raise ValueError(f"unknown partner condition {condition!r}")
