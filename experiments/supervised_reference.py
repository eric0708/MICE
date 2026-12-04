#!/usr/bin/env python3
"""Supervised end-to-end reference: the MICE individual encoder trained from labels.

Reproduces the supervised reference (Table 20, Appendix J.7). The individual
encoder architecture is read from a checkpoint's saved args (`--arch-ckpt`,
typically the stage-1 checkpoint of the model being compared) but its weights
are NOT loaded: it is randomly initialised. Per-animal token embeddings are
concatenated over animals (as in `ind_cat`) and the probe's head (one hidden
layer of 256 ReLU units) is applied per token. Encoder and head are trained
end to end on the probe's own data (experiments/common.py geometry: the same
random-offset training chunks, every test frame scored once) with
class-balanced cross-entropy and AdamW, early-stopped on macro-F1 over a
held-out 15% of the training recordings. The only difference from the frozen
probe is that the encoder is trained with labels instead of self-supervision.

Example (one corpus, one seed):
  python experiments/supervised_reference.py \
      --arch-ckpt runs/mice/individual_encoder_epoch500.pt \
      --corpus calms21 data/calms21_train.json data/calms21_test.json \
      --seed 0 --out results/supervised/calms21_s0.json
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402


class Supervised(nn.Module):
    def __init__(self, enc: nn.Module, d_tok: int, n_mice: int, n_cls: int):
        super().__init__()
        self.enc, self.n_mice = enc, n_mice
        self.head = nn.Sequential(nn.Linear(d_tok * n_mice, 256), nn.ReLU(),
                                  nn.Linear(256, n_cls))

    def forward(self, chunks: torch.Tensor) -> torch.Tensor:   # (B, T, A, K, 2)
        b = chunks.permute(0, 2, 1, 3, 4)
        hs = torch.stack([self.enc(b[:, a].contiguous())["concat_embeddings"]
                          for a in range(self.n_mice)], 1)      # (B, A, W, D)
        B, A, W, D = hs.shape
        return self.head(hs.permute(0, 2, 1, 3).reshape(B, W, A * D))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arch-ckpt", type=Path, required=True,
                   help="checkpoint whose saved args define the encoder architecture "
                        "(weights are not loaded)")
    C.add_data_args(p)
    p.add_argument("--max-epochs", type=int, default=40)
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--time-budget-min", type=float, default=0.0,
                   help="stop after this many minutes (0 = no limit)")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    dev = C.get_device(a.device)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)

    sd, saved, _ = C.read_ckpt(a.arch_ckpt)
    C._require_args(saved, a.arch_ckpt)
    seq_len = a.seq_len or int(saved.get("seq_len", 64))
    K = C.infer_num_keypoints(sd, saved, seq_len)
    corpora = C.load_corpora(a, seq_len)
    res = {"arch_ckpt": str(a.arch_ckpt), "seed": a.seed, "corpora": {}}
    for name, c in corpora.items():
        torch.manual_seed(a.seed)
        enc = C.build_individual(saved, seq_len, K).to(dev)
        d_tok = int(saved["hidden_dim"]) * int(saved["num_stages"])
        model = Supervised(enc, d_tok, c.n_mice, c.n_classes).to(dev)
        n_params = sum(q.numel() for q in enc.parameters())
        Ctr, Ytr, Rtr = c.train_chunks, c.train_labels, c.train_rec

        rng = np.random.default_rng(a.seed)
        recs = np.unique(Rtr)
        hold = rng.permutation(recs)[:max(1, int(round(0.15 * len(recs))))]
        vmask = np.isin(Rtr, hold)
        if vmask.all() or not vmask.any():
            vmask = np.zeros(len(Rtr), bool)
            vmask[rng.permutation(len(Rtr))[:max(1, len(Rtr) // 7)]] = True
        ti, vi = np.flatnonzero(~vmask), np.flatnonzero(vmask)

        ytr_fit = Ytr[ti].reshape(-1)
        cnt = np.bincount(ytr_fit[ytr_fit != C.IGNORE], minlength=c.n_classes).astype(np.float64)
        w = torch.tensor(cnt.sum() / (c.n_classes * np.maximum(cnt, 1)), dtype=torch.float32,
                         device=dev)
        crit = nn.CrossEntropyLoss(weight=w, ignore_index=C.IGNORE)
        opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)

        def predict(X, bs=128):
            model.eval()
            out = []
            with torch.no_grad():
                for i in range(0, len(X), bs):
                    xb = torch.nan_to_num(torch.from_numpy(X[i:i + bs]).float().to(dev), nan=0.0)
                    out.append(model(xb).argmax(-1).cpu().numpy())
            return np.concatenate(out, 0)

        t0, best, best_sd, bad, hist = time.time(), -1.0, None, 0, []
        for ep in range(a.max_epochs):
            model.train()
            tot = 0.0
            perm = rng.permutation(ti)
            for j in range(0, len(perm), a.batch_size):
                k = np.sort(perm[j:j + a.batch_size])
                xb = torch.nan_to_num(torch.from_numpy(Ctr[k]).float().to(dev), nan=0.0)
                yb = torch.from_numpy(Ytr[k]).long().to(dev)
                if not (yb != C.IGNORE).any():
                    continue
                loss = crit(model(xb).reshape(-1, c.n_classes), yb.reshape(-1))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                tot += loss.item() * len(k)
            f1v = C.macro_f1(Ytr[vi].reshape(-1), predict(Ctr[vi]).reshape(-1), c.n_classes)
            el = (time.time() - t0) / 60
            hist.append({"epoch": ep, "loss": tot / len(ti), "heldout_f1": f1v, "minutes": el})
            print(f"[{name}] epoch {ep} loss {tot / len(ti):.4f} held-out F1 {f1v:.2f} "
                  f"({el:.1f} min)", flush=True)
            if f1v > best:
                best, bad = f1v, 0
                best_sd = {k2: v.detach().clone() for k2, v in model.state_dict().items()}
            else:
                bad += 1
            if bad >= a.patience:
                break
            if a.time_budget_min > 0 and el * (ep + 2) / (ep + 1) > a.time_budget_min:
                break
        model.load_state_dict(best_sd)
        P = predict(c.val_chunks)
        pte = np.concatenate([P[i, t] for i, t in enumerate(c.val_tok)], 0)
        yte = c.y_val
        scored = yte != C.IGNORE
        from sklearn.metrics import f1_score
        per = 100 * f1_score(yte[scored], pte[scored], average=None,
                             labels=list(range(c.n_classes)), zero_division=0)
        res["corpora"][name] = {
            **c.summary(), "encoder_params": int(n_params),
            "macro_f1": C.macro_f1(yte, pte, c.n_classes),
            "per_class": dict(zip(c.label_names, [float(v) for v in per])),
            "classes_predicted": int(len(np.unique(pte[scored]))),
            "epochs_run": len(hist), "best_heldout_f1": best, "history": hist}
        print(f"[{name}] supervised macro-F1 {res['corpora'][name]['macro_f1']:.2f}", flush=True)
        C.save_json(res, a.out)


if __name__ == "__main__":
    main()
