"""
Train the two-tower skip predictor.

Run:  python -m src.train --epochs 6 --scale-note small

WHY BINARY CROSS-ENTROPY AND NOT MSE
------------------------------------
The label is a Bernoulli event (skipped / not skipped), and what we actually
want out of the model is P(skip | user, context, track) -- a probability we can
threshold and rank with.

  * BCE is the negative log-likelihood of a Bernoulli. Minimising it is maximum
    likelihood estimation, so the minimiser is the true conditional probability.
    MSE on a 0/1 target also has its minimum at E[y|x], but it gets there far
    worse, for three concrete reasons below.

  * GRADIENTS. With a sigmoid output, MSE's gradient carries a factor of
    sigma'(z) = p(1-p). When the model is confidently wrong (p -> 1, y = 0) that
    factor goes to zero and learning stalls exactly where the loss is largest.
    BCE-with-logits cancels that term analytically: dL/dz = p - y. The gradient
    is proportional to the error, so confident mistakes produce the largest
    updates. This is not a small effect -- it is the difference between the
    model fixing its worst errors and ignoring them.

  * CONVEXITY. BCE composed with a sigmoid is convex in the logits; MSE composed
    with a sigmoid is not, and introduces spurious flat regions.

  * PENALTY SHAPE. BCE is unbounded: predicting 0.999 when the truth is 0 costs
    ~6.9 nats. MSE caps that error at 1.0. For a ranking system, being
    catastrophically confident about a track the user hates should be expensive.

  * CALIBRATION. Because BCE is a strictly proper scoring rule, the optimum is a
    calibrated probability. We depend on that downstream: the serving threshold
    and the cost-weighted decision rule in evaluate.py are only meaningful if
    p = 0.7 really means 70% of such plays get skipped. MSE is also proper, but
    the optimisation pathology above means you rarely reach the optimum.

CLASS IMBALANCE: roughly 1 in 3 plays is a skip, so we pass pos_weight to
BCEWithLogitsLoss. Note this deliberately DE-calibrates the raw output (it
inflates predicted skip probability), so evaluate.py refits a scalar
recalibration on validation before reporting Brier / ECE. Weighting for
optimisation and calibrating for decisions are separate jobs.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn

from .config import ARTIFACTS, TrainConfig
from .dataset import batches, load
from .features import (CONTEXT_CAT, CONTEXT_CAT_SIZES, CONTEXT_NUM,
                       CROSS_NUM, ITEM_NUM)
from .metrics import pr_auc, roc_auc


def predict(model, split, batch_size=8192, which="full"):
    """which='full' -> stage-2 reranked logit; 'retrieval' -> factorised logit."""
    model.eval()
    out = []
    with torch.no_grad():
        for xb, _ in batches(split, batch_size, shuffle=False):
            z_full, z_ret = model(*xb)
            out.append(z_full if which == "full" else z_ret)
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--emb-dim", type=int, default=None)
    ap.add_argument("--tower-dim", type=int, default=None)
    ap.add_argument("--seq-encoder", default="gru", choices=["gru", "mean"])
    ap.add_argument("--no-pos-weight", action="store_true")
    ap.add_argument("--aux-weight", type=float, default=0.4,
                    help="weight on the retrieval-only auxiliary loss")
    args = ap.parse_args()

    cfg = TrainConfig()
    for k in ("epochs", "batch_size", "lr", "emb_dim", "tower_dim"):
        v = getattr(args, k)
        if v is not None:
            setattr(cfg, k, v)

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    g = torch.Generator().manual_seed(cfg.seed)
    torch.set_num_threads(max(1, torch.get_num_threads()))

    splits, vocabs, scalers = load(val_days=cfg.val_days, test_days=cfg.test_days)
    tr, va = splits["train"], splits["val"]

    from .model import TwoTower
    model = TwoTower(
        n_users=vocabs["user"].size, n_tracks=vocabs["track"].size,
        n_artists=vocabs["artist"].size, n_genres=vocabs["genre"].size,
        n_ctx_num=len(CONTEXT_NUM), n_item_num=len(ITEM_NUM),
        n_cross_num=len(CROSS_NUM),
        cat_sizes=[CONTEXT_CAT_SIZES[c] for c in CONTEXT_CAT],
        emb_dim=cfg.emb_dim, tower_dim=cfg.tower_dim,
        hidden=cfg.hidden, dropout=cfg.dropout, seq_encoder=args.seq_encoder,
    )
    n_par = sum(p.numel() for p in model.parameters())
    print(f"[train] two-tower: {n_par:,} parameters, seq_encoder={args.seq_encoder}")

    pos = float(tr.y.mean())
    pw = None if args.no_pos_weight else torch.tensor((1 - pos) / pos)
    print(f"[train] train skip rate={pos:.4f}  pos_weight={None if pw is None else round(float(pw),3)}")
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = (len(tr) + cfg.batch_size - 1) // cfg.batch_size
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=cfg.lr, total_steps=steps * cfg.epochs, pct_start=0.25)

    best, best_state, bad, history = -1.0, None, 0, []
    for ep in range(1, cfg.epochs + 1):
        model.train()
        t0, tot, seen = time.time(), 0.0, 0
        for i, (xb, yb) in enumerate(batches(tr, cfg.batch_size, shuffle=True, generator=g)):
            opt.zero_grad(set_to_none=True)
            z_full, z_ret = model(*xb)
            # main objective on the served score + auxiliary objective that keeps
            # the towers usable on their own for stage-1 retrieval
            loss = loss_fn(z_full, yb) + args.aux_weight * loss_fn(z_ret, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            tot += loss.item() * len(yb)
            seen += len(yb)
            if i % 50 == 0:
                print(f"\r  ep{ep} step {i}/{steps} loss={tot/seen:.4f}", end="", flush=True)

        y = va.y.numpy()
        p = torch.sigmoid(predict(model, va, which="full")).numpy()
        p_ret = torch.sigmoid(predict(model, va, which="retrieval")).numpy()
        auc, pra = roc_auc(y, p), pr_auc(y, p)
        auc_ret = roc_auc(y, p_ret)
        history.append(dict(epoch=ep, train_loss=tot / seen, val_auc=auc,
                            val_pr_auc=pra, val_auc_retrieval_only=auc_ret))
        print(f"\r  ep{ep} train_loss={tot/seen:.4f}  val_auc={auc:.4f}  "
              f"val_pr_auc={pra:.4f}  val_auc(towers only)={auc_ret:.4f}  "
              f"({time.time()-t0:.0f}s)   ")

        if pra > best + 1e-4:
            best, bad = pra, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg.patience:
                print(f"[train] early stop at epoch {ep} (best val PR-AUC {best:.4f})")
                break

    model.load_state_dict(best_state)
    torch.save({
        "state_dict": model.state_dict(),
        "vocabs": {k: v.lookup for k, v in vocabs.items()},
        "scalers": {k: v.to_dict() for k, v in scalers.items()},
        "config": {**cfg.__dict__, "seq_encoder": args.seq_encoder,
                   "aux_weight": args.aux_weight},
        "sizes": {k: v.size for k, v in vocabs.items()},
    }, ARTIFACTS / "model.pt")
    (ARTIFACTS / "history.json").write_text(json.dumps(history, indent=2))
    print(f"[train] saved -> artifacts/model.pt")


if __name__ == "__main__":
    main()
