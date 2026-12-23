"""Metric helpers. Thin wrappers over sklearn plus the ones it doesn't ship."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             log_loss, roc_auc_score)


def roc_auc(y, p):
    return float(roc_auc_score(y, p))


def pr_auc(y, p):
    return float(average_precision_score(y, p))


def logloss(y, p):
    return float(log_loss(y, np.clip(p, 1e-7, 1 - 1e-7), labels=[0, 1]))


def brier(y, p):
    return float(brier_score_loss(y, p))


def ece(y, p, bins=15):
    """Expected Calibration Error: mean |predicted - observed| over probability
    bins, weighted by bin population. 0 = perfectly calibrated."""
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    err = 0.0
    for b in range(bins):
        m = idx == b
        if m.sum() == 0:
            continue
        err += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(err)


def reliability(y, p, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1)
    rows = []
    for b in range(bins):
        m = idx == b
        if m.sum() == 0:
            continue
        rows.append(dict(bin_lo=edges[b], bin_hi=edges[b + 1], n=int(m.sum()),
                         mean_pred=float(p[m].mean()), observed=float(y[m].mean())))
    return rows


def confusion(y, p, thr):
    yhat = (p >= thr).astype(int)
    tp = int(((yhat == 1) & (y == 1)).sum())
    fp = int(((yhat == 1) & (y == 0)).sum())
    fn = int(((yhat == 0) & (y == 1)).sum())
    tn = int(((yhat == 0) & (y == 0)).sum())
    return dict(tp=tp, fp=fp, fn=fn, tn=tn,
                precision=tp / max(tp + fp, 1),
                recall=tp / max(tp + fn, 1),
                fpr=fp / max(fp + tn, 1),
                accuracy=(tp + tn) / max(len(y), 1))


def cost_optimal_threshold(y, p, fp_cost_ratio, grid=None):
    """Pick the decision threshold that minimises expected cost.

    We are choosing whether to SERVE a track. The two errors are not symmetric:

      * serving a track the user then skips  -> a bad recommendation. In skip-
        classifier terms this is a FALSE NEGATIVE (we said 'won't skip', they
        skipped). This is the expensive one: it burns the slot, it teaches the
        user the product doesn't know them, and if it's a genre they actively
        dislike it can end the session.
      * withholding a track the user would actually have enjoyed -> a false
        positive of the skip classifier. Cheap: the catalogue has 100M more
        tracks and they'll never know.

    `fp_cost_ratio` is the price of a bad recommendation relative to a missed
    good one. At 4.0 the optimiser is willing to filter out four enjoyable
    tracks to avoid serving one dud, which drags the serving threshold well
    below 0.5.
    """
    grid = np.linspace(0.02, 0.98, 97) if grid is None else grid
    best, best_thr = None, 0.5
    for thr in grid:
        c = confusion(y, p, thr)
        cost = fp_cost_ratio * c["fn"] + 1.0 * c["fp"]
        if best is None or cost < best:
            best, best_thr = cost, float(thr)
    return best_thr, confusion(y, p, best_thr)


def precision_at_k(y_skip, p_skip, k_frac=0.10):
    """Of the k% of impressions the model is MOST confident are safe, what share
    were actually completed? This is the number that matters for a top-N feed."""
    n = max(1, int(len(p_skip) * k_frac))
    order = np.argsort(p_skip)[:n]           # lowest predicted skip prob = safest
    return float(1.0 - y_skip[order].mean())


class PlattScaler:
    """One-parameter-per-term logistic recalibration fit on validation logits.
    Undoes the calibration damage done by pos_weight."""

    def __init__(self):
        self.a, self.b = 1.0, 0.0

    def fit(self, logits, y, iters=300, lr=0.05):
        import torch
        z = torch.as_tensor(logits, dtype=torch.float32)
        t = torch.as_tensor(y, dtype=torch.float32)
        a = torch.ones(1, requires_grad=True)
        b = torch.zeros(1, requires_grad=True)
        opt = torch.optim.Adam([a, b], lr=lr)
        lf = torch.nn.BCEWithLogitsLoss()
        for _ in range(iters):
            opt.zero_grad()
            lf(a * z + b, t).backward()
            opt.step()
        self.a, self.b = float(a.detach()), float(b.detach())
        return self

    def __call__(self, logits):
        return 1.0 / (1.0 + np.exp(-(self.a * np.asarray(logits) + self.b)))
