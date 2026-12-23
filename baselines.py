"""
Baselines. A neural recommender that cannot beat a logistic regression on the
same features is a neural recommender that isn't earning its inference cost, and
"I benchmarked against X" is a much better interview answer than a bare AUC.

Ladder, weakest to strongest:
  0. constant   -- predict the global skip rate. Floor for log loss / Brier.
  1. user prior -- the user's own trailing skip rate. Captures "some people skip
                   a lot"; no personalisation of WHICH track.
  2. item prior -- 1 - track 7-day completion rate. Captures "some tracks are
                   duds"; no personalisation at all.
  3. logistic   -- linear model on every engineered feature. Isolates how much of
                   the score comes from feature engineering vs. architecture.
  4. GBDT       -- histogram gradient boosting on the same features. The honest
                   bar: on tabular features, trees usually win. The two-tower's
                   justification is the retrieval property (precomputable item
                   vectors + ANN), not a heroic AUC gain -- and it should still
                   be competitive.

Run:  python -m src.baselines
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import REPORTS, FEATURES_PARQUET
from .features import CONTEXT_CAT, CONTEXT_NUM, ITEM_NUM
from .metrics import brier, logloss, pr_auc, precision_at_k, roc_auc


def evaluate(name, y, p, rows):
    rows.append(dict(model=name, auc=roc_auc(y, p), pr_auc=pr_auc(y, p),
                     log_loss=logloss(y, p), brier=brier(y, p),
                     precision_at_10pct=precision_at_k(y, p, 0.10)))
    print(f"  {name:22s} auc={rows[-1]['auc']:.4f}  pr_auc={rows[-1]['pr_auc']:.4f}  "
          f"logloss={rows[-1]['log_loss']:.4f}  P@10%={rows[-1]['precision_at_10pct']:.4f}")


def main(val_days=7, test_days=7):
    df = pd.read_parquet(FEATURES_PARQUET)
    df["ts"] = pd.to_datetime(df["ts"])
    tmax = df.ts.max()
    test_start = tmax - pd.Timedelta(days=test_days)
    val_start = test_start - pd.Timedelta(days=val_days)
    tr = df[df.ts < val_start]
    te = df[df.ts >= test_start]

    feats = CONTEXT_NUM + ITEM_NUM + CONTEXT_CAT
    Xtr, ytr = tr[feats].to_numpy(np.float32), tr.label_skip.to_numpy()
    Xte, yte = te[feats].to_numpy(np.float32), te.label_skip.to_numpy()
    print(f"[baselines] train={len(tr):,} test={len(te):,} features={len(feats)}")

    rows = []
    evaluate("0_constant", yte, np.full(len(yte), ytr.mean()), rows)
    evaluate("1_user_prior", yte, te.usr_skip_rate_50.to_numpy(), rows)
    evaluate("2_item_prior", yte, 1.0 - te.trk_completion_7d.to_numpy(), rows)

    lr = make_pipeline(StandardScaler(),
                       LogisticRegression(max_iter=2000, C=1.0, n_jobs=-1))
    lr.fit(Xtr, ytr)
    evaluate("3_logistic", yte, lr.predict_proba(Xte)[:, 1], rows)

    gb = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.08, max_leaf_nodes=63,
        early_stopping=True, validation_fraction=0.1, random_state=0)
    gb.fit(Xtr, ytr)
    evaluate("4_gbdt", yte, gb.predict_proba(Xte)[:, 1], rows)

    out = pd.DataFrame(rows)
    out.to_csv(REPORTS / "baselines.csv", index=False)
    (REPORTS / "baselines.json").write_text(json.dumps(rows, indent=2))
    print(f"[baselines] -> reports/baselines.csv")
    return out


if __name__ == "__main__":
    main()
