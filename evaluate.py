"""
Evaluate the trained model on the held-out (temporally last) test window.

Produces reports/eval.json, reports/eval.md and reports/curves.png.

Run:  python -m src.evaluate

WHAT THIS FILE IS ACTUALLY ARGUING
----------------------------------
AUC alone is close to useless for a recommender. This script reports the three
things that decide whether the system is shippable:

  1. Is the probability CALIBRATED? Every downstream decision (threshold, blend
     weight, exploration budget) assumes p means what it says.
  2. What happens at the OPERATING POINT we'd actually serve at -- not at the
     arbitrary 0.5 cut?
  3. Does it hold up on the SLICES that matter (cold tracks, cold users, late in
     a session, overnight) rather than only on the population average?
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import torch

from .config import ARTIFACTS, REPORTS, TrainConfig
from .dataset import load
from .features import (CONTEXT_CAT, CONTEXT_CAT_SIZES, CONTEXT_NUM,
                       CROSS_NUM, ITEM_NUM)
from .metrics import (PlattScaler, brier, confusion, cost_optimal_threshold, ece,
                      logloss, pr_auc, precision_at_k, reliability, roc_auc)
from .model import TwoTower
from .train import predict


def rebuild(ckpt):
    s = ckpt["sizes"]
    m = TwoTower(
        n_users=s["user"], n_tracks=s["track"], n_artists=s["artist"],
        n_genres=s["genre"], n_ctx_num=len(CONTEXT_NUM), n_item_num=len(ITEM_NUM),
        n_cross_num=len(CROSS_NUM),
        cat_sizes=[CONTEXT_CAT_SIZES[c] for c in CONTEXT_CAT],
        emb_dim=ckpt["config"]["emb_dim"], tower_dim=ckpt["config"]["tower_dim"],
        hidden=tuple(ckpt["config"]["hidden"]), dropout=ckpt["config"]["dropout"],
        seq_encoder=ckpt["config"].get("seq_encoder", "gru"),
    )
    m.load_state_dict(ckpt["state_dict"])
    m.eval()
    return m


def disliked_genres(train_meta, min_plays=8, skip_thresh=0.60):
    """A (user, genre) pair the user demonstrably does not want, derived from
    TRAIN ONLY. This is the ground truth for the false-positive analysis."""
    g = (train_meta.groupby(["user_id", "genre_id"])
         .agg(n=("label_skip", "size"), skip=("label_skip", "mean")))
    return set(map(tuple, g[(g.n >= min_plays) & (g.skip >= skip_thresh)].index))


def main():
    cfg = TrainConfig()
    ckpt = torch.load(ARTIFACTS / "model.pt", weights_only=False)
    splits, vocabs, _ = load(val_days=cfg.val_days, test_days=cfg.test_days, verbose=False)
    model = rebuild(ckpt)

    va, te, tr = splits["val"], splits["test"], splits["train"]
    zval = predict(model, va).numpy()
    zte = predict(model, te).numpy()
    zte_ret = predict(model, te, which="retrieval").numpy()
    yv, yt = va.y.numpy(), te.y.numpy()

    # ---- 1. calibration -----------------------------------------------------
    p_raw = 1 / (1 + np.exp(-zte))
    scaler = PlattScaler().fit(zval, yv)          # fit on val, apply to test
    p = scaler(zte)
    print(f"[eval] Platt recalibration a={scaler.a:.3f} b={scaler.b:.3f}")

    report = {"n_test": int(len(yt)), "test_skip_rate": float(yt.mean())}
    report["ranking"] = dict(auc=roc_auc(yt, p), pr_auc=pr_auc(yt, p),
                             precision_at_10pct=precision_at_k(yt, p, 0.10),
                             precision_at_1pct=precision_at_k(yt, p, 0.01))
    report["calibration"] = dict(
        log_loss_raw=logloss(yt, p_raw), log_loss_calibrated=logloss(yt, p),
        brier_raw=brier(yt, p_raw), brier_calibrated=brier(yt, p),
        ece_raw=ece(yt, p_raw), ece_calibrated=ece(yt, p),
    )
    report["reliability"] = reliability(yt, p)
    # Stage 1 on its own: how much do we lose by dropping the cross features?
    # This is the price of the ANN-servable factorised form.
    report["retrieval_only"] = dict(
        auc=roc_auc(yt, 1 / (1 + np.exp(-zte_ret))),
        pr_auc=pr_auc(yt, 1 / (1 + np.exp(-zte_ret))),
        recall_at_10pct_vs_full=float(
            len(set(np.argsort(zte_ret)[:max(1, len(zte)//10)])
                & set(np.argsort(zte)[:max(1, len(zte)//10)]))
            / max(1, len(zte) // 10)),
    )

    # ---- 2. operating point -------------------------------------------------
    # Threshold is chosen on VALIDATION, then frozen and applied to test.
    pv = scaler(zval)
    thr, _ = cost_optimal_threshold(yv, pv, cfg.fp_cost_ratio)
    report["operating_point"] = dict(
        fp_cost_ratio=cfg.fp_cost_ratio,
        threshold_chosen_on_val=thr,
        test_at_cost_threshold=confusion(yt, p, thr),
        test_at_0p5=confusion(yt, p, 0.5),
    )
    print(f"[eval] cost-optimal serve threshold (val, ratio={cfg.fp_cost_ratio}) = {thr:.3f}")

    # ---- 3. false-positive / bad-recommendation analysis --------------------
    # We SERVE a track when p_skip < threshold. A "bad recommendation" is a
    # served track the user then skipped.
    bad = {}
    for t in (0.20, 0.30, thr, 0.50, 0.70):
        served = p < t
        bad[f"thr_{t:.2f}"] = dict(
            coverage=float(served.mean()),                       # share of catalogue we'd serve
            bad_rec_rate=float(yt[served].mean()) if served.any() else None,
            lift_vs_random=float(yt.mean() / yt[served].mean()) if served.any() and yt[served].mean() > 0 else None,
        )
    report["bad_recommendation_rate"] = bad

    dis = disliked_genres(tr.meta)
    tm = te.meta.copy()
    tm["p"] = p
    tm["is_disliked_genre"] = [
        (u, g) in dis for u, g in zip(tm.user_id, tm.genre_id)]
    base_rate = float(tm.is_disliked_genre.mean())
    k = max(1, int(0.10 * len(tm)))
    model_top = tm.nsmallest(k, "p")
    report["disliked_genre_guard"] = dict(
        pairs_flagged=len(dis),
        share_of_all_impressions=base_rate,
        share_in_model_top10pct=float(model_top.is_disliked_genre.mean()),
        reduction_x=float(base_rate / max(model_top.is_disliked_genre.mean(), 1e-9)),
        skip_rate_on_disliked_impressions=float(tm[tm.is_disliked_genre].label_skip.mean()),
        auc_on_disliked_slice=float(roc_auc(tm[tm.is_disliked_genre].label_skip,
                                            tm[tm.is_disliked_genre].p))
        if tm.is_disliked_genre.sum() > 50 and tm[tm.is_disliked_genre].label_skip.nunique() > 1 else None,
    )

    # ---- 4. slices ----------------------------------------------------------
    tm["hour_bucket"] = pd.cut(tm.hour_of_day, [-1, 5, 11, 17, 23],
                               labels=["night", "morning", "afternoon", "evening"])
    tm["pos_bucket"] = pd.cut(tm.position_in_session, [-1, 2, 6, 14, 999],
                              labels=["0-2", "3-6", "7-14", "15+"])
    slices = {}
    for col in ("hour_bucket", "pos_bucket", "trk_is_cold", "usr_is_cold"):
        rows = []
        for key, d in tm.groupby(col, observed=True):
            if len(d) < 200 or d.label_skip.nunique() < 2:
                continue
            rows.append(dict(slice=str(key), n=int(len(d)),
                             skip_rate=float(d.label_skip.mean()),
                             auc=roc_auc(d.label_skip, d.p),
                             log_loss=logloss(d.label_skip, d.p)))
        slices[col] = rows
    report["slices"] = slices

    # ---- 5. baselines -------------------------------------------------------
    bl_path = REPORTS / "baselines.json"
    if bl_path.exists():
        report["baselines"] = json.loads(bl_path.read_text())

    # Freeze the serving contract: calibration params + the threshold, both
    # derived from validation only. serve.py reads this file.
    (ARTIFACTS / "calibration.json").write_text(json.dumps(
        dict(platt_a=scaler.a, platt_b=scaler.b, serve_threshold=thr,
             fp_cost_ratio=cfg.fp_cost_ratio), indent=2))

    (REPORTS / "eval.json").write_text(json.dumps(report, indent=2))
    _write_markdown(report)
    _plot(yt, p, p_raw)
    print(f"[eval] AUC={report['ranking']['auc']:.4f}  "
          f"PR-AUC={report['ranking']['pr_auc']:.4f}  "
          f"ECE={report['calibration']['ece_calibrated']:.4f}")
    print("[eval] -> reports/eval.md, reports/eval.json, reports/curves.png")


def _write_markdown(r):
    L = ["# Skip-prediction evaluation (held-out final week)\n",
         f"- test rows: **{r['n_test']:,}**, observed skip rate: **{r['test_skip_rate']:.3f}**\n",
         "## Ranking\n"]
    L += [f"| metric | value |", "|---|---|"]
    L += [f"| {k} | {v:.4f} |" for k, v in r["ranking"].items()]
    L += ["\n## Calibration\n", "| metric | value |", "|---|---|"]
    L += [f"| {k} | {v:.4f} |" for k, v in r["calibration"].items()]
    if "retrieval_only" in r:
        L += ["\n## Stage 1 alone (factorised towers, no cross features)\n",
              "| metric | value |", "|---|---|"]
        L += [f"| {k} | {v:.4f} |" for k, v in r["retrieval_only"].items()]

    if "baselines" in r:
        L += ["\n## Vs. baselines (same features, same split)\n",
              "| model | AUC | PR-AUC | log loss | P@10% |", "|---|---|---|---|---|"]
        for b in r["baselines"]:
            L.append(f"| {b['model']} | {b['auc']:.4f} | {b['pr_auc']:.4f} | "
                     f"{b['log_loss']:.4f} | {b['precision_at_10pct']:.4f} |")
        L.append(f"| **two_tower** | **{r['ranking']['auc']:.4f}** | "
                 f"**{r['ranking']['pr_auc']:.4f}** | "
                 f"**{r['calibration']['log_loss_calibrated']:.4f}** | "
                 f"**{r['ranking']['precision_at_10pct']:.4f}** |")

    op = r["operating_point"]
    L += [f"\n## Operating point (FP cost ratio = {op['fp_cost_ratio']})\n",
          f"Serve threshold chosen on validation: **{op['threshold_chosen_on_val']:.3f}**\n",
          "| | precision | recall | FPR | accuracy |", "|---|---|---|---|---|"]
    for name, key in (("cost-optimal", "test_at_cost_threshold"), ("naive 0.5", "test_at_0p5")):
        c = op[key]
        L.append(f"| {name} | {c['precision']:.4f} | {c['recall']:.4f} | "
                 f"{c['fpr']:.4f} | {c['accuracy']:.4f} |")

    L += ["\n## Bad-recommendation rate by serve threshold\n",
          "| threshold | coverage | bad-rec rate | lift vs. random |", "|---|---|---|---|"]
    for k, v in r["bad_recommendation_rate"].items():
        L.append(f"| {k.split('_')[1]} | {v['coverage']:.3f} | "
                 f"{(v['bad_rec_rate'] or 0):.4f} | {(v['lift_vs_random'] or 0):.2f}x |")

    d = r["disliked_genre_guard"]
    L += ["\n## Disliked-genre guard\n",
          f"{d['pairs_flagged']:,} (user, genre) pairs flagged as actively disliked from train data.\n",
          f"- share of all test impressions from a disliked genre: **{d['share_of_all_impressions']:.4f}**",
          f"- share inside the model's safest 10%: **{d['share_in_model_top10pct']:.4f}**",
          f"- **{d['reduction_x']:.1f}x reduction**"]

    L += ["\n## Slices\n"]
    for name, rows in r["slices"].items():
        if not rows:
            continue
        L += [f"\n**{name}**\n", "| slice | n | skip rate | AUC | log loss |", "|---|---|---|---|---|"]
        L += [f"| {x['slice']} | {x['n']:,} | {x['skip_rate']:.3f} | {x['auc']:.4f} | "
              f"{x['log_loss']:.4f} |" for x in rows]

    (REPORTS / "eval.md").write_text("\n".join(L) + "\n")


def _plot(y, p, p_raw):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_curve, roc_curve

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))

    fpr, tpr, _ = roc_curve(y, p)
    ax[0].plot(fpr, tpr, lw=2)
    ax[0].plot([0, 1], [0, 1], "--", c="grey", lw=1)
    ax[0].set(title=f"ROC (AUC={roc_auc(y,p):.3f})", xlabel="FPR", ylabel="TPR")

    pr, rc, _ = precision_recall_curve(y, p)
    ax[1].plot(rc, pr, lw=2)
    ax[1].axhline(y.mean(), ls="--", c="grey", lw=1)
    ax[1].set(title=f"Precision-Recall (AP={pr_auc(y,p):.3f})",
              xlabel="recall", ylabel="precision")

    for series, lab in ((p_raw, f"raw (ECE={ece(y,p_raw):.3f})"),
                        (p, f"calibrated (ECE={ece(y,p):.3f})")):
        rows = reliability(y, series)
        ax[2].plot([r["mean_pred"] for r in rows], [r["observed"] for r in rows],
                   "o-", lw=1.6, label=lab)
    ax[2].plot([0, 1], [0, 1], "--", c="grey", lw=1)
    ax[2].set(title="Reliability", xlabel="predicted P(skip)", ylabel="observed")
    ax[2].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(REPORTS / "curves.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
