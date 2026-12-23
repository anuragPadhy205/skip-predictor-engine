"""
Serving: two-stage retrieve-then-rerank. This is the part that makes the project
a *system* rather than a notebook.

    OFFLINE (batch, ~hourly)         ONLINE (per request)
    ------------------------         --------------------
    refresh rolling features         STAGE 1 -- RETRIEVAL
    run the item tower over the        run the user tower ONCE
      whole catalogue                  dot product vs. the item index
    write V (N x d) and b_v            take the M safest candidates
    build the ANN index              STAGE 2 -- RERANK
                                       fetch user x item cross features
                                       for those M only, apply the head
                                       calibrate, threshold, return top K

WHY IT IS SPLIT THIS WAY
------------------------
Stage 1 is factorised on purpose: because the towers never see each other, item
vectors precompute and the lookup becomes an ANN query -- O(log N) instead of N
forward passes. Stage 2 is allowed to break factorisation, because it only ever
runs on a few hundred rows. It uses features that depend on the user AND the item
at once ("how many times has this user played this artist"), which is exactly
what a tower cannot represent.

Getting this boundary wrong is the classic two-tower failure: put a cross feature
in the user tower and it silently freezes at a single value across every
candidate. Offline metrics look fine. Online rankings are garbage.

Run:
    python -m src.serve --demo
    python -m src.serve --user 42 --hour 23 --topk 10
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch

from .config import ARTIFACTS, FEATURES_PARQUET, GENRES
from .evaluate import rebuild
from .features import (CONTEXT_CAT, CONTEXT_CAT_SIZES, CONTEXT_NUM, CROSS_NUM,
                       HIST_COLS, ITEM_NUM)

CANDIDATES = 400          # stage-1 shortlist size handed to the reranker


class Recommender:
    def __init__(self, ckpt_path=ARTIFACTS / "model.pt", features=FEATURES_PARQUET):
        self.ckpt = torch.load(ckpt_path, weights_only=False)
        self.model = rebuild(self.ckpt)
        self.vocab = {k: {int(a): int(b) for a, b in v.items()}
                      for k, v in self.ckpt["vocabs"].items()}
        self.sc = {k: pd.Series(v) for k, v in self.ckpt["scalers"].items()}

        cal_path = ARTIFACTS / "calibration.json"
        cal = json.loads(cal_path.read_text()) if cal_path.exists() else {}
        self.platt_a = cal.get("platt_a", 1.0)
        self.platt_b = cal.get("platt_b", 0.0)
        self.serve_threshold = cal.get("serve_threshold")
        if not cal:
            print("[serve] warning: no artifacts/calibration.json -- run "
                  "`python -m src.evaluate` first for calibrated probabilities")

        df = pd.read_parquet(features)
        df["ts"] = pd.to_datetime(df["ts"])
        # Latest observed state per entity: exactly what the batch job materialises.
        self.catalog = df.sort_values("ts").groupby("track_id").tail(1).set_index("track_id")
        self.user_state = df.sort_values("ts").groupby("user_id").tail(1).set_index("user_id")
        self.history = df[["user_id", "track_id", "artist_id", "genre_id", "label_skip"]]

        # Precomputed user x item aggregates. In production these are feature-store
        # / Redis lookups on the shortlist; here they are pandas group-bys.
        self.ua = self.history.groupby(["user_id", "artist_id"]).size()
        self.ut = self.history.groupby(["user_id", "track_id"]).size()
        self.ug = self.history.groupby(["user_id", "genre_id"]).label_skip.agg(["size", "mean"])

        t0 = time.time()
        self._build_index()
        print(f"[serve] item index: {self.V.shape[0]:,} tracks x {self.V.shape[1]} dims "
              f"({time.time() - t0:.2f}s)")

    # ---------------------------------------------------------- offline stage
    def _build_index(self):
        c = self.catalog
        item_num = torch.from_numpy(
            ((c[ITEM_NUM] - self.sc["itm_mu"][ITEM_NUM]) / self.sc["itm_sd"][ITEM_NUM])
            .to_numpy(dtype=np.float32).copy())
        tid = torch.tensor([self.vocab["track"].get(int(t), 0) for t in c.index])
        aid = torch.tensor([self.vocab["artist"].get(int(a), 0) for a in c.artist_id])
        gid = torch.tensor([self.vocab["genre"].get(int(g), 0) for g in c.genre_id])
        with torch.no_grad():
            V, bv = self.model.item_tower(tid, aid, gid, item_num)
        self.V = V.numpy().astype(np.float32)
        self.bv = bv.numpy().astype(np.float32)
        self.track_ids = c.index.to_numpy()
        self.track_artist = c.artist_id.to_numpy()
        self.track_genre = c.genre_id.to_numpy()
        self.b0 = float(self.model.global_bias.detach())

    # ------------------------------------------------------------- user tower
    def _user_vector(self, user_id, hour, dow, device, shuffle, position, history_ids):
        if user_id not in self.user_state.index:
            raise KeyError(f"unknown user {user_id}")
        s = self.user_state.loc[user_id]

        ctx = s[CONTEXT_NUM].astype(float).copy()
        ctx["position_in_session"] = position
        ctx["session_elapsed_s"] = position * 180
        ctx["session_skips_so_far"] = 0.0
        ctx["session_skip_rate"] = 0.0
        ctx["secs_since_prev"] = 5.0
        ctx_t = torch.from_numpy(
            ((ctx - self.sc["ctx_mu"][CONTEXT_NUM]) / self.sc["ctx_sd"][CONTEXT_NUM])
            .to_numpy(dtype=np.float32)[None, :].copy())

        vals = dict(hour_of_day=hour, day_of_week=dow, device=device,
                    shuffle=shuffle, is_weekend=int(dow in (0, 6)))
        cat = torch.tensor([[min(vals[c], CONTEXT_CAT_SIZES[c] - 1) for c in CONTEXT_CAT]])

        if history_ids is None:
            history_ids = s[HIST_COLS].tolist()
        hist = torch.tensor([[self.vocab["track"].get(int(t), 0) for t in history_ids]])

        uid = torch.tensor([self.vocab["user"].get(int(user_id), 0)])
        with torch.no_grad():
            u, bu = self.model.user_tower(uid, cat, ctx_t, hist)
        return u.numpy()[0].astype(np.float32), float(bu)

    # ------------------------------------------------------- stage-2 features
    def _cross_features(self, user_id, idx):
        art, trk, gen = self.track_artist[idx], self.track_ids[idx], self.track_genre[idx]
        n = len(idx)
        # Vectorised MultiIndex reindex -- one lookup for the whole shortlist.
        # (A per-row .loc loop here costs ~45 ms; this costs ~1 ms.)
        ua = self.ua.reindex(pd.MultiIndex.from_arrays(
            [np.full(n, user_id), art])).fillna(0).to_numpy(np.float32)
        ut = self.ut.reindex(pd.MultiIndex.from_arrays(
            [np.full(n, user_id), trk])).fillna(0).to_numpy(np.float32)
        g = self.ug.reindex(pd.MultiIndex.from_arrays([np.full(n, user_id), gen]))
        gs = g["mean"].fillna(0.35).to_numpy(np.float32)
        gp = g["size"].fillna(0).to_numpy(np.float32)

        raw = pd.DataFrame({
            "log_usr_artist_plays": np.log1p(ua),
            "log_usr_track_plays": np.log1p(ut),
            "usr_genre_skip_30": gs,
            "log_usr_genre_plays": np.log1p(gp),
        })[CROSS_NUM]
        z = (raw - self.sc["crs_mu"][CROSS_NUM]) / self.sc["crs_sd"][CROSS_NUM]
        return torch.from_numpy(z.to_numpy(dtype=np.float32).copy())

    # ---------------------------------------------------------------- request
    def recommend(self, user_id, hour=None, dow=2, device=0, shuffle=1,
                  position=0, topk=10, threshold="auto", history_ids=None,
                  exclude_heard=True, candidates=CANDIDATES):
        hour = int(time.localtime().tm_hour) if hour is None else hour
        if threshold == "auto":
            threshold = self.serve_threshold
        t0 = time.perf_counter()

        # ---- stage 1: one user-tower pass, one matvec over the catalogue ----
        u, bu = self._user_vector(user_id, hour, dow, device, shuffle, position, history_ids)
        z_ret = self.V @ u + self.bv + bu + self.b0
        t1 = time.perf_counter()

        mask = np.ones(len(z_ret), dtype=bool)
        if exclude_heard:
            heard = self.history.loc[self.history.user_id == user_id, "track_id"].unique()
            mask &= ~np.isin(self.track_ids, heard)
        pool = np.flatnonzero(mask)
        if len(pool) == 0:
            return pd.DataFrame(columns=["track_id", "genre", "p_skip"]), {}

        # argpartition, not argsort: O(N) rather than O(N log N). Stands in for
        # the ANN query you would issue against FAISS/HNSW at real catalogue size.
        m = min(candidates, len(pool))
        short = pool[np.argpartition(z_ret[pool], m - 1)[:m]]

        # ---- stage 2: rerank the shortlist with user x item cross features ---
        cross = self._cross_features(user_id, short)
        zr = torch.from_numpy(z_ret[short])
        with torch.no_grad():
            z_full = (zr + self.model.rerank(
                torch.cat([zr.unsqueeze(-1), cross], dim=-1)).squeeze(-1)).numpy()
        t2 = time.perf_counter()

        p = 1.0 / (1.0 + np.exp(-(self.platt_a * z_full + self.platt_b)))
        keep = np.ones(len(p), dtype=bool) if threshold is None else (p < threshold)
        if not keep.any():
            keep = p <= np.min(p)      # everything filtered out: still return the best
        order = np.flatnonzero(keep)[np.argsort(p[np.flatnonzero(keep)])[:topk]]
        sel = short[order]

        timing = dict(stage1_ms=(t1 - t0) * 1e3, stage2_ms=(t2 - t1) * 1e3,
                      total_ms=(time.perf_counter() - t0) * 1e3,
                      catalogue=len(self.track_ids), shortlist=m,
                      passed_threshold=int(keep.sum()))
        out = pd.DataFrame(dict(
            track_id=self.track_ids[sel],
            genre=[GENRES[g] for g in self.track_genre[sel]],
            p_skip=p[order].round(4),
        )).reset_index(drop=True)
        return out, timing

    # ------------------------------------------------------------------ utils
    def user_genre_profile(self, user_id):
        h = self.history[self.history.user_id == user_id]
        g = h.groupby("genre_id").label_skip.agg(["size", "mean"])
        g.index = [GENRES[i] for i in g.index]
        return (g.rename(columns={"size": "plays", "mean": "skip_rate"})
                .sort_values("skip_rate"))

    def heaviest_user(self):
        return int(self.history.user_id.value_counts().idxmax())

    def context_probe(self, user_id, hours=(3, 8, 13, 19, 23)):
        """Hold the user fixed, sweep the clock, and watch the model's opinion of
        high-energy vs. low-energy tracks move. If these two columns track each
        other, the context features are decorative and something is wrong."""
        e = self.catalog.energy.to_numpy()
        lo, hi = e <= np.quantile(e, 0.25), e >= np.quantile(e, 0.75)
        rows = []
        for h in hours:
            u, bu = self._user_vector(user_id, h, 2, 0, 1, 0, None)
            p = 1 / (1 + np.exp(-(self.platt_a * (self.V @ u + self.bv + bu + self.b0)
                                  + self.platt_b)))
            rows.append(dict(hour=h, p_skip_low_energy=round(float(p[lo].mean()), 4),
                             p_skip_high_energy=round(float(p[hi].mean()), 4)))
        d = pd.DataFrame(rows)
        d["high_minus_low"] = (d.p_skip_high_energy - d.p_skip_low_energy).round(4)
        return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", type=int, default=None)
    ap.add_argument("--hour", type=int, default=9)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--demo", action="store_true")
    args = ap.parse_args()

    rec = Recommender()
    uid = args.user if args.user is not None else rec.heaviest_user()
    thr = args.threshold if args.threshold is not None else "auto"

    if args.demo:
        print(f"\n=== user {uid} ===")
        prof = rec.user_genre_profile(uid)
        print("\nhistorical skip rate by genre (low = loves it, high = actively dislikes):")
        print(prof.to_string())
        disliked = set(prof[(prof.plays >= 8) & (prof.skip_rate >= 0.60)].index)
        print(f"\nactively disliked genres: {sorted(disliked) or 'none'}")

        for hour, label in ((8, "08:00 commute"), (23, "23:00 wind-down")):
            df, t = rec.recommend(uid, hour=hour, topk=args.topk, threshold=thr)
            hit = df.genre.isin(disliked).mean() if len(df) else 0.0
            print(f"\n--- {label} ---")
            print(df.to_string(index=False))
            print(f"    from a disliked genre: {hit:.0%}  |  "
                  f"stage1 {t['stage1_ms']:.1f}ms over {t['catalogue']:,} tracks "
                  f"-> {t['shortlist']} shortlisted  |  "
                  f"stage2 {t['stage2_ms']:.1f}ms  |  total {t['total_ms']:.1f}ms")

        print("\n--- context sensitivity: same user, clock swept ---")
        print(rec.context_probe(uid).to_string(index=False))
        print("  (high_minus_low should move with the hour -- if it is flat, the "
              "context features are doing nothing)")
        return

    df, t = rec.recommend(uid, hour=args.hour, topk=args.topk, threshold=thr)
    print(f"\nuser {uid} @ {args.hour:02d}:00 -- {t['total_ms']:.1f} ms")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
