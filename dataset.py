"""
Turn features.parquet into train/val/test tensors.

Two things here are load-bearing and are the first thing an interviewer will
poke at:

1. TEMPORAL SPLIT, never random. A random split lets the model see a user's
   Friday behaviour while predicting their Tuesday, and lets a track's future
   popularity inform its past. Offline AUC goes up, production performance does
   not. We cut the timeline: [....train....][val][test].

2. VOCABULARIES AND SCALERS ARE FIT ON TRAIN ONLY. Any user or track that first
   appears in val/test maps to index 0 (the OOV/PAD row), which is exactly what
   happens on day one in production. Normalisation statistics likewise.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from .config import FEATURES_PARQUET
from .features import (CONTEXT_CAT, CONTEXT_CAT_SIZES, CONTEXT_NUM, CROSS_NUM,
                       HIST_COLS, ITEM_NUM)


@dataclass
class Split:
    user: torch.Tensor
    cat: torch.Tensor
    ctx: torch.Tensor
    hist: torch.Tensor
    track: torch.Tensor
    artist: torch.Tensor
    genre: torch.Tensor
    item: torch.Tensor
    cross: torch.Tensor
    y: torch.Tensor
    meta: pd.DataFrame          # kept un-tensorised for slice analysis

    def __len__(self):
        return len(self.y)

    def tensors(self):
        return (self.user, self.cat, self.ctx, self.hist,
                self.track, self.artist, self.genre, self.item, self.cross)


class Vocab:
    """Maps raw ids -> contiguous 1..N. Everything unseen collapses to 0."""

    def __init__(self, values):
        uniq = np.unique(np.asarray(values))
        self.lookup = {int(v): i + 1 for i, v in enumerate(uniq)}
        self.size = len(uniq)

    def __call__(self, values):
        return np.fromiter((self.lookup.get(int(v), 0) for v in np.asarray(values)),
                           dtype=np.int64, count=len(values))


def load(path=FEATURES_PARQUET, val_days=7, test_days=7, verbose=True):
    df = pd.read_parquet(path)
    df["ts"] = pd.to_datetime(df["ts"])
    df = df.sort_values("ts", kind="stable").reset_index(drop=True)

    tmax = df.ts.max()
    test_start = tmax - pd.Timedelta(days=test_days)
    val_start = test_start - pd.Timedelta(days=val_days)

    tr = df[df.ts < val_start]
    va = df[(df.ts >= val_start) & (df.ts < test_start)]
    te = df[df.ts >= test_start]

    if verbose:
        for name, d in (("train", tr), ("val", va), ("test", te)):
            print(f"[data] {name:5s} {len(d):>9,} rows  "
                  f"{d.ts.min().date()} .. {d.ts.max().date()}  "
                  f"skip={d.label_skip.mean():.4f}")

    vocabs = dict(
        user=Vocab(tr.user_id), track=Vocab(tr.track_id),
        artist=Vocab(tr.artist_id), genre=Vocab(tr.genre_id),
    )

    ctx_mu, ctx_sd = tr[CONTEXT_NUM].mean(), tr[CONTEXT_NUM].std().replace(0, 1)
    itm_mu, itm_sd = tr[ITEM_NUM].mean(), tr[ITEM_NUM].std().replace(0, 1)
    crs_mu, crs_sd = tr[CROSS_NUM].mean(), tr[CROSS_NUM].std().replace(0, 1)

    def make(d: pd.DataFrame) -> Split:
        hist = np.stack([vocabs["track"](d[c].to_numpy()) for c in HIST_COLS], axis=1)
        cat = np.stack([d[c].to_numpy().astype(np.int64).clip(0, CONTEXT_CAT_SIZES[c] - 1)
                        for c in CONTEXT_CAT], axis=1)
        return Split(
            user=torch.from_numpy(vocabs["user"](d.user_id.to_numpy())),
            cat=torch.from_numpy(cat),
            ctx=torch.from_numpy(((d[CONTEXT_NUM] - ctx_mu) / ctx_sd)
                                 .to_numpy(dtype=np.float32).copy()),
            hist=torch.from_numpy(hist),
            track=torch.from_numpy(vocabs["track"](d.track_id.to_numpy())),
            artist=torch.from_numpy(vocabs["artist"](d.artist_id.to_numpy())),
            genre=torch.from_numpy(vocabs["genre"](d.genre_id.to_numpy())),
            item=torch.from_numpy(((d[ITEM_NUM] - itm_mu) / itm_sd)
                                  .to_numpy(dtype=np.float32).copy()),
            cross=torch.from_numpy(((d[CROSS_NUM] - crs_mu) / crs_sd)
                                   .to_numpy(dtype=np.float32).copy()),
            y=torch.from_numpy(d.label_skip.to_numpy().astype(np.float32).copy()),
            meta=d[["ts", "user_id", "track_id", "genre_id", "hour_of_day",
                    "position_in_session", "trk_is_cold", "usr_is_cold",
                    "label_skip"]].reset_index(drop=True),
        )

    splits = dict(train=make(tr), val=make(va), test=make(te))
    scalers = dict(ctx_mu=ctx_mu, ctx_sd=ctx_sd, itm_mu=itm_mu, itm_sd=itm_sd,
                   crs_mu=crs_mu, crs_sd=crs_sd)

    if verbose:
        oov = (splits["test"].track == 0).float().mean().item()
        print(f"[data] vocab: {vocabs['user'].size:,} users / "
              f"{vocabs['track'].size:,} tracks / {vocabs['artist'].size:,} artists")
        print(f"[data] cold (OOV) tracks in test: {oov:.2%}")

    return splits, vocabs, scalers


def batches(split: Split, batch_size: int, shuffle: bool, generator=None):
    n = len(split)
    idx = torch.randperm(n, generator=generator) if shuffle else torch.arange(n)
    t = split.tensors()
    for lo in range(0, n, batch_size):
        j = idx[lo:lo + batch_size]
        yield tuple(x[j] for x in t), split.y[j]
