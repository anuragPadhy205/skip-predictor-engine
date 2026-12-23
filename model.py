"""
Two-Tower network for skip prediction.

                 USER / CONTEXT TOWER                 ITEM TOWER
        user_id emb ─┐                        track_id emb ─┐
        hour/dow/dev ┤                        artist_id emb ┤
        session state├─► MLP ─► u ∈ R^d       genre_id  emb ├─► MLP ─► v ∈ R^d
        user history ┘                        acoustic +    ┘
        (GRU over last 8 tracks)              rolling stats

                    logit = <u, v> + b_user + b_item + b_0
                    p(skip) = sigmoid(logit)

WHY THE INTERACTION IS ONLY A DOT PRODUCT
-----------------------------------------
It would be easy to concatenate u and v and push them through another MLP -- and
that would score a bit better offline. It would also destroy the entire point of
the architecture. Because the towers never see each other, all N item vectors can
be precomputed offline and dumped into an ANN index (FAISS/HNSW/ScaNN). At request
time you run the user tower ONCE and do an approximate nearest-neighbour lookup:
O(log N) instead of O(N) forward passes. A cross-network forces a full scan of the
catalogue per request. The dot product is the constraint that makes it servable.

The per-tower bias terms preserve this: <u,v> + b_u + b_v is exactly
<[u, b_u, 1], [v, 1, b_v]>, i.e. still an inner product in d+2 dimensions, so
ANN retrieval is unaffected.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def mlp(in_dim, hidden, out_dim, dropout):
    layers, d = [], in_dim
    for h in hidden:
        layers += [nn.Linear(d, h), nn.LayerNorm(h), nn.GELU(), nn.Dropout(dropout)]
        d = h
    layers += [nn.Linear(d, out_dim)]
    return nn.Sequential(*layers)


class SequenceEncoder(nn.Module):
    """Encodes the user's last K tracks. Shares the item-ID embedding table with
    the item tower, so 'what I just listened to' and 'what you're about to play
    me' live in the same vector space."""

    def __init__(self, item_emb: nn.Embedding, out_dim: int, kind: str = "gru"):
        super().__init__()
        self.item_emb = item_emb
        self.kind = kind
        d = item_emb.embedding_dim
        if kind == "gru":
            self.rnn = nn.GRU(d, out_dim, batch_first=True)
        else:
            self.proj = nn.Linear(2 * d, out_dim)
        self.out_dim = out_dim

    def forward(self, hist_ids):                 # (B, K) -- 0 is the PAD index
        mask = (hist_ids != 0).float().unsqueeze(-1)        # (B, K, 1)
        e = self.item_emb(hist_ids) * mask                  # (B, K, D)
        if self.kind == "gru":
            # feed oldest -> newest so the final hidden state is the freshest
            _, h = self.rnn(torch.flip(e, dims=[1]))
            return h.squeeze(0)
        denom = mask.sum(1).clamp(min=1.0)
        return self.proj(torch.cat([e.sum(1) / denom, e.max(1).values], dim=-1))


class TwoTower(nn.Module):
    def __init__(self, n_users, n_tracks, n_artists, n_genres,
                 n_ctx_num, n_item_num, cat_sizes, n_cross_num=0,
                 emb_dim=32, tower_dim=64, hidden=(256, 128), dropout=0.15,
                 seq_encoder="gru"):
        super().__init__()
        # index 0 in every table is reserved for PAD / unseen-at-training-time
        self.user_emb = nn.Embedding(n_users + 1, emb_dim, padding_idx=0)
        self.track_emb = nn.Embedding(n_tracks + 1, emb_dim, padding_idx=0)
        self.artist_emb = nn.Embedding(n_artists + 1, emb_dim // 2, padding_idx=0)
        self.genre_emb = nn.Embedding(n_genres + 1, emb_dim // 4, padding_idx=0)

        self.cat_embs = nn.ModuleList()
        cat_out = 0
        for size in cat_sizes:
            d = max(2, min(8, int(size ** 0.5) + 1))
            self.cat_embs.append(nn.Embedding(size, d))
            cat_out += d

        self.seq = SequenceEncoder(self.track_emb, emb_dim, kind=seq_encoder)

        user_in = emb_dim + cat_out + n_ctx_num + emb_dim          # id + ctx + seq
        item_in = emb_dim + emb_dim // 2 + emb_dim // 4 + n_item_num

        # each tower emits tower_dim coordinates + 1 scalar bias
        self.user_mlp = mlp(user_in, hidden, tower_dim + 1, dropout)
        self.item_mlp = mlp(item_in, hidden, tower_dim + 1, dropout)
        self.global_bias = nn.Parameter(torch.zeros(1))

        # Stage-2 reranking head: sees the retrieval score plus the user x item
        # cross features. Cheap by design -- it only ever runs on the few hundred
        # candidates the ANN index returned, so it is allowed to be non-factorised.
        self.n_cross = n_cross_num
        if n_cross_num:
            self.rerank = nn.Sequential(
                nn.Linear(n_cross_num + 1, 64), nn.GELU(),
                nn.Dropout(dropout), nn.Linear(64, 1))

        for m in self.modules():
            if isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.05)
                if m.padding_idx is not None:
                    with torch.no_grad():
                        m.weight[m.padding_idx].zero_()

    # ---------------------------------------------------------------- towers
    def user_tower(self, user_ids, cat, ctx_num, hist_ids):
        parts = [self.user_emb(user_ids)]
        parts += [emb(cat[:, i]) for i, emb in enumerate(self.cat_embs)]
        parts += [ctx_num, self.seq(hist_ids)]
        out = self.user_mlp(torch.cat(parts, dim=-1))
        return out[:, :-1], out[:, -1]          # (u, b_user)

    def item_tower(self, track_ids, artist_ids, genre_ids, item_num):
        parts = [self.track_emb(track_ids),
                 self.artist_emb(artist_ids),
                 self.genre_emb(genre_ids),
                 item_num]
        out = self.item_mlp(torch.cat(parts, dim=-1))
        return out[:, :-1], out[:, -1]          # (v, b_item)

    # ----------------------------------------------------------------- score
    def retrieval_logit(self, user_ids, cat, ctx_num, hist_ids,
                        track_ids, artist_ids, genre_ids, item_num):
        """Factorised score. This is what the ANN index reproduces."""
        u, bu = self.user_tower(user_ids, cat, ctx_num, hist_ids)
        v, bv = self.item_tower(track_ids, artist_ids, genre_ids, item_num)
        return (u * v).sum(-1) + bu + bv + self.global_bias

    def forward(self, user_ids, cat, ctx_num, hist_ids,
                track_ids, artist_ids, genre_ids, item_num, cross_num=None):
        """Returns (full_logit, retrieval_logit) -- both are logits of P(skip).

        Training optimises BOTH: the full score is what we serve at rerank time,
        while an auxiliary loss on the retrieval score keeps the towers strong
        enough to stand alone in stage 1. Without that auxiliary term the towers
        happily degrade and let the cross head do all the work -- and then
        retrieval, which never sees the cross head, returns garbage.
        """
        z_ret = self.retrieval_logit(user_ids, cat, ctx_num, hist_ids,
                                     track_ids, artist_ids, genre_ids, item_num)
        if self.n_cross and cross_num is not None:
            z = z_ret + self.rerank(
                torch.cat([z_ret.unsqueeze(-1), cross_num], dim=-1)).squeeze(-1)
            return z, z_ret
        return z_ret, z_ret
