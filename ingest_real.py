"""
Real-data adapters.

Everything downstream of this file -- the SQL, the model, the evaluation, the
serving layer -- reads exactly four parquet files:

    users.parquet    user_id, country
    artists.parquet  artist_id, genre_id, genre
    tracks.parquet   track_id, artist_id, genre_id, duration_ms, popularity,
                     + the nine acoustic columns in config.ACOUSTIC_COLS
    listens.parquet  session_id, user_id, track_id, ts, position_in_session,
                     ms_played, device, shuffle, skipped

So swapping synthetic data for a real dataset is an adapter change, nothing else.
That separation is the point: `simulate.py` and `ingest_real.py` are
interchangeable producers of the same contract.

--------------------------------------------------------------------------
OPTION A -- Last.fm 1K users        (recommended: ~2.5 GB, 19M plays)
--------------------------------------------------------------------------
  http://ocelma.net/MusicRecommendationDataset/lastfm-1K.html
  File: userid-timestamp-artid-artname-traid-traname.tsv

    python -m src.ingest_real lastfm --path ~/Downloads/lastfm-1k.tsv

  The dataset records *when* each track started, never how long it played, so
  the skip label is DERIVED: if the next play by the same user started less than
  30 s later, the current track was skipped. This is the standard proxy and it
  is honest -- but note it cannot see a skip on the last track of a session, so
  those rows are dropped rather than silently labelled 0.

  There are no audio features and no genre tags either. Rather than fabricate
  them, we learn a low-rank representation from co-listening (truncated SVD on
  the user x artist matrix) and use KMeans over it as a stand-in "genre". These
  are latent style clusters, not real genres, and the README says so.

--------------------------------------------------------------------------
OPTION B -- Spotify Sequential Skip Prediction (WSDM Cup 2019)
--------------------------------------------------------------------------
  https://www.crowdai.org/challenges/spotify-sequential-skip-prediction-challenge
  Use the *mini* sample (log_mini.csv + tf_mini.csv, ~50 MB) on a laptop.

    python -m src.ingest_real spotify --log log_mini.csv --tf tf_mini.csv

  This one has real skip labels and real audio features. Its catch is the
  opposite of Last.fm's: sessions are ANONYMISED, so there is no user_id at all.
  A two-tower needs a user side, so we treat each session as its own user. That
  means the user tower learns session-level intent rather than long-run taste,
  and the user-ID embedding is close to useless. Say this out loud in an
  interview -- being able to name what your data cannot support is worth more
  than a slightly higher AUC.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .config import ACOUSTIC_COLS, DATA, GENRES, N_GENRES, SKIP_THRESHOLD_MS

SESSION_GAP_S = 30 * 60          # a >30 min silence starts a new session


# --------------------------------------------------------------------------- #
def _latent_genres(listens: pd.DataFrame, n_artists: int, k=N_GENRES, seed=0):
    """No tag data? Learn style clusters from co-listening instead of inventing
    labels. Truncated SVD on the user x artist count matrix, then KMeans."""
    from scipy.sparse import csr_matrix
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.decomposition import TruncatedSVD

    g = listens.groupby(["user_id", "artist_id"]).size().reset_index(name="n")
    M = csr_matrix((np.log1p(g.n), (g.user_id, g.artist_id)))
    dim = min(48, min(M.shape) - 1)
    emb = TruncatedSVD(n_components=dim, random_state=seed).fit(M).components_.T
    emb = np.pad(emb, ((0, max(0, n_artists - emb.shape[0])), (0, 0)))[:n_artists]
    km = MiniBatchKMeans(n_clusters=k, random_state=seed, n_init=5).fit(emb)
    return km.labels_.astype(np.int32), emb


def _sessionize(df: pd.DataFrame) -> pd.DataFrame:
    """Assign session ids from inter-play gaps, and position within session."""
    df = df.sort_values(["user_id", "ts"], kind="stable").reset_index(drop=True)
    gap = df.groupby("user_id").ts.diff().dt.total_seconds()
    new = (gap.isna() | (gap > SESSION_GAP_S)).to_numpy()
    df["session_id"] = np.cumsum(new) - 1
    df["position_in_session"] = df.groupby("session_id").cumcount().astype(np.int32)
    return df


# --------------------------------------------------------------------------- #
def lastfm(path, max_rows=None, min_user_plays=200, min_track_plays=5, seed=0):
    cols = ["user", "ts", "artist_mbid", "artist", "track_mbid", "track"]
    print(f"[ingest] reading {path} ...")
    df = pd.read_csv(path, sep="\t", header=None, names=cols, nrows=max_rows,
                     quoting=3, on_bad_lines="skip")
    df = df.dropna(subset=["user", "ts", "artist", "track"])
    df["ts"] = pd.to_datetime(df.ts, format="mixed", utc=True, errors="coerce")
    df = df.dropna(subset=["ts"])
    df["ts"] = df.ts.dt.tz_localize(None)
    print(f"[ingest] {len(df):,} raw plays")

    # prune the long tail before building ids -- keeps embedding tables sane
    df = df[df.groupby("user").user.transform("size") >= min_user_plays]
    key = df.artist.str.strip() + " \u2014 " + df.track.str.strip()
    df = df[key.groupby(key).transform("size") >= min_track_plays]
    key = key.loc[df.index]
    print(f"[ingest] {len(df):,} plays after pruning")

    df["user_id"] = pd.factorize(df.user)[0]
    df["artist_id"] = pd.factorize(df.artist.str.strip())[0]
    df["track_id"], track_names = pd.factorize(key)

    df = _sessionize(df)

    # ---- derived skip label -------------------------------------------------
    nxt = df.groupby("session_id").ts.shift(-1)
    delta = (nxt - df.ts).dt.total_seconds()
    df["ms_played"] = (delta.clip(upper=600) * 1000)
    last_in_session = delta.isna()
    n_last = int(last_in_session.sum())
    df = df[~last_in_session].copy()          # no next play -> label unknowable
    df["ms_played"] = df.ms_played.astype(np.int64)
    df["skipped"] = (df.ms_played < SKIP_THRESHOLD_MS).astype(np.int8)
    print(f"[ingest] dropped {n_last:,} session-final plays (skip not observable)")
    print(f"[ingest] derived skip rate = {df.skipped.mean():.3f}")

    n_artists = int(df.artist_id.max()) + 1
    genre_of_artist, art_emb = _latent_genres(df, n_artists, seed=seed)
    df["genre_id"] = genre_of_artist[df.artist_id.to_numpy()]

    # ---- catalogue ----------------------------------------------------------
    trk = (df.groupby("track_id")
             .agg(artist_id=("artist_id", "first"), genre_id=("genre_id", "first"),
                  plays=("track_id", "size"),
                  duration_ms=("ms_played", lambda s: int(np.clip(s.max(), 60_000, 600_000))))
             .reset_index())
    trk["popularity"] = (100 * trk.plays / trk.plays.max()).round(2)

    # Acoustic slots: no real audio features in this dataset. Fill them with the
    # artist's co-listening SVD coordinates (standardised) so the columns carry
    # genuine signal instead of zeros -- and label them honestly as such.
    v = art_emb[trk.artist_id.to_numpy()][:, :len(ACOUSTIC_COLS)]
    v = (v - v.mean(0)) / (v.std(0) + 1e-9)
    for i, c in enumerate(ACOUSTIC_COLS):
        trk[c] = v[:, i].astype(np.float32) if i < v.shape[1] else np.float32(0)
    trk["genre"] = [GENRES[g % len(GENRES)] for g in trk.genre_id]
    trk = trk.drop(columns=["plays"])

    art = (df.groupby("artist_id").genre_id.first().reset_index())
    art["genre"] = [GENRES[g % len(GENRES)] for g in art.genre_id]

    listens = df[["session_id", "user_id", "track_id", "ts", "position_in_session",
                  "ms_played", "skipped"]].copy()
    listens["device"] = np.int8(0)      # not recorded in this dataset
    listens["shuffle"] = np.int8(1)

    users = pd.DataFrame(dict(user_id=np.arange(df.user_id.max() + 1), country="NA"))
    _write(users, trk, art, listens, note=f"{len(track_names):,} distinct tracks")


# --------------------------------------------------------------------------- #
def spotify(log_path, tf_path):
    print(f"[ingest] reading {log_path} / {tf_path} ...")
    log = pd.read_csv(log_path)
    tf = pd.read_csv(tf_path)

    tf = tf.rename(columns={tf.columns[0]: "track_key"})
    log = log.rename(columns={"track_id_clean": "track_key"})
    log = log.merge(tf, on="track_key", how="inner")
    print(f"[ingest] {len(log):,} joined rows")

    log["track_id"] = pd.factorize(log.track_key)[0]
    # No user id exists in this dataset -- session IS the user. See module docstring.
    log["user_id"] = pd.factorize(log.session_id)[0]
    log["session_id"] = log.user_id

    # skip_2 = skipped before the track was mostly played. The dataset's own
    # definition, and the one the WSDM Cup scored on.
    log["skipped"] = log["skip_2"].astype(np.int8)
    log["position_in_session"] = log.session_position.astype(np.int32) - 1
    log["ts"] = (pd.to_datetime(log.date)
                 + pd.to_timedelta(log.hour_of_day, unit="h")
                 + pd.to_timedelta(log.position_in_session * 3, unit="m"))
    log["ms_played"] = np.where(log.skipped == 1, 15_000, 200_000).astype(np.int64)
    log["device"] = np.int8(0)
    log["shuffle"] = log.get("hist_user_behavior_is_shuffle", pd.Series(1, index=log.index)).astype(np.int8)

    # map the dataset's audio features onto our nine acoustic slots
    src = ["danceability", "energy", "valence", "acousticness", "instrumentalness",
           "speechiness", "liveness", "tempo", "loudness"]
    trk = log.groupby("track_id").first().reset_index()
    for dst, s in zip(ACOUSTIC_COLS, src):
        x = trk[s].astype(np.float32) if s in trk else np.zeros(len(trk), np.float32)
        trk[dst] = ((x - x.mean()) / (x.std() + 1e-9)).astype(np.float32) \
            if dst.endswith("_z") else x.astype(np.float32)

    from sklearn.cluster import KMeans
    feats = trk[ACOUSTIC_COLS].to_numpy(np.float32)
    trk["genre_id"] = KMeans(N_GENRES, n_init=5, random_state=0).fit_predict(feats)
    trk["artist_id"] = trk.genre_id            # no artist field in the mini release
    trk["duration_ms"] = (trk.get("duration", pd.Series(210, index=trk.index)) * 1000).astype(np.int64)
    trk["popularity"] = (trk.get("us_popularity_estimate", pd.Series(50.0, index=trk.index))).astype(np.float32)
    trk["genre"] = [GENRES[g % len(GENRES)] for g in trk.genre_id]
    trk = trk[["track_id", "artist_id", "genre_id", "duration_ms", "popularity",
               "genre"] + ACOUSTIC_COLS]

    gmap = trk.set_index("track_id").genre_id
    log["genre_id"] = log.track_id.map(gmap)
    art = trk[["artist_id", "genre_id", "genre"]].drop_duplicates("artist_id")

    listens = log[["session_id", "user_id", "track_id", "ts", "position_in_session",
                   "ms_played", "device", "shuffle", "skipped"]]
    users = pd.DataFrame(dict(user_id=np.arange(log.user_id.max() + 1), country="NA"))
    _write(users, trk, art, listens,
           note="sessions used as pseudo-users (dataset has no user ids)")


# --------------------------------------------------------------------------- #
def _write(users, tracks, artists, listens, note=""):
    listens = listens.sort_values(["user_id", "ts"], kind="stable").reset_index(drop=True)
    DATA.mkdir(parents=True, exist_ok=True)
    users.to_parquet(DATA / "users.parquet", index=False)
    tracks.to_parquet(DATA / "tracks.parquet", index=False)
    artists.to_parquet(DATA / "artists.parquet", index=False)
    listens.to_parquet(DATA / "listens.parquet", index=False)
    print(f"[ingest] wrote {len(listens):,} events, {len(users):,} users, "
          f"{len(tracks):,} tracks -> data/")
    print(f"[ingest] skip rate {listens.skipped.mean():.3f} | "
          f"{listens.ts.min()} .. {listens.ts.max()}")
    if note:
        print(f"[ingest] note: {note}")
    print("[ingest] next: python -m src.features")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("lastfm")
    a.add_argument("--path", required=True)
    a.add_argument("--max-rows", type=int, default=None,
                   help="cap rows read -- use ~3000000 for a first laptop run")
    a.add_argument("--min-user-plays", type=int, default=200)
    a.add_argument("--min-track-plays", type=int, default=5)

    b = sub.add_parser("spotify")
    b.add_argument("--log", required=True)
    b.add_argument("--tf", required=True)

    args = ap.parse_args()
    if args.cmd == "lastfm":
        lastfm(args.path, args.max_rows, args.min_user_plays, args.min_track_plays)
    else:
        spotify(args.log, args.tf)


if __name__ == "__main__":
    main()
