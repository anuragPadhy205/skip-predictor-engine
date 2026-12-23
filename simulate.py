"""
Generate a realistic synthetic listening log.

Why synthetic?  Two reasons:
  1. The pipeline runs end-to-end on any laptop in minutes, with no 50 GB download.
  2. We KNOW the ground-truth generating process, so we can sanity-check that the
     model recovers real structure instead of memorising noise.

The generator is deliberately built so that every engineered feature downstream
carries genuine signal:

  latent cause in generator            -> feature the model must discover
  -----------------------------------  ------------------------------------------
  user genre affinity (incl. 1-3       user/track embedding dot product,
    actively HATED genres)               user-artist play count
  user acoustic taste vector           acoustic features x user embedding
  track intrinsic quality              track 7-day rolling completion rate
  circadian energy preference          hour-of-day / day-of-week context
  in-session fatigue                   position_in_session, session_elapsed_s
  user base "skippiness"               user rolling skip rate

Run:  python -m src.simulate --scale small --seed 7
"""
from __future__ import annotations

import argparse
import numpy as np
import pandas as pd

from .config import (
    ACOUSTIC_COLS, DATA, GENRES, N_GENRES, SCALES, SKIP_THRESHOLD_MS,
)

RNG_SPLIT = 10_000


# --------------------------------------------------------------------------- #
# catalogue
# --------------------------------------------------------------------------- #
def build_catalogue(rng, n_users, n_tracks, n_artists):
    n_ac = len(ACOUSTIC_COLS)

    # ---- artists: each sits in one genre with a genre-typical acoustic centroid
    genre_centroid = rng.normal(0, 1.0, size=(N_GENRES, n_ac))
    artist_genre = rng.integers(0, N_GENRES, size=n_artists)
    artist_center = genre_centroid[artist_genre] + rng.normal(0, 0.45, size=(n_artists, n_ac))
    artists = pd.DataFrame(
        dict(artist_id=np.arange(n_artists),
             genre_id=artist_genre,
             genre=[GENRES[g] for g in artist_genre])
    )

    # ---- tracks
    track_artist = rng.integers(0, n_artists, size=n_tracks)
    ac = artist_center[track_artist] + rng.normal(0, 0.35, size=(n_tracks, n_ac))
    # squash the 0-1 style features into [0,1] like Spotify does; keep tempo/loudness as z-scores
    ac_public = ac.copy()
    ac_public[:, :7] = 1.0 / (1.0 + np.exp(-ac_public[:, :7]))

    # log-normal popularity -> heavy head, long tail (very Zipf-like in practice)
    pop = rng.lognormal(mean=0.0, sigma=1.15, size=n_tracks)
    pop = pop / pop.sum()

    # intrinsic quality: some tracks just hold attention better than others.
    # This is what the 7-day rolling completion rate is a noisy estimate of.
    quality = rng.normal(0, 0.55, size=n_tracks)

    duration_ms = np.clip(rng.normal(215_000, 55_000, size=n_tracks), 65_000, 480_000).astype(np.int64)

    tracks = pd.DataFrame(
        dict(track_id=np.arange(n_tracks),
             artist_id=track_artist,
             genre_id=artist_genre[track_artist],
             duration_ms=duration_ms,
             popularity=(pop / pop.max() * 100).round(2))
    )
    for i, c in enumerate(ACOUSTIC_COLS):
        tracks[c] = ac_public[:, i].astype(np.float32)
    tracks["genre"] = [GENRES[g] for g in tracks.genre_id]

    # ---- users
    taste = rng.normal(0, 0.9, size=(n_users, n_ac))                 # acoustic preference
    genre_aff = rng.normal(0, 0.7, size=(n_users, N_GENRES))         # genre preference
    # give every user 1-3 genres they ACTIVELY dislike. This is the population the
    # "minimise false positives" section of the README is about.
    n_hated = rng.integers(1, 4, size=n_users)
    for u in range(n_users):
        hated = rng.choice(N_GENRES, size=n_hated[u], replace=False)
        genre_aff[u, hated] -= rng.uniform(2.2, 3.4, size=n_hated[u])

    users = pd.DataFrame(dict(
        user_id=np.arange(n_users),
        base_skip=rng.normal(-1.55, 0.75, size=n_users),        # logit offset
        fatigue=np.abs(rng.normal(0.045, 0.02, size=n_users)),  # per-position skip drift
        novelty=rng.normal(0.0, 0.8, size=n_users),             # + likes unfamiliar artists
        circadian=rng.normal(0.9, 0.35, size=n_users),          # strength of time-of-day effect
        sessions_lambda=np.clip(rng.gamma(3.0, 0.4, size=n_users), 0.15, 4.0),
    ))

    latent = dict(taste=taste, genre_aff=genre_aff,
                  ac=ac_public.astype(np.float32), quality=quality,
                  pop=pop, track_artist=track_artist,
                  track_genre=artist_genre[track_artist])
    return users, tracks, artists, latent


# --------------------------------------------------------------------------- #
# sessions
# --------------------------------------------------------------------------- #
def build_sessions(rng, users, n_days, sessions_per_user_day, start="2024-01-01"):
    n_users = len(users)
    lam = users.sessions_lambda.to_numpy() * sessions_per_user_day
    counts = rng.poisson(lam[:, None], size=(n_users, n_days))       # sessions per user per day

    user_idx, day_idx = np.nonzero(counts)
    reps = counts[user_idx, day_idx]
    user_of_session = np.repeat(user_idx, reps)
    day_of_session = np.repeat(day_idx, reps)
    n_sessions = len(user_of_session)

    # start hour: bimodal (commute 8am, evening 20:00) + uniform background
    mode = rng.random(n_sessions)
    hour = np.where(mode < 0.34, rng.normal(8.5, 1.4, n_sessions),
           np.where(mode < 0.78, rng.normal(19.5, 2.0, n_sessions),
                    rng.uniform(0, 24, n_sessions)))
    hour = np.clip(hour, 0, 23.999)

    start_ts = (np.datetime64(start)
                + day_of_session.astype("timedelta64[D]")
                + (hour * 3600).astype("timedelta64[s]"))

    length = 1 + rng.geometric(1 / 11.0, size=n_sessions)            # mean ~12 tracks
    length = np.clip(length, 1, 60)

    device = rng.choice([0, 1, 2], size=n_sessions, p=[0.55, 0.33, 0.12])   # mobile/desktop/car
    shuffle = (rng.random(n_sessions) < 0.62).astype(np.int8)

    return pd.DataFrame(dict(
        session_id=np.arange(n_sessions),
        user_id=user_of_session,
        start_ts=start_ts,
        n_events=length,
        device=device,
        shuffle=shuffle,
    ))


# --------------------------------------------------------------------------- #
# events
# --------------------------------------------------------------------------- #
def _sample_tracks(rng, user_ids, latent, genre_track_idx, genre_track_cdf):
    """Pick a track per event, biased by the user's genre taste and track popularity.

    This mimics an *existing, imperfect* recommender feeding the logs: the user
    mostly sees plausible genres, occasionally something off-taste. That selection
    bias is realistic and is exactly why the eventual skip rate is ~30%, not 50%.
    """
    ga = latent["genre_aff"][user_ids]                   # (B, N_GENRES)
    logits = 1.25 * ga
    # 12% of impressions are pure exploration -> ignores taste entirely
    explore = rng.random(len(user_ids)) < 0.12
    logits[explore] = 0.0
    g = np.argmax(logits + rng.gumbel(size=logits.shape), axis=1)   # Gumbel-max sampling

    out = np.empty(len(user_ids), dtype=np.int64)
    u = rng.random(len(user_ids))
    for gi in range(N_GENRES):
        m = g == gi
        if not m.any():
            continue
        pos = np.searchsorted(genre_track_cdf[gi], u[m] * genre_track_cdf[gi][-1])
        pos = np.clip(pos, 0, len(genre_track_idx[gi]) - 1)
        out[m] = genre_track_idx[gi][pos]
    return out


def build_events(rng, users, tracks, sessions, latent, chunk=200_000):
    n_ac = len(ACOUSTIC_COLS)

    # per-genre track pools with popularity CDFs (for fast weighted sampling)
    genre_track_idx, genre_track_cdf = [], []
    tg = latent["track_genre"]
    for gi in range(N_GENRES):
        idx = np.nonzero(tg == gi)[0]
        if len(idx) == 0:                       # degenerate genre -> fall back to all tracks
            idx = np.arange(len(tracks))
        w = latent["pop"][idx]
        genre_track_idx.append(idx)
        genre_track_cdf.append(np.cumsum(w))

    # expand sessions -> events
    n_ev = int(sessions.n_events.sum())
    sid = np.repeat(sessions.session_id.to_numpy(), sessions.n_events.to_numpy())
    uid = np.repeat(sessions.user_id.to_numpy(), sessions.n_events.to_numpy())
    dev = np.repeat(sessions.device.to_numpy(), sessions.n_events.to_numpy())
    shf = np.repeat(sessions.shuffle.to_numpy(), sessions.n_events.to_numpy())
    st = np.repeat(sessions.start_ts.to_numpy(), sessions.n_events.to_numpy())
    pos = np.arange(n_ev) - np.repeat(
        np.concatenate([[0], np.cumsum(sessions.n_events.to_numpy())[:-1]]),
        sessions.n_events.to_numpy())

    taste = latent["taste"]
    ga = latent["genre_aff"]
    ac = latent["ac"]
    quality = latent["quality"]
    energy_col = ACOUSTIC_COLS.index("energy")

    ub = users.base_skip.to_numpy()
    uf = users.fatigue.to_numpy()
    un = users.novelty.to_numpy()
    uc = users.circadian.to_numpy()

    dur = tracks.duration_ms.to_numpy()
    popn = latent["pop"] / latent["pop"].max()

    tid_all = np.empty(n_ev, dtype=np.int64)
    skip_all = np.empty(n_ev, dtype=np.int8)
    ms_all = np.empty(n_ev, dtype=np.int64)

    # The circadian term needs an hour-of-day, but the exact timestamp of event i
    # depends on how long event i-1 was played -> circular. We break the cycle with
    # a nominal 150 s/track estimate for the *generator*, then recompute exact
    # timestamps from realised ms_played afterwards. Max drift is a few minutes.
    approx_ts = st.astype("datetime64[s]") + (pos * 150).astype("timedelta64[s]")

    for lo in range(0, n_ev, chunk):
        hi = min(lo + chunk, n_ev)
        u = uid[lo:hi]
        tid = _sample_tracks(rng, u, latent, genre_track_idx, genre_track_cdf)

        # --- deterministic part of the skip logit ---------------------------
        z = ub[u].copy()
        z -= 0.80 * ga[u, latent["track_genre"][tid]]                  # genre affinity
        z -= 0.55 * np.einsum("ij,ij->i", taste[u], (ac[tid] - 0.5) * 2)  # acoustic taste
        z -= 0.85 * quality[tid]                                        # intrinsic hold
        z += uf[u] * pos[lo:hi]                                         # in-session fatigue

        hour = (approx_ts[lo:hi].astype("datetime64[h]").astype(np.int64) % 24)
        target_energy = 0.35 + 0.40 * np.sin((hour - 6) / 24 * 2 * np.pi)   # low at night, high midday
        z += uc[u] * 1.6 * np.abs(ac[tid, energy_col] - target_energy)

        z -= 0.30 * popn[tid]                                           # familiarity/popularity
        z -= 0.25 * un[u] * (1 - popn[tid])                             # novelty seekers
        z += 0.22 * (1 - shf[lo:hi])                                    # curated > shuffle
        z += rng.logistic(0, 1.0, size=hi - lo) * 0.55                  # irreducible noise

        p = 1.0 / (1.0 + np.exp(-z))
        skip = (rng.random(hi - lo) < p).astype(np.int8)

        d = dur[tid]
        ms = np.where(
            skip == 1,
            rng.integers(900, 30_000, size=hi - lo),
            np.minimum(d, (d * rng.beta(9, 1.1, size=hi - lo)).astype(np.int64) + 30_000),
        ).astype(np.int64)

        tid_all[lo:hi] = tid
        skip_all[lo:hi] = skip
        ms_all[lo:hi] = ms

    # ---- exact timeline: elapsed_i = sum of (play time + pause) of events before i,
    # restarted at every session boundary.  Fully vectorised via a global cumsum
    # minus the cumsum value at each session's first row.
    gap_s = (ms_all // 1000) + rng.integers(1, 9, size=n_ev)
    csum = np.concatenate([[0], np.cumsum(gap_s)[:-1]])
    sess_start_row = np.repeat(
        np.concatenate([[0], np.cumsum(sessions.n_events.to_numpy())[:-1]]),
        sessions.n_events.to_numpy())
    elapsed = csum - csum[sess_start_row]
    ts_all = st.astype("datetime64[s]") + elapsed.astype("timedelta64[s]")

    listens = pd.DataFrame(dict(
        session_id=sid, user_id=uid, track_id=tid_all,
        ts=ts_all, position_in_session=pos.astype(np.int32),
        ms_played=ms_all, device=dev, shuffle=shf,
    ))
    listens["skipped"] = (listens.ms_played < SKIP_THRESHOLD_MS).astype(np.int8)
    # sanity: label must agree with the latent draw
    assert (listens.skipped.to_numpy() == skip_all).mean() > 0.999
    return listens.sort_values(["user_id", "ts"], kind="stable").reset_index(drop=True)


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", default="small", choices=list(SCALES))
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    cfg = SCALES[args.scale]
    rng = np.random.default_rng(args.seed)

    print(f"[simulate] scale={args.scale} {cfg}")
    users, tracks, artists, latent = build_catalogue(
        rng, cfg["n_users"], cfg["n_tracks"], cfg["n_artists"])
    sessions = build_sessions(rng, users, cfg["n_days"], cfg["sessions_per_user_day"])
    print(f"[simulate] {len(sessions):,} sessions")
    listens = build_events(rng, users, tracks, sessions, latent)

    users_out = users[["user_id"]].copy()
    users_out["country"] = rng.choice(["US", "GB", "DE", "IN", "BR"], size=len(users))

    DATA.mkdir(exist_ok=True, parents=True)
    users_out.to_parquet(DATA / "users.parquet", index=False)
    tracks.to_parquet(DATA / "tracks.parquet", index=False)
    artists.to_parquet(DATA / "artists.parquet", index=False)
    listens.to_parquet(DATA / "listens.parquet", index=False)

    print(f"[simulate] {len(listens):,} listening events -> data/listens.parquet")
    print(f"[simulate] skip rate = {listens.skipped.mean():.3f}")
    print(f"[simulate] date range {listens.ts.min()} .. {listens.ts.max()}")


if __name__ == "__main__":
    main()
