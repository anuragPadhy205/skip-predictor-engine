"""
Load the raw logs into DuckDB, run src/sql/features.sql, and export a single
model-ready parquet file.

Run:  python -m src.features
"""
from __future__ import annotations

import time
from pathlib import Path

import duckdb

from .config import DATA, DB_PATH, FEATURES_PARQUET, REPORTS

SQL_DIR = Path(__file__).parent / "sql"

# Ordered feature groups -- train.py imports these so the SQL and the model can
# never silently drift apart.
# --- USER / SESSION state. Depends on the user and the moment, NEVER on which
# candidate track we are scoring. That independence is what lets the user tower
# run once per request instead of once per candidate.
CONTEXT_NUM = [
    "position_in_session", "session_elapsed_s", "session_skips_so_far",
    "session_skip_rate", "secs_since_prev",
    "usr_skip_rate_50", "usr_skip_rate_10", "log_usr_plays",
    "prev_skipped_1", "prev_skipped_2", "prev_skipped_3",
    "usr_is_cold",
]

# --- USER x ITEM cross features. "How many times has THIS user played THIS
# artist", "how often does THIS user skip THIS genre". They are the most
# predictive features in the whole table -- and they CANNOT go in either tower,
# because they depend on both sides at once. Putting them in the user tower is
# the single most common way people accidentally destroy a two-tower model: the
# vector stops being candidate-independent, so the ANN index becomes invalid and
# every candidate silently gets the same stale cross-feature value.
#
# They live in a separate reranking head, applied only to the shortlist that
# retrieval returns. See model.py.
CROSS_NUM = [
    "log_usr_artist_plays", "log_usr_track_plays",
    "usr_genre_skip_30", "log_usr_genre_plays",
]
CONTEXT_CAT = ["hour_of_day", "day_of_week", "device", "shuffle", "is_weekend"]
CONTEXT_CAT_SIZES = {"hour_of_day": 24, "day_of_week": 7, "device": 3,
                     "shuffle": 2, "is_weekend": 2}

ITEM_NUM = [
    "trk_completion_7d", "log_trk_plays_7d", "trk_completion_1d", "trk_avg_s_7d",
    "art_completion_7d", "log_art_plays_7d", "trk_is_cold",
    "duration_s", "popularity",
    "danceability", "energy", "valence", "acousticness",
    "instrumentalness", "speechiness", "liveness", "tempo_z", "loudness_z",
]
HIST_COLS = [f"hist_{i}" for i in range(1, 9)]


def build(db_path=DB_PATH, out=FEATURES_PARQUET):
    if Path(db_path).exists():
        Path(db_path).unlink()
    con = duckdb.connect(str(db_path))
    con.execute("PRAGMA threads=4;")
    con.execute("PRAGMA memory_limit='2GB';")

    for name in ("users", "tracks", "artists", "listens"):
        con.execute(
            f"CREATE OR REPLACE VIEW {name} AS "
            f"SELECT * FROM read_parquet('{(DATA / (name + '.parquet')).as_posix()}')"
        )

    n = con.execute("SELECT count(*) FROM listens").fetchone()[0]
    print(f"[features] {n:,} raw listening events")

    t0 = time.time()
    con.execute((SQL_DIR / "features.sql").read_text())
    print(f"[features] window aggregation done in {time.time() - t0:.1f}s")

    con.execute(
        f"COPY (SELECT * FROM features) TO '{Path(out).as_posix()}' "
        f"(FORMAT PARQUET, COMPRESSION ZSTD)"
    )

    # ---- leakage + sanity checks -----------------------------------------
    chk = con.execute("""
        SELECT count(*)                       AS rows,
               avg(label_skip)                AS skip_rate,
               min(ts)                        AS ts_min,
               max(ts)                        AS ts_max,
               avg(trk_is_cold)               AS pct_cold_track,
               corr(trk_completion_7d, label_skip) AS corr_trk7d_label
        FROM features
    """).df()
    print("[features] summary\n", chk.to_string(index=False))

    # A rolling feature that peeked at its own row would correlate ~ -1.0 here.
    c = float(chk.corr_trk7d_label.iloc[0])
    assert -0.6 < c < 0.0, f"suspicious corr(trk_completion_7d, label)={c:.3f} - check for leakage"

    # No NULLs may survive into the model. A single missed COALESCE shows up as
    # a NaN loss 20 minutes into training, so fail loudly right here instead.
    cols = [r[0] for r in con.execute("DESCRIBE features").fetchall()]
    null_expr = ", ".join(f"sum(CASE WHEN {c} IS NULL THEN 1 ELSE 0 END) AS {c}"
                          for c in cols if c != "ts")
    nulls = con.execute(f"SELECT {null_expr} FROM features").df().T[0]
    bad = nulls[nulls > 0]
    assert bad.empty, f"NULLs left in features (add COALESCE):\n{bad}"

    daily = con.execute("""
        SELECT ts::DATE AS d, count(*) n, avg(label_skip) skip_rate
        FROM features GROUP BY 1 ORDER BY 1
    """).df()
    daily.to_csv(REPORTS / "daily_volume.csv", index=False)

    con.close()
    print(f"[features] wrote {out}")
    return out


if __name__ == "__main__":
    build()
