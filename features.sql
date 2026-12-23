-- ===========================================================================
-- Feature engineering for skip prediction.
--
-- THE ONE RULE: every aggregate is evaluated strictly BEFORE the row it
-- describes.  Every window frame ends at `INTERVAL 1 SECOND PRECEDING` or
-- `1 PRECEDING` -- never `CURRENT ROW`.  A frame that includes the current row
-- leaks the label into its own feature and will hand you a suspiciously
-- beautiful offline AUC that collapses in production.
-- ===========================================================================

CREATE OR REPLACE TABLE features AS
WITH base AS (
    SELECT
        l.session_id,
        l.user_id,
        l.track_id,
        t.artist_id,
        t.genre_id,
        l.ts,
        l.position_in_session,
        l.ms_played,
        l.device,
        l.shuffle,
        l.skipped,
        t.duration_ms,
        t.popularity,
        t.danceability, t.energy, t.valence, t.acousticness,
        t.instrumentalness, t.speechiness, t.liveness, t.tempo_z, t.loudness_z
    FROM listens l
    JOIN tracks t USING (track_id)
),

-- ---------------------------------------------------------------------------
-- 1. TRACK-LEVEL ROLLING POPULARITY / QUALITY  (time-based frames)
--    "7-day rolling completion rate" = the share of plays in the trailing 7
--    days that were NOT skipped.  This is the single strongest item feature and
--    it is a moving average, so it tracks a track's decay after release.
-- ---------------------------------------------------------------------------
trk AS (
    SELECT
        b.*,
        AVG(1.0 - skipped) OVER w7  AS trk_completion_7d,
        COUNT(*)           OVER w7  AS trk_plays_7d,
        AVG(1.0 - skipped) OVER w1  AS trk_completion_1d,
        COUNT(*)           OVER w1  AS trk_plays_1d,
        AVG(ms_played)     OVER w7  AS trk_avg_ms_7d
    FROM base b
    WINDOW
        w7 AS (PARTITION BY track_id ORDER BY ts
               RANGE BETWEEN INTERVAL 7 DAY PRECEDING
                         AND INTERVAL 1 SECOND PRECEDING),
        w1 AS (PARTITION BY track_id ORDER BY ts
               RANGE BETWEEN INTERVAL 1 DAY PRECEDING
                         AND INTERVAL 1 SECOND PRECEDING)
),

-- ---------------------------------------------------------------------------
-- 2. ARTIST-LEVEL ROLLING QUALITY  (back-off signal for cold tracks)
-- ---------------------------------------------------------------------------
art AS (
    SELECT
        t.*,
        AVG(1.0 - skipped) OVER wa AS art_completion_7d,
        COUNT(*)           OVER wa AS art_plays_7d
    FROM trk t
    WINDOW wa AS (PARTITION BY artist_id ORDER BY ts
                  RANGE BETWEEN INTERVAL 7 DAY PRECEDING
                            AND INTERVAL 1 SECOND PRECEDING)
),

-- ---------------------------------------------------------------------------
-- 3. USER-LEVEL STATE  (row-based frames: "last N plays by this user")
--    Row frames, not time frames, because what matters for a user's current
--    mood is their last 50 tracks, whether that took an hour or a fortnight.
-- ---------------------------------------------------------------------------
usr AS (
    SELECT
        a.*,
        AVG(1.0 * skipped) OVER (PARTITION BY user_id ORDER BY ts
                                 ROWS BETWEEN 50 PRECEDING AND 1 PRECEDING)
                                                        AS usr_skip_rate_50,
        AVG(1.0 * skipped) OVER (PARTITION BY user_id ORDER BY ts
                                 ROWS BETWEEN 10 PRECEDING AND 1 PRECEDING)
                                                        AS usr_skip_rate_10,
        COUNT(*)           OVER (PARTITION BY user_id ORDER BY ts
                                 ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
                                                        AS usr_plays_lifetime,

        -- familiarity: how often has THIS user played THIS artist / track before?
        COUNT(*) OVER (PARTITION BY user_id, artist_id ORDER BY ts
                       ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
                                                        AS usr_artist_plays,
        COUNT(*) OVER (PARTITION BY user_id, track_id ORDER BY ts
                       ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
                                                        AS usr_track_plays,

        -- taste: this user's historical skip rate inside this genre.
        -- Directly encodes "genres the user actively dislikes".
        AVG(1.0 * skipped) OVER (PARTITION BY user_id, genre_id ORDER BY ts
                                 ROWS BETWEEN 30 PRECEDING AND 1 PRECEDING)
                                                        AS usr_genre_skip_30,
        COUNT(*) OVER (PARTITION BY user_id, genre_id ORDER BY ts
                       ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
                                                        AS usr_genre_plays
    FROM art a
),

-- ---------------------------------------------------------------------------
-- 4. SESSION STATE  (fatigue / frustration inside the current session)
-- ---------------------------------------------------------------------------
sess AS (
    SELECT
        u.*,
        date_diff('second', MIN(ts) OVER ws_all, ts)      AS session_elapsed_s,
        COALESCE(SUM(1.0 * skipped) OVER ws_prior, 0)     AS session_skips_so_far,
        COALESCE(SUM(ms_played)     OVER ws_prior, 0)/1000.0 AS session_played_s,
        LAG(skipped, 1) OVER wu                           AS prev_skipped_1,
        LAG(skipped, 2) OVER wu                           AS prev_skipped_2,
        LAG(skipped, 3) OVER wu                           AS prev_skipped_3,
        date_diff('second', LAG(ts, 1) OVER wu, ts)       AS secs_since_prev,
        -- sequence of the last HISTORY_LEN tracks -> fed to the sequence encoder
        LAG(track_id, 1) OVER wu AS hist_1,
        LAG(track_id, 2) OVER wu AS hist_2,
        LAG(track_id, 3) OVER wu AS hist_3,
        LAG(track_id, 4) OVER wu AS hist_4,
        LAG(track_id, 5) OVER wu AS hist_5,
        LAG(track_id, 6) OVER wu AS hist_6,
        LAG(track_id, 7) OVER wu AS hist_7,
        LAG(track_id, 8) OVER wu AS hist_8
    FROM usr u
    WINDOW
        ws_all   AS (PARTITION BY session_id ORDER BY ts
                     ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING),
        ws_prior AS (PARTITION BY session_id ORDER BY ts
                     ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING),
        wu       AS (PARTITION BY user_id ORDER BY ts)
)

-- ---------------------------------------------------------------------------
-- 5. FINAL PROJECTION: impute cold-start NULLs and emit explicit "is cold"
--    flags so the network can learn a separate regime for unseen users/tracks
--    instead of trusting a fabricated 0.5.
-- ---------------------------------------------------------------------------
SELECT
    session_id, user_id, track_id, artist_id, genre_id, ts,
    skipped                                              AS label_skip,

    -- context
    CAST(hour(ts) AS SMALLINT)                           AS hour_of_day,
    CAST(dayofweek(ts) AS SMALLINT)                      AS day_of_week,
    CAST(dayofweek(ts) IN (0, 6) AS TINYINT)             AS is_weekend,
    CAST(device AS SMALLINT)                             AS device,
    CAST(shuffle AS TINYINT)                             AS shuffle,

    -- session state
    CAST(position_in_session AS INTEGER)                 AS position_in_session,
    CAST(session_elapsed_s AS INTEGER)                   AS session_elapsed_s,
    CAST(session_skips_so_far AS REAL)                   AS session_skips_so_far,
    CAST(COALESCE(session_skips_so_far / NULLIF(position_in_session, 0), 0.0) AS REAL)
                                                         AS session_skip_rate,
    CAST(LEAST(COALESCE(secs_since_prev, 3600), 3600) AS INTEGER) AS secs_since_prev,

    -- user state
    CAST(COALESCE(usr_skip_rate_50, 0.35) AS REAL)       AS usr_skip_rate_50,
    CAST(COALESCE(usr_skip_rate_10, 0.35) AS REAL)       AS usr_skip_rate_10,
    CAST(ln(1 + COALESCE(usr_plays_lifetime, 0)) AS REAL) AS log_usr_plays,
    CAST(ln(1 + COALESCE(usr_artist_plays, 0)) AS REAL)  AS log_usr_artist_plays,
    CAST(ln(1 + COALESCE(usr_track_plays, 0)) AS REAL)   AS log_usr_track_plays,
    CAST(COALESCE(usr_genre_skip_30, 0.35) AS REAL)      AS usr_genre_skip_30,
    CAST(ln(1 + COALESCE(usr_genre_plays, 0)) AS REAL)   AS log_usr_genre_plays,
    CAST(COALESCE(prev_skipped_1, 0) AS REAL)            AS prev_skipped_1,
    CAST(COALESCE(prev_skipped_2, 0) AS REAL)            AS prev_skipped_2,
    CAST(COALESCE(prev_skipped_3, 0) AS REAL)            AS prev_skipped_3,

    -- item state (rolling)
    CAST(COALESCE(trk_completion_7d, 0.64) AS REAL)      AS trk_completion_7d,
    CAST(ln(1 + COALESCE(trk_plays_7d, 0)) AS REAL)      AS log_trk_plays_7d,
    CAST(COALESCE(trk_completion_1d, COALESCE(trk_completion_7d, 0.64)) AS REAL)
                                                         AS trk_completion_1d,
    CAST(COALESCE(trk_avg_ms_7d, 150000) / 1000.0 AS REAL) AS trk_avg_s_7d,
    CAST(COALESCE(art_completion_7d, 0.64) AS REAL)      AS art_completion_7d,
    CAST(ln(1 + COALESCE(art_plays_7d, 0)) AS REAL)      AS log_art_plays_7d,

    -- cold-start flags (1 = the imputed default above was used)
    CAST(trk_plays_7d IS NULL OR trk_plays_7d = 0 AS TINYINT) AS trk_is_cold,
    CAST(usr_plays_lifetime IS NULL OR usr_plays_lifetime < 5 AS TINYINT) AS usr_is_cold,

    -- item statics
    CAST(duration_ms / 1000.0 AS REAL)                   AS duration_s,
    CAST(popularity / 100.0 AS REAL)                     AS popularity,
    danceability, energy, valence, acousticness,
    instrumentalness, speechiness, liveness, tempo_z, loudness_z,

    -- listening history (-1 = padding, mapped to a dedicated PAD embedding)
    CAST(COALESCE(hist_1, -1) AS INTEGER) AS hist_1,
    CAST(COALESCE(hist_2, -1) AS INTEGER) AS hist_2,
    CAST(COALESCE(hist_3, -1) AS INTEGER) AS hist_3,
    CAST(COALESCE(hist_4, -1) AS INTEGER) AS hist_4,
    CAST(COALESCE(hist_5, -1) AS INTEGER) AS hist_5,
    CAST(COALESCE(hist_6, -1) AS INTEGER) AS hist_6,
    CAST(COALESCE(hist_7, -1) AS INTEGER) AS hist_7,
    CAST(COALESCE(hist_8, -1) AS INTEGER) AS hist_8
FROM sess
ORDER BY ts;
