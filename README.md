# Context-Aware Audio Discovery Engine

A skip-prediction recommender that models sequential listening behaviour. Given a
user, their session state, and a candidate track, it predicts **P(skip within 30
seconds)** and serves the tracks least likely to be skipped.

Built to train on a laptop, CPU only. No GPU, no cloud, no 50 GB download.

```
                 USER / CONTEXT TOWER                 ITEM TOWER
        user_id emb ─┐                        track_id emb ─┐
        hour/dow/dev ┤                        artist_id emb ┤
        session state├─► MLP ─► u ∈ R^64      genre_id  emb ├─► MLP ─► v ∈ R^64
        last 8 plays ┘                        acoustic  +   ┘
        (GRU encoder)                         rolling stats

     stage 1 (whole catalogue):  z_ret  = <u, v> + b_u + b_v + b_0
     stage 2 (top 400 only):     z_full = z_ret + rerank(z_ret, cross_features)
                                 p_skip = sigmoid(platt_a * z_full + platt_b)
```

---

## Quickstart

```bash
pip install -r requirements.txt
make all                    # simulate -> features -> baselines -> train -> evaluate
make serve                  # interactive recommendation demo
```

Scale is a flag. Start small, then turn it up:

```bash
make all SCALE=tiny         # 500 users,   2k tracks,  ~0.3M events   (~3 min)
make all SCALE=small        # 2k users,    8k tracks,  ~1.7M events   (~15 min)
make all SCALE=medium       # 10k users,  30k tracks,  ~13M events    (~2 h, needs ~16 GB)
make all SCALE=large        # 40k users, 120k tracks,  ~70M events    (workstation)
```

`medium` and above want real RAM. If you get an OOM, drop a scale or lower
`--batch-size`.

---

## Repository layout

| file | what it does |
|---|---|
| `src/config.py` | scale presets, feature lists, `TrainConfig` |
| `src/simulate.py` | synthetic listening-log generator with known latent structure |
| `src/ingest_real.py` | adapters for Last.fm-1K and the Spotify WSDM skip dataset |
| `src/sql/features.sql` | **the window-function layer** — rolling averages, session state |
| `src/features.py` | DuckDB driver, leakage assertions, NULL guard |
| `src/dataset.py` | temporal split, train-only vocabularies and scalers |
| `src/model.py` | two-tower + GRU sequence encoder + rerank head |
| `src/train.py` | BCE with `pos_weight`, auxiliary retrieval loss, early stopping |
| `src/metrics.py` | AUC, PR-AUC, ECE, reliability, cost-optimal threshold, Platt scaling |
| `src/baselines.py` | the ladder the model has to beat |
| `src/evaluate.py` | calibration, operating point, slices, disliked-genre guard |
| `src/serve.py` | two-stage retrieve-then-rerank service |

Outputs land in `reports/` (`eval.md`, `eval.json`, `curves.png`, `baselines.csv`)
and `artifacts/` (`model.pt`, `calibration.json`).

---

## Results

Full verified run at `SCALE=tiny` (307k events, 500 users, 2k tracks). Temporal
split: train through day 32, validate days 33–39, test days 40–46.

| model | AUC | PR-AUC | log loss | P@10% |
|---|---|---|---|---|
| constant (global skip rate) | 0.500 | 0.361 | 0.654 | 0.655 |
| user prior (trailing skip rate) | 0.690 | 0.539 | 0.606 | 0.860 |
| item prior (7-day completion) | 0.548 | 0.396 | 0.763 | 0.690 |
| logistic regression, all features | 0.703 | 0.573 | 0.593 | 0.866 |
| gradient boosting, all features | 0.718 | 0.594 | 0.581 | 0.899 |
| **two-tower, full (stage 1 + 2)** | **0.818** | **0.725** | **0.502** | **0.960** |
| two-tower, towers only (stage 1) | 0.781 | — | — | — |

Calibration after Platt scaling: **ECE 0.011**. Serving latency: ~4 ms for stage 1
over the catalogue, ~5 ms for stage 2 on a 400-candidate shortlist.

Partial run at `SCALE=small` (1.7M events) reached val AUC **0.833** (towers only
0.816) by epoch 3 against a GBDT baseline of 0.715, before the machine it was
running on ran out of memory. Re-run it on your own hardware for the final number.

`P@10%` is the number that actually matters for a feed: of the 10% of impressions
the model is most confident are safe, what fraction were genuinely completed.
0.960 against a 0.640 base rate is the headline.

---

## The five decisions worth defending

### 1. Why BCE and not MSE

The label is Bernoulli and the output needs to be a usable probability.

- **Gradients.** With a sigmoid head, MSE's gradient carries a factor of
  `σ'(z) = p(1−p)`. When the model is confidently wrong (`p→1`, `y=0`) that factor
  vanishes and learning stalls *exactly where the loss is largest*. BCE-with-logits
  cancels it analytically: `dL/dz = p − y`. The gradient is proportional to the
  error, so confident mistakes produce the biggest updates.
- **Convexity.** BCE ∘ sigmoid is convex in the logits. MSE ∘ sigmoid is not, and
  introduces spurious flat regions.
- **Penalty shape.** BCE is unbounded — predicting 0.999 when the truth is 0 costs
  ~6.9 nats. MSE caps that at 1.0. For a ranking system, catastrophic confidence
  about a track the user hates *should* be expensive.
- **Calibration.** BCE is a strictly proper scoring rule, so the optimum is a
  calibrated probability. Everything downstream — the serve threshold, the
  cost-weighted decision rule — depends on `p = 0.7` actually meaning 70%.

Both losses have their minimum at `E[y|x]`. BCE is how you actually get there.

### 2. Why the interaction is only a dot product

Concatenating `u` and `v` into another MLP would score better offline and destroy
the architecture. Because the towers never see each other, all N item vectors
precompute into an ANN index (FAISS/HNSW/ScaNN) and retrieval is O(log N) instead
of N forward passes. The per-tower biases preserve this — `<u,v> + b_u + b_v` is
exactly `<[u, b_u, 1], [v, 1, b_v]>`, still an inner product.

The 0.818 vs 0.781 gap in the results table *is* the price of that constraint,
measured rather than hand-waved.

### 3. Why there are two stages (this one was a real bug I hit)

Four features — `usr_artist_plays`, `usr_track_plays`, `usr_genre_skip_30`,
`usr_genre_plays` — are **user × item cross features**. They depend on both sides
at once.

I originally put them in the user tower. Offline AUC looked fine. Then the serving
demo recommended folk tracks to a user who skips folk 100% of the time — because
the user vector is computed once per request, so those features froze at a single
value across every candidate.

The fix is the standard two-stage design: stage 1 is a pure factorised dot product
over the whole catalogue; stage 2 adds cross features on the few hundred candidates
retrieval returns, where non-factorised scoring is affordable. Training optimises
both, with an auxiliary BCE on the retrieval-only logit — without it, the towers
degrade and let the cross head do all the work, and stage 1 (which never sees that
head) returns garbage.

### 4. Why the rolling features are computed the way they are

Every window frame in `features.sql` ends at `INTERVAL 1 SECOND PRECEDING` or
`1 PRECEDING`, never `CURRENT ROW`. A frame that includes its own row leaks the
label into its own feature and hands you a beautiful offline AUC that collapses in
production. `features.py` asserts on this: if
`corr(trk_completion_7d, label_skip)` ever approaches −1, the build fails.

```sql
AVG(1.0 - skipped) OVER (
    PARTITION BY track_id ORDER BY ts
    RANGE BETWEEN INTERVAL 7 DAY PRECEDING
              AND INTERVAL 1 SECOND PRECEDING
) AS trk_completion_7d
```

Time-based `RANGE` frames for item popularity (a track's decay is measured in days).
Row-based `ROWS` frames for user state (what matters for mood is the last 50
tracks, whether that took an hour or a fortnight).

The split is temporal, never random — a random split lets the model see a user's
Friday while predicting their Tuesday. Vocabularies and scalers are fit on train
only; anything first seen in val/test maps to the OOV row, exactly as on day one
in production.

### 5. How false positives are minimised

First, be precise about direction, because the naive answer gets this backwards.
The model predicts `P(skip)`, so `y=1` is a skip. We **serve** a track when
`p_skip < threshold`. The expensive error — recommending a genre the user actively
dislikes — is therefore a **false negative of the skip classifier**: we said "won't
skip", they skipped.

Three mechanisms address it:

- **Cost-weighted threshold.** `cost_optimal_threshold` sweeps thresholds
  minimising `fp_cost_ratio × FN + FP`. At a ratio of 4.0 the optimiser will filter
  four enjoyable tracks to avoid serving one dud, which pushes the serve threshold
  down to ~0.20, far from the naive 0.5. Chosen on validation, frozen, applied to
  test.
- **Calibration.** `pos_weight` deliberately de-calibrates the raw output, so
  `evaluate.py` refits a Platt scaler on validation before any threshold is chosen.
  Weighting for optimisation and calibrating for decisions are separate jobs.
- **Disliked-genre guard.** `evaluate.py` derives (user, genre) pairs the user
  demonstrably rejects (≥8 plays, ≥60% skip rate) from **train data only**, then
  measures what share of the model's safest 10% comes from one. `serve.py --demo`
  shows the same thing per user.

---

## Data

### Synthetic (default)

`simulate.py` generates listening logs from a known latent process, so every
engineered feature has something real to discover:

| latent cause in the generator | feature that must recover it |
|---|---|
| user genre affinity, incl. 1–3 actively hated genres | embedding dot product, `usr_genre_skip_30` |
| user acoustic taste vector | acoustic features × user embedding |
| track intrinsic quality | `trk_completion_7d` |
| circadian energy preference | `hour_of_day`, `day_of_week` |
| in-session fatigue | `position_in_session`, `session_elapsed_s` |
| user base skippiness | `usr_skip_rate_50` |

Impressions are sampled with taste bias plus 12% exploration, mimicking an
existing imperfect recommender feeding the logs. That selection bias is why the
skip rate lands near 37% rather than 50% — matching published figures.

### Real data

Both adapters emit the same four parquet files, so nothing downstream changes.

```bash
# Last.fm 1K users (~2.5 GB, 19M plays) — recommended
python -m src.ingest_real lastfm --path ~/Downloads/lastfm-1k.tsv --max-rows 3000000

# Spotify Sequential Skip Prediction, WSDM Cup 2019 mini sample (~50 MB)
python -m src.ingest_real spotify --log log_mini.csv --tf tf_mini.csv

python -m src.features && python -m src.train && python -m src.evaluate
```

Each has an honest limitation, and naming it is worth more than a higher AUC:

- **Last.fm** records when a track *started*, never how long it played. The skip
  label is derived — next play under 30 s later means the current track was
  skipped. Session-final plays are dropped rather than silently labelled 0. There
  are no audio features or genre tags either, so the acoustic slots are filled
  with co-listening SVD coordinates and the "genres" are KMeans style clusters.
  Latent, not real, and labelled as such.
- **Spotify WSDM** has real skip labels and real audio features, but sessions are
  anonymised — there is no `user_id` at all. Each session becomes its own
  pseudo-user, so the user tower learns session intent rather than long-run taste
  and the user-ID embedding is close to useless.

---

## Known limitations

- Trained on logged impressions, so it inherits the deploying recommender's
  selection bias. Correcting it needs inverse-propensity weighting or a randomised
  exploration bucket; neither is implemented.
- Stage 1 uses a brute-force matvec, fine to ~1e6 tracks. Past that, swap in FAISS
  (the code is already factorised for it).
- Item vectors drift as rolling features update, so the index needs an hourly
  rebuild. Handled by design, not by code — there is no scheduler here.
- No online A/B harness. Every number is offline.
