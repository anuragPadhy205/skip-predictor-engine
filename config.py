"""Central configuration. Everything the pipeline needs lives here."""
from dataclasses import dataclass, field, asdict
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
REPORTS = ROOT / "reports"
for _p in (DATA, ARTIFACTS, REPORTS):
    _p.mkdir(parents=True, exist_ok=True)

DB_PATH = DATA / "audio.duckdb"
FEATURES_PARQUET = DATA / "features.parquet"

# ---------------------------------------------------------------- scale presets
# Pick with:  python -m src.simulate --scale medium
SCALES = {
    # name        users  tracks  artists  days  avg_sessions_per_user_per_day
    "tiny":   dict(n_users=500,   n_tracks=2_000,   n_artists=300,   n_days=45,  sessions_per_user_day=0.9),
    "small":  dict(n_users=2_000, n_tracks=8_000,   n_artists=1_200, n_days=60,  sessions_per_user_day=1.0),
    "medium": dict(n_users=10_000, n_tracks=30_000, n_artists=4_000, n_days=90,  sessions_per_user_day=1.1),
    "large":  dict(n_users=40_000, n_tracks=120_000, n_artists=15_000, n_days=120, sessions_per_user_day=1.2),
}

# Acoustic feature names (mirrors the classic Spotify audio-features schema)
ACOUSTIC_COLS = [
    "danceability", "energy", "valence", "acousticness",
    "instrumentalness", "speechiness", "liveness", "tempo_z", "loudness_z",
]

N_GENRES = 16
GENRES = [
    "pop", "rock", "indie", "hiphop", "rnb", "electronic", "house", "techno",
    "metal", "jazz", "classical", "folk", "country", "latin", "ambient", "punk",
]

HISTORY_LEN = 8          # how many previously-played tracks feed the sequence encoder
SKIP_THRESHOLD_MS = 30_000   # "skip" = stopped playing within 30 seconds


@dataclass
class TrainConfig:
    emb_dim: int = 32            # id-embedding width
    tower_dim: int = 64          # final embedding space (both towers output this)
    hidden: tuple = (256, 128)
    dropout: float = 0.15
    lr: float = 3e-3
    weight_decay: float = 1e-5
    batch_size: int = 4096
    epochs: int = 6
    patience: int = 2
    pos_weight: float | None = None   # None -> auto-computed from train label balance
    num_workers: int = 0
    seed: int = 1337
    # temporal split: last `test_days` are test, `val_days` before that are val
    val_days: int = 7
    test_days: int = 7
    # cost of a bad recommendation relative to a missed good one (used for
    # threshold selection -- see evaluate.py)
    fp_cost_ratio: float = 4.0

    def save(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2, default=str))
