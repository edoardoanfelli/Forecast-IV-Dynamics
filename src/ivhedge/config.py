"""Paths and constants shared by every task."""

from __future__ import annotations

from pathlib import Path

# --- paths ---------------------------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parents[2]
RAW_PATH = PROJECT_DIR / "data" / "raw" / "option_dataset.parquet.gzip"
PANEL_PATH = PROJECT_DIR / "data" / "processed" / "panel.parquet"
DAILY_PATH = PROJECT_DIR / "data" / "processed" / "daily.parquet"
REGIME_PATH = PROJECT_DIR / "data" / "processed" / "regime_probs.parquet"
RESULTS_DIR = PROJECT_DIR / "results"

# --- Task 1: filters -----------------------------------------------------------
MIN_DTE = 14        # keep contracts with DTE > MIN_DTE
DELTA_MIN = 0.05    # liquid core: DELTA_MIN <= |delta| <= DELTA_MAX
DELTA_MAX = 0.95
STEP_TOL = 0.002    # largest accepted gap between the quoted and the official index return

# --- Task 1: features ----------------------------------------------------------
DAYS_PER_YEAR = 365.0
VOV_WINDOW = 21     # trading days used by the rolling volatility-of-volatility
VOV_MIN_PERIODS = 10
FEATURES = ["RET", "ABS_DELTA", "DELTA_SQ", "DTE", "VIX", "VOV"]

# --- Task 1: sample-selection diagnostic ---------------------------------------
DELTA_BINS = [0.15, 0.20, 0.30, 0.50, 0.70, 0.80, 0.85]  # the source spans 0.15 to 0.85
MOVE_BINS = [-float("inf"), -0.01, 0.0, 0.01, float("inf")]
MOVE_LABELS = ["below -1%", "-1% to 0", "0 to 1%", "above 1%"]

# --- Task 1: evaluation protocol -----------------------------------------------
TRAIN_MONTHS = 36
N_TEST_MONTHS = 84

# --- Task 2: regimes -----------------------------------------------------------
REGIME_QUANTILE = 0.80  # turbulent: VOV above this quantile of the training window
REGIME_VIX = 19.0       # alternative definition (Cao, Chen and Hull, 2020)
SNIPPET_TAU = 0.005     # threshold of the router snippet in the brief

# --- Task 3: innovation of the implied volatility ------------------------------
INNOVATION_PATH = PROJECT_DIR / "data" / "processed" / "innovation_forecasts.parquet"
RIDGE_ALPHAS = [0.0, 1e-3, 1e-2, 1e-1, 1.0, 10.0]  # penalty per observation, standardised inputs
NN_WIDTH = 32             # as in the snippet of the brief
NN_LR = 1e-3
NN_WEIGHT_DECAY = 1e-5
NN_BATCH = 2048
NN_MAX_EPOCHS = 40
NN_PATIENCE = 5
NN_VALID_SHARE = 0.20     # last 20% of the days of the window, as in Bloch and Jafarov (2026b)
NN_MIN_VALID_DAYS = 5     # a regime with fewer validation days is stopped on the whole validation part
NN_SEEDS = (0, 1, 2)      # forecasts are averaged over the seeds
TURBULENT_WEIGHT = 2.0    # weight of the turbulent days in the vol-of-vol weighted variant

SEED = 42
