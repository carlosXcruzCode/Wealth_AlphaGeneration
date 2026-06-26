"""
config.py — Global constants and configuration for the Alpha Generation project.
"""

import numpy as np

# ── Reproducibility ──────────────────────────────────────────────────────────
RANDOM_SEED = 42

# ── Simulation period (monthly frequency) ────────────────────────────────────
START_DATE = "2018-01-31"
END_DATE   = "2024-12-31"
FREQ       = "ME"          # Month-End

# ── Asset universe ────────────────────────────────────────────────────────────
N_PE_FUNDS        = 5
N_HEDGE_FUNDS     = 8
N_REAL_ASSETS     = 6
N_CREDIT_TRANCHES = 4

ASSET_CLASSES = {
    "private_equity":    N_PE_FUNDS,
    "hedge_fund":        N_HEDGE_FUNDS,
    "real_assets":       N_REAL_ASSETS,
    "structured_credit": N_CREDIT_TRANCHES,
}

# Flat list of all asset identifiers
ASSET_IDS = (
    [f"PE_{i+1:02d}"  for i in range(N_PE_FUNDS)]
    + [f"HF_{i+1:02d}" for i in range(N_HEDGE_FUNDS)]
    + [f"RA_{i+1:02d}" for i in range(N_REAL_ASSETS)]
    + [f"SC_{i+1:02d}" for i in range(N_CREDIT_TRANCHES)]
)

# ── ML model hyper-parameters ─────────────────────────────────────────────────
RF_PARAMS = dict(
    n_estimators=300,
    max_depth=6,
    min_samples_leaf=5,
    random_state=RANDOM_SEED,
    n_jobs=-1,
)

XGB_PARAMS = dict(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="mlogloss",
    random_state=RANDOM_SEED,
    verbosity=0,
)

LGBM_PARAMS = dict(
    n_estimators=300,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    verbose=-1,
    random_state=RANDOM_SEED,
)

# ── Train / test split ────────────────────────────────────────────────────────
TRAIN_RATIO = 0.70          # first 70 % of periods → train

# ── Alpha score composite weights ─────────────────────────────────────────────
ALPHA_WEIGHT_ML        = 0.60
ALPHA_WEIGHT_SENTIMENT = 0.25
ALPHA_WEIGHT_RISK      = 0.15

# ── Portfolio construction ────────────────────────────────────────────────────
PORTFOLIO_TOP_N              = 5
PORTFOLIO_MAX_ASSET_CLASS_WT = 0.40   # max weight per asset class

# ── Visualization ─────────────────────────────────────────────────────────────
SEABORN_STYLE = "seaborn-v0_8-darkgrid"

WEALTH_PALETTE = [
    "#1B4F72",   # deep navy     — primary
    "#2E86AB",   # steel blue
    "#A23B72",   # plum
    "#F18F01",   # amber
    "#C73E1D",   # brick red
    "#3B1F2B",   # dark wine
    "#44BBA4",   # teal
    "#E94F37",   # coral
    "#393E41",   # charcoal
    "#F5F749",   # yellow accent
]

FIGURE_DPI  = 150
FIGURE_SIZE = (12, 6)   # default single-panel size
