"""
features.py — Financial feature engineering for the Alpha Generation project.

Builds the ML-ready feature matrix from:
  - Asset return statistics (rolling returns, volatility, drawdown, Sharpe, Calmar)
  - Statistical features (skewness, kurtosis, autocorrelation, Hurst exponent)
  - Macro interaction features (GDP spread, credit sensitivity, inflation beta)
  - Sentiment scores (joined from sentiment_scores.csv)

Target variable: forward 3-month return quartile (Q1=0 … Q4=3).
Warm-up: first 12 months dropped.

Output: data/feature_matrix.csv
"""

import numpy as np
import pandas as pd
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import config

ASSET_CLASS_PREFIX = {
    "PE": "private_equity",
    "HF": "hedge_fund",
    "RA": "real_assets",
    "SC": "structured_credit",
}


# ── Utility helpers ────────────────────────────────────────────────────────────

def _max_drawdown(series: pd.Series) -> float:
    cumret = (1 + series).cumprod()
    roll_max = cumret.cummax()
    drawdown = (cumret - roll_max) / roll_max
    return drawdown.min()


def _hurst_exponent(series: pd.Series, max_lag: int = 20) -> float:
    """Approximate Hurst exponent via R/S analysis."""
    lags = range(2, min(max_lag, len(series) // 2))
    tau  = []
    for lag in lags:
        chunks = [series.values[i:i+lag] for i in range(0, len(series)-lag, lag)]
        if not chunks:
            continue
        rs_vals = []
        for chunk in chunks:
            if len(chunk) < 2:
                continue
            mean_c   = np.mean(chunk)
            dev      = np.cumsum(chunk - mean_c)
            r_val    = np.ptp(dev)
            s_val    = np.std(chunk, ddof=1)
            if s_val > 0:
                rs_vals.append(r_val / s_val)
        if rs_vals:
            tau.append(np.mean(rs_vals))
    if len(tau) < 2:
        return 0.5
    log_tau  = np.log(tau)
    log_lags = np.log(list(range(2, 2 + len(tau))))
    h, _ = np.polyfit(log_lags, log_tau, 1)
    return float(np.clip(h, 0.0, 1.0))


# ── Feature builders ───────────────────────────────────────────────────────────

def build_return_features(
    returns: pd.Series, windows: tuple = (3, 6, 12)
) -> dict:
    """Rolling return, volatility, max drawdown, Sharpe, Calmar for one asset series."""
    feats = {}
    for w in windows:
        roll_ret = returns.rolling(w).apply(lambda x: (1+x).prod() - 1, raw=True)
        roll_vol = returns.rolling(w).std() * np.sqrt(12)
        feats[f"ret_{w}m"]  = roll_ret
        feats[f"vol_{w}m"]  = roll_vol
        feats[f"sharpe_{w}m"] = roll_ret / (roll_vol + 1e-8)

    # Max drawdown over trailing 12 months
    feats["max_dd_12m"] = returns.rolling(12).apply(_max_drawdown, raw=False)
    # Calmar: annualised return / abs(max_dd)
    # Clip to ±50 to prevent extreme values when max drawdown is near zero.
    ann_ret = returns.rolling(12).apply(lambda x: (1+x).prod() - 1, raw=True)
    feats["calmar_12m"] = (ann_ret / (feats["max_dd_12m"].abs() + 1e-8)).clip(-50, 50)

    return feats


def build_statistical_features(returns: pd.Series, window: int = 12) -> dict:
    """Higher-order statistics and memory measures."""
    feats = {}
    feats["skew_12m"]    = returns.rolling(window).skew()
    feats["kurt_12m"]    = returns.rolling(window).kurt()
    feats["autocorr_1"]  = returns.rolling(window).apply(
        lambda x: pd.Series(x).autocorr(lag=1) if len(x) > 1 else np.nan, raw=False
    )
    feats["hurst_12m"]   = returns.rolling(window).apply(
        lambda x: _hurst_exponent(pd.Series(x)), raw=False
    )
    return feats


def build_macro_features(
    returns: pd.Series, macro: pd.DataFrame
) -> dict:
    """Interaction with macro variables."""
    feats = {}
    feats["ret_vs_gdp"]       = returns - macro["gdp_growth"]
    feats["credit_sensitivity"] = returns.rolling(6).corr(macro["credit_spread"])
    feats["inflation_beta"]   = returns.rolling(6).corr(macro["cpi"])
    return feats


# ── Master feature matrix ──────────────────────────────────────────────────────

def build_feature_matrix(
    master: pd.DataFrame,
    macro: pd.DataFrame,
    sentiment: pd.DataFrame,
    warmup_months: int = 12,
    fwd_window: int = 3,
) -> pd.DataFrame:
    """
    Build the full feature matrix.

    For each asset × period, compute all features and attach the target:
    forward `fwd_window`-month return quartile (0-3).

    Drops warmup_months rows and any row with NaN.
    """
    all_rows = []

    for asset_col in master.columns:
        pfx = asset_col[:2]
        ac  = ASSET_CLASS_PREFIX.get(pfx, pfx)
        ret = master[asset_col].dropna()

        ret_feats  = build_return_features(ret)
        stat_feats = build_statistical_features(ret)
        mac_feats  = build_macro_features(ret, macro)

        df_asset = pd.DataFrame(
            {**ret_feats, **stat_feats, **mac_feats},
            index=ret.index,
        )
        df_asset.columns = [f"{asset_col}__{c}" for c in df_asset.columns]

        # Sentiment score for this asset's class
        if ac in sentiment.columns:
            df_asset[f"{asset_col}__sentiment"] = sentiment[ac]

        # Macro levels as features (same for all assets)
        for mc in macro.columns:
            df_asset[f"macro__{mc}"] = macro[mc]

        # Target: forward 3-month return quartile
        fwd_ret = ret.rolling(fwd_window).apply(
            lambda x: (1+x).prod() - 1, raw=True
        ).shift(-fwd_window)
        df_asset[f"{asset_col}__target"] = fwd_ret

        # Asset id + class columns
        df_asset["asset"]       = asset_col
        df_asset["asset_class"] = ac
        df_asset.index.name     = "date"

        all_rows.append(df_asset)

    combined = pd.concat(all_rows, axis=0).sort_index()

    # Drop warm-up period
    min_date = combined.index.min() + pd.DateOffset(months=warmup_months)
    combined = combined[combined.index >= min_date]

    # Build a flat row-per-asset-period frame
    records = []
    for asset_col in master.columns:
        pfx = asset_col[:2]
        ac  = ASSET_CLASS_PREFIX.get(pfx, pfx)
        sub = combined[combined["asset"] == asset_col].copy()

        # Rename feature columns (strip asset prefix)
        feat_cols = [c for c in sub.columns
                     if c.startswith(f"{asset_col}__") or c.startswith("macro__")]
        target_col = f"{asset_col}__target"

        rename_map = {c: c.replace(f"{asset_col}__", "").replace("macro__", "macro_")
                      for c in feat_cols}
        rename_map[target_col] = "target_raw"
        sub = sub.rename(columns=rename_map)
        records.append(sub)

    flat = pd.concat(records, axis=0).sort_values(["date", "asset"])
    flat = flat.dropna(subset=["target_raw"])

    # Compute forward return quartile as classification target (within period)
    flat["target"] = flat.groupby("date")["target_raw"].transform(
        lambda x: pd.qcut(x, 4, labels=False, duplicates="drop")
    )
    flat = flat.dropna(subset=["target"])
    flat["target"] = flat["target"].astype(int)

    return flat.reset_index()


# ── Charting ───────────────────────────────────────────────────────────────────

def plot_feature_correlation(
    feature_matrix: pd.DataFrame, save_path: pathlib.Path | None = None
):
    import matplotlib.pyplot as plt
    import seaborn as sns

    try:
        plt.style.use(config.SEABORN_STYLE)
    except OSError:
        plt.style.use("seaborn-v0_8")

    num_cols = feature_matrix.select_dtypes(include=np.number).columns.tolist()
    drop_cols = ["target", "target_raw"]
    feat_cols = [c for c in num_cols if c not in drop_cols][:25]

    corr = feature_matrix[feat_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(
        corr, mask=mask, annot=False, cmap="coolwarm",
        center=0, vmin=-1, vmax=1, linewidths=0.2, ax=ax,
    )
    ax.set_title("Feature Correlation Heatmap (top 25 features)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=config.FIGURE_DPI)
    return fig


def plot_target_distribution(
    feature_matrix: pd.DataFrame, save_path: pathlib.Path | None = None
):
    import matplotlib.pyplot as plt
    import seaborn as sns

    try:
        plt.style.use(config.SEABORN_STYLE)
    except OSError:
        plt.style.use("seaborn-v0_8")

    fig, axes = plt.subplots(1, 2, figsize=config.FIGURE_SIZE)

    # Overall target distribution
    counts = feature_matrix["target"].value_counts().sort_index()
    axes[0].bar(
        [f"Q{i+1}" for i in counts.index],
        counts.values,
        color=config.WEALTH_PALETTE[:4],
        edgecolor="white",
    )
    axes[0].set_title("Target Quartile Distribution (All Assets)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Return Quartile")
    axes[0].set_ylabel("Count")

    # By asset class
    ac_counts = feature_matrix.groupby(["asset_class", "target"]).size().unstack(fill_value=0)
    ac_counts.columns = [f"Q{i+1}" for i in ac_counts.columns]
    ac_counts.plot(kind="bar", ax=axes[1], color=config.WEALTH_PALETTE[:4],
                   edgecolor="white", rot=20)
    axes[1].set_title("Target Quartile Distribution by Asset Class", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Count")
    axes[1].legend(fontsize=8)

    fig.suptitle("Classification Target — Forward 3-Month Return Quartile",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=config.FIGURE_DPI)
    return fig


# ── Runner ─────────────────────────────────────────────────────────────────────

def run(save_data: bool = True, save_charts: bool = True) -> pd.DataFrame:
    """Load data, build feature matrix, save CSV and charts."""
    charts_dir = pathlib.Path(__file__).parents[1] / "outputs" / "charts"
    data_dir   = pathlib.Path(__file__).parents[1] / "data"
    charts_dir.mkdir(parents=True, exist_ok=True)

    print("Loading source data …")
    master    = pd.read_csv(data_dir / "synthetic_assets.csv",
                            index_col="date", parse_dates=True)
    macro     = pd.read_csv(data_dir / "macro_indicators.csv",
                            index_col="date", parse_dates=True)
    sentiment = pd.read_csv(data_dir / "sentiment_scores.csv",
                            index_col="date", parse_dates=True)

    print("Building feature matrix …")
    fm = build_feature_matrix(master, macro, sentiment)
    print(f"  Feature matrix: {fm.shape[0]:,} rows × {fm.shape[1]} columns")
    print(f"  Feature count : {fm.shape[1] - 4} (excl. date/asset/class/target)")
    print(f"  Date range    : {fm['date'].min().date()} → {fm['date'].max().date()}")

    if save_data:
        fm.to_csv(data_dir / "feature_matrix.csv", index=False)
        print(f"  Saved feature_matrix.csv to {data_dir}")

    print("Generating charts …")
    plot_feature_correlation(
        fm, save_path=charts_dir / "07_feature_correlation.png" if save_charts else None
    )
    plot_target_distribution(
        fm, save_path=charts_dir / "08_target_distribution.png" if save_charts else None
    )
    if save_charts:
        print(f"  Saved charts to {charts_dir}")

    return fm
