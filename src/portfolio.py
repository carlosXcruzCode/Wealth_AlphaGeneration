"""
portfolio.py — Alpha opportunity identification and portfolio construction.

Composites ML alpha scores + sentiment + risk into a ranked opportunity list.
Builds an inverse-volatility-weighted portfolio (top-5 per period) vs. equal-weight benchmark.

Weights: 60% ML alpha + 25% sentiment + 15% risk-adjusted return

Outputs:
  - data/opportunity_ranking.csv
  - data/portfolio_weights.csv
  - outputs/charts/13-16_*.png
"""

import numpy as np
import pandas as pd
import pathlib
import sys
import warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import config

ASSET_CLASS_PREFIX = {
    "PE": "private_equity",
    "HF": "hedge_fund",
    "RA": "real_assets",
    "SC": "structured_credit",
}


# ── Risk metrics helper ────────────────────────────────────────────────────────

def _compute_risk_metrics(master: pd.DataFrame, window: int = 12) -> pd.DataFrame:
    """
    Compute rolling annualised Sharpe proxy for each asset.
    Returns long-format DataFrame: [date, asset, risk_score].
    """
    records = []
    for col in master.columns:
        ret = master[col]
        roll_ret = ret.rolling(window).apply(lambda x: (1+x).prod() - 1, raw=True)
        roll_vol = ret.rolling(window).std() * np.sqrt(12)
        sharpe   = roll_ret / (roll_vol + 1e-8)
        # Normalise to [0, 1] using min-max across time
        s_min, s_max = sharpe.min(), sharpe.max()
        norm_sharpe = (sharpe - s_min) / (s_max - s_min + 1e-8)
        df = pd.DataFrame({"date": ret.index, "asset": col, "risk_score": norm_sharpe})
        records.append(df)
    return pd.concat(records, ignore_index=True)


# ── Opportunity ranking ────────────────────────────────────────────────────────

def rank_opportunities(
    alpha_df: pd.DataFrame,
    sentiment_df: pd.DataFrame,
    risk_df: pd.DataFrame,
    w_ml: float  = config.ALPHA_WEIGHT_ML,
    w_sent: float = config.ALPHA_WEIGHT_SENTIMENT,
    w_risk: float = config.ALPHA_WEIGHT_RISK,
) -> pd.DataFrame:
    """
    Composite score = w_ml * alpha_score + w_sent * norm_sentiment + w_risk * risk_score.

    alpha_df  : columns [date, asset, asset_class, alpha_score]
    sentiment_df : index=date, columns=asset_class   (wide format)
    risk_df   : columns [date, asset, risk_score]   (0-1 normalised)

    Returns ranked DataFrame with composite_score column.
    """
    # Expand sentiment from asset-class to asset level
    alpha_df = alpha_df.copy()
    alpha_df["date"] = pd.to_datetime(alpha_df["date"])

    sent_long = sentiment_df.reset_index().melt(
        id_vars="date", var_name="asset_class", value_name="raw_sentiment"
    )
    sent_long["date"] = pd.to_datetime(sent_long["date"])
    # Normalise sentiment from [-1,1] → [0,1]
    sent_long["norm_sentiment"] = (sent_long["raw_sentiment"] + 1) / 2

    merged = alpha_df.merge(sent_long, on=["date", "asset_class"], how="left")

    risk_df = risk_df.copy()
    risk_df["date"] = pd.to_datetime(risk_df["date"])
    merged = merged.merge(risk_df, on=["date", "asset"], how="left")

    merged["composite_score"] = (
        w_ml   * merged["alpha_score"].fillna(0.5)
        + w_sent * merged["norm_sentiment"].fillna(0.5)
        + w_risk * merged["risk_score"].fillna(0.5)
    )
    merged["rank"] = merged.groupby("date")["composite_score"].rank(
        ascending=False, method="min"
    )
    return merged.sort_values(["date", "rank"]).reset_index(drop=True)


# ── Portfolio construction ─────────────────────────────────────────────────────

def construct_portfolio(
    ranked: pd.DataFrame,
    master: pd.DataFrame,
    top_n: int = config.PORTFOLIO_TOP_N,
    max_ac_weight: float = config.PORTFOLIO_MAX_ASSET_CLASS_WT,
) -> pd.DataFrame:
    """
    For each period:
    1. Select top_n assets by composite_score.
    2. Apply inverse-volatility weighting (trailing 6-month vol).
    3. Enforce max_ac_weight per asset class.
    4. Normalise weights to sum to 1.

    Returns wide DataFrame: index=date, columns=assets (weights).
    """
    all_assets = master.columns.tolist()
    dates      = sorted(ranked["date"].unique())
    weight_records = []

    for date in dates:
        top = ranked[ranked["date"] == date].head(top_n)
        selected = top["asset"].values

        # Compute inverse-vol weights from trailing 6m volatility
        vols = {}
        for asset in selected:
            if asset not in master.columns:
                vols[asset] = 1.0
                continue
            idx = master.index.get_loc(date) if date in master.index else -1
            if idx < 6:
                vols[asset] = 1.0
            else:
                window_ret = master.iloc[max(0, idx-6):idx][asset]
                v = window_ret.std()
                vols[asset] = max(v, 1e-6)

        inv_vol = {a: 1.0 / vols[a] for a in selected}
        total_iv = sum(inv_vol.values())
        weights  = {a: inv_vol[a] / total_iv for a in selected}

        # Enforce max asset-class weight
        asset_class_wt = {}
        for a, w in weights.items():
            ac = top[top["asset"] == a]["asset_class"].iloc[0]
            asset_class_wt[ac] = asset_class_wt.get(ac, 0) + w

        # Redistribute excess weight from capped asset classes
        excess = 0.0
        for ac, wt in asset_class_wt.items():
            if wt > max_ac_weight:
                ratio = max_ac_weight / wt
                excess += (wt - max_ac_weight)
                for a in weights:
                    if top[top["asset"] == a]["asset_class"].iloc[0] == ac:
                        weights[a] *= ratio

        # Distribute excess proportionally to non-capped assets
        non_capped = {a: w for a, w in weights.items()
                      if asset_class_wt.get(
                          top[top["asset"] == a]["asset_class"].iloc[0], 0
                      ) <= max_ac_weight}
        if non_capped and excess > 0:
            nc_sum = sum(non_capped.values())
            for a in non_capped:
                weights[a] += excess * (weights[a] / (nc_sum + 1e-8))

        # Final normalise
        w_sum = sum(weights.values())
        row = {a: 0.0 for a in all_assets}
        for a, w in weights.items():
            row[a] = w / w_sum if w_sum > 0 else 0.0
        row["date"] = date
        weight_records.append(row)

    wdf = pd.DataFrame(weight_records).set_index("date")
    wdf.index = pd.to_datetime(wdf.index)
    return wdf


# ── Portfolio performance ──────────────────────────────────────────────────────

def simulate_portfolio_returns(
    weights: pd.DataFrame, master: pd.DataFrame
) -> pd.Series:
    """Weighted return per period = sum(w_i * r_i)."""
    common_dates = weights.index.intersection(master.index)
    w = weights.loc[common_dates]
    r = master.loc[common_dates]
    port_ret = (w * r).sum(axis=1)
    port_ret.name = "portfolio"
    return port_ret


def equal_weight_benchmark(master: pd.DataFrame) -> pd.Series:
    ew = master.mean(axis=1)
    ew.name = "benchmark"
    return ew


# ── Charting ───────────────────────────────────────────────────────────────────

def plot_alpha_heatmap(
    alpha_df: pd.DataFrame, save_path: pathlib.Path | None = None
):
    import matplotlib.pyplot as plt
    import seaborn as sns

    try:
        plt.style.use(config.SEABORN_STYLE)
    except OSError:
        plt.style.use("seaborn-v0_8")

    pivot = alpha_df.pivot_table(
        index="asset", columns="date", values="alpha_score", aggfunc="mean"
    )
    # Sample every 3 months for readability
    pivot = pivot.iloc[:, ::3]

    fig, ax = plt.subplots(figsize=(16, 6))
    sns.heatmap(
        pivot, cmap="RdYlGn", center=0.5, vmin=0, vmax=1,
        linewidths=0.3, ax=ax, cbar_kws={"label": "Alpha Score"},
        xticklabels=[str(c)[:7] for c in pivot.columns],
        yticklabels=pivot.index,
    )
    ax.set_title("Composite Alpha Score Heatmap — Assets × Periods",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Asset")
    plt.xticks(rotation=45, ha="right", fontsize=7)
    plt.yticks(fontsize=8)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=config.FIGURE_DPI)
    return fig


def plot_portfolio_weights(
    weights: pd.DataFrame, save_path: pathlib.Path | None = None
):
    import matplotlib.pyplot as plt

    try:
        plt.style.use(config.SEABORN_STYLE)
    except OSError:
        plt.style.use("seaborn-v0_8")

    # Only plot assets that ever have non-zero weight
    active = weights.columns[(weights > 0.01).any()]
    w = weights[active]

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.stackplot(
        w.index, [w[col] for col in w.columns],
        labels=w.columns,
        colors=[config.WEALTH_PALETTE[i % len(config.WEALTH_PALETTE)]
                for i in range(len(w.columns))],
        alpha=0.85,
    )
    ax.set_ylim(0, 1)
    ax.set_title("Portfolio Weights Over Time (Stacked Area)",
                 fontsize=13, fontweight="bold")
    ax.set_ylabel("Weight")
    ax.legend(loc="upper left", fontsize=7, ncol=4)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=config.FIGURE_DPI)
    return fig


def plot_cumulative_returns(
    port_ret: pd.Series, bench_ret: pd.Series,
    save_path: pathlib.Path | None = None,
):
    import matplotlib.pyplot as plt

    try:
        plt.style.use(config.SEABORN_STYLE)
    except OSError:
        plt.style.use("seaborn-v0_8")

    cum_port  = (1 + port_ret).cumprod()
    cum_bench = (1 + bench_ret).cumprod()

    fig, ax = plt.subplots(figsize=config.FIGURE_SIZE)
    ax.plot(cum_port.index,  cum_port,  lw=2.0, color=config.WEALTH_PALETTE[0],
            label="Alpha Portfolio")
    ax.plot(cum_bench.index, cum_bench, lw=1.5, color=config.WEALTH_PALETTE[4],
            linestyle="--", label="Equal-Weight Benchmark")
    ax.fill_between(cum_port.index, cum_port, cum_bench,
                    where=cum_port >= cum_bench,
                    alpha=0.15, color=config.WEALTH_PALETTE[0], label="Outperformance")
    ax.fill_between(cum_port.index, cum_port, cum_bench,
                    where=cum_port < cum_bench,
                    alpha=0.15, color=config.WEALTH_PALETTE[4], label="Underperformance")
    ax.set_title("Cumulative Return: Alpha Portfolio vs. Equal-Weight Benchmark",
                 fontsize=13, fontweight="bold")
    ax.set_ylabel("Cumulative Return (indexed to 1)")
    ax.legend(fontsize=9)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=config.FIGURE_DPI)
    return fig


def plot_alpha_decay(
    ranked: pd.DataFrame, master: pd.DataFrame,
    save_path: pathlib.Path | None = None,
):
    """
    Alpha decay: correlation between alpha score and forward N-month return,
    for N = 1, 2, 3, 6, 9, 12.
    """
    import matplotlib.pyplot as plt

    try:
        plt.style.use(config.SEABORN_STYLE)
    except OSError:
        plt.style.use("seaborn-v0_8")

    horizons = [1, 2, 3, 6, 9, 12]
    correlations = []
    for h in horizons:
        rows = []
        for _, row in ranked.iterrows():
            asset = row["asset"]
            date  = pd.to_datetime(row["date"])
            if asset not in master.columns:
                continue
            idx = master.index.get_loc(date) if date in master.index else None
            if idx is None or idx + h >= len(master):
                continue
            fwd = (1 + master.iloc[idx:idx+h][asset]).prod() - 1
            rows.append({"alpha": row["composite_score"], "fwd_ret": fwd})
        if rows:
            df_h = pd.DataFrame(rows).dropna()
            corr = df_h["alpha"].corr(df_h["fwd_ret"])
        else:
            corr = 0.0
        correlations.append(corr)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(horizons, correlations, "o-", color=config.WEALTH_PALETTE[0], lw=2, ms=8)
    ax.axhline(0, color="black", lw=0.8, linestyle="--")
    ax.set_title("Alpha Signal Decay — Correlation vs. Forward Return Horizon",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Forward Horizon (months)")
    ax.set_ylabel("Pearson Correlation")
    ax.set_xticks(horizons)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=config.FIGURE_DPI)
    return fig


# ── Runner ─────────────────────────────────────────────────────────────────────

def run(save_data: bool = True, save_charts: bool = True):
    charts_dir = pathlib.Path(__file__).parents[1] / "outputs" / "charts"
    data_dir   = pathlib.Path(__file__).parents[1] / "data"
    charts_dir.mkdir(parents=True, exist_ok=True)

    print("Loading data …")
    master    = pd.read_csv(data_dir / "synthetic_assets.csv",
                            index_col="date", parse_dates=True)
    sentiment = pd.read_csv(data_dir / "sentiment_scores.csv",
                            index_col="date", parse_dates=True)
    alpha_df  = pd.read_csv(data_dir / "alpha_scores.csv", parse_dates=["date"])

    print("Computing risk metrics …")
    risk_df = _compute_risk_metrics(master)

    print("Ranking investment opportunities …")
    ranked = rank_opportunities(alpha_df, sentiment, risk_df)

    print(f"  Total ranked observations: {len(ranked):,}")
    print(f"  Date range: {ranked['date'].min().date()} → {ranked['date'].max().date()}")

    print("Constructing alpha portfolio …")
    weights = construct_portfolio(ranked, master)

    print("Simulating portfolio returns …")
    port_ret  = simulate_portfolio_returns(weights, master)
    bench_ret = equal_weight_benchmark(master)
    common    = port_ret.index.intersection(bench_ret.index)
    port_ret  = port_ret.loc[common]
    bench_ret = bench_ret.loc[common]

    # Summary statistics
    ann_port  = port_ret.mean() * 12
    ann_bench = bench_ret.mean() * 12
    vol_port  = port_ret.std() * np.sqrt(12)
    vol_bench = bench_ret.std() * np.sqrt(12)
    print(f"\n  Portfolio  — Ann. Return: {ann_port:+.2%}  Ann. Vol: {vol_port:.2%}  "
          f"Sharpe: {ann_port/vol_port:.2f}")
    print(f"  Benchmark  — Ann. Return: {ann_bench:+.2%}  Ann. Vol: {vol_bench:.2%}  "
          f"Sharpe: {ann_bench/vol_bench:.2f}")

    if save_data:
        ranked.to_csv(data_dir / "opportunity_ranking.csv", index=False)
        weights.to_csv(data_dir / "portfolio_weights.csv")
        pd.DataFrame({"portfolio": port_ret, "benchmark": bench_ret}).to_csv(
            data_dir / "portfolio_returns.csv"
        )
        print(f"\n  Saved CSVs to {data_dir}")

    print("Generating charts …")
    plot_alpha_heatmap(
        alpha_df,
        save_path=charts_dir / "13_alpha_heatmap.png" if save_charts else None,
    )
    plot_portfolio_weights(
        weights,
        save_path=charts_dir / "14_portfolio_weights.png" if save_charts else None,
    )
    plot_cumulative_returns(
        port_ret, bench_ret,
        save_path=charts_dir / "15_cumulative_returns.png" if save_charts else None,
    )
    plot_alpha_decay(
        ranked, master,
        save_path=charts_dir / "16_alpha_decay.png" if save_charts else None,
    )
    if save_charts:
        print(f"  Saved charts to {charts_dir}")

    return {
        "ranked":    ranked,
        "weights":   weights,
        "port_ret":  port_ret,
        "bench_ret": bench_ret,
        "alpha_df":  alpha_df,
        "master":    master,
    }
