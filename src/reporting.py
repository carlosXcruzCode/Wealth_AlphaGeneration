"""
reporting.py — Generates the executive summary 2×3 multi-panel figure.

Panels:
  [0,0] NAV evolution (PE J-Curve)
  [0,1] Sentiment scores over time
  [0,2] Feature importance (best model)
  [1,0] Alpha score heatmap (asset class averages)
  [1,1] Portfolio weights stacked area
  [1,2] Cumulative return vs. benchmark

Output: outputs/summary_report.png
"""

import numpy as np
import pandas as pd
import pathlib
import sys
import warnings
warnings.filterwarnings("ignore")

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import config

ROOT = pathlib.Path(__file__).parents[1]


def generate_summary_report(save: bool = True) -> "matplotlib.figure.Figure":
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    import seaborn as sns
    import joblib

    try:
        plt.style.use(config.SEABORN_STYLE)
    except OSError:
        plt.style.use("seaborn-v0_8")

    DATA_DIR   = ROOT / "data"
    MODELS_DIR = ROOT / "models"
    OUT_DIR    = ROOT / "outputs"
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ── Load all data ──────────────────────────────────────────────────────────
    master    = pd.read_csv(DATA_DIR / "synthetic_assets.csv",
                            index_col="date", parse_dates=True)
    pe_nav    = pd.read_csv(DATA_DIR / "pe_nav.csv",
                            index_col="date", parse_dates=True)
    sentiment = pd.read_csv(DATA_DIR / "sentiment_scores.csv",
                            index_col="date", parse_dates=True)
    alpha_df  = pd.read_csv(DATA_DIR / "alpha_scores.csv", parse_dates=["date"])
    fm        = pd.read_csv(DATA_DIR / "feature_matrix.csv", parse_dates=["date"])
    port_rets = pd.read_csv(DATA_DIR / "portfolio_returns.csv",
                            index_col=0, parse_dates=True)
    weights   = pd.read_csv(DATA_DIR / "portfolio_weights.csv",
                            index_col="date", parse_dates=True)

    rf_model  = joblib.load(MODELS_DIR / "rf_model.pkl")

    # ── Build figure ───────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(20, 12))
    gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.32)
    axes = [[fig.add_subplot(gs[r, c]) for c in range(3)] for r in range(2)]

    pal = config.WEALTH_PALETTE

    # ── Panel [0,0] — PE J-Curve NAV ──────────────────────────────────────────
    ax = axes[0][0]
    for i, col in enumerate(pe_nav.columns):
        ax.plot(pe_nav.index, pe_nav[col],
                color=pal[i % len(pal)], lw=1.4, label=col)
    ax.set_title("Private Equity — J-Curve NAV", fontsize=11, fontweight="bold")
    ax.set_ylabel("NAV (× invested)")
    ax.legend(fontsize=7, ncol=2)
    ax.xaxis.set_major_locator(plt.MaxNLocator(5))

    # ── Panel [0,1] — Sentiment Scores ────────────────────────────────────────
    ax = axes[0][1]
    for i, col in enumerate(sentiment.columns):
        ax.plot(sentiment.index, sentiment[col],
                color=pal[i % len(pal)], lw=1.4,
                label=col.replace("_", " ").title())
    ax.axhline(0, color="black", lw=0.8, linestyle="--")
    ax.set_title("Market Sentiment Score by Asset Class", fontsize=11, fontweight="bold")
    ax.set_ylabel("Sentiment [-1 → +1]")
    ax.legend(fontsize=7)
    ax.xaxis.set_major_locator(plt.MaxNLocator(5))

    # ── Panel [0,2] — Feature Importance (RF) ─────────────────────────────────
    ax = axes[0][2]
    drop_cols = {"date", "asset", "asset_class", "target", "target_raw"}
    feat_cols = [c for c in fm.columns
                 if c not in drop_cols and fm[c].dtype in (np.float64, np.int64, float, int)]
    importances = rf_model.feature_importances_
    top_n = min(12, len(feat_cols))
    idx   = np.argsort(importances)[-top_n:]
    labels = [feat_cols[i] for i in idx]
    vals   = importances[idx]
    ax.barh(range(top_n), vals, color=pal[0], edgecolor="white")
    ax.set_yticks(range(top_n))
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_title("Top Feature Importance (Random Forest)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Importance")

    # ── Panel [1,0] — Alpha Score by Asset Class ───────────────────────────────
    ax = axes[1][0]
    ac_order = ["private_equity", "hedge_fund", "real_assets", "structured_credit"]
    for i, ac in enumerate(ac_order):
        sub = alpha_df[alpha_df["asset_class"] == ac]
        avg = sub.groupby("date")["alpha_score"].mean()
        ax.plot(avg.index, avg.values, color=pal[i % len(pal)], lw=1.6,
                label=ac.replace("_", " ").title())
    ax.axhline(0.5, color="black", lw=0.8, linestyle="--")
    ax.set_title("Composite Alpha Score — by Asset Class", fontsize=11, fontweight="bold")
    ax.set_ylabel("Alpha Score [0-1]")
    ax.legend(fontsize=7)
    ax.xaxis.set_major_locator(plt.MaxNLocator(5))

    # ── Panel [1,1] — Portfolio Weights ────────────────────────────────────────
    ax = axes[1][1]
    active = weights.columns[(weights > 0.01).any()]
    w = weights[active]
    ax.stackplot(
        w.index,
        [w[col].values for col in w.columns],
        labels=w.columns,
        colors=[pal[i % len(pal)] for i in range(len(w.columns))],
        alpha=0.85,
    )
    ax.set_ylim(0, 1)
    ax.set_title("Portfolio Allocation Weights Over Time", fontsize=11, fontweight="bold")
    ax.set_ylabel("Weight")
    ax.legend(loc="upper left", fontsize=6, ncol=3)
    ax.xaxis.set_major_locator(plt.MaxNLocator(5))

    # ── Panel [1,2] — Cumulative Returns ──────────────────────────────────────
    ax = axes[1][2]
    port_ret  = port_rets["portfolio"]
    bench_ret = port_rets["benchmark"]
    cum_port  = (1 + port_ret).cumprod()
    cum_bench = (1 + bench_ret).cumprod()
    ax.plot(cum_port.index,  cum_port,  lw=2.0, color=pal[0], label="Alpha Portfolio")
    ax.plot(cum_bench.index, cum_bench, lw=1.5, color=pal[4],
            linestyle="--", label="Equal-Weight Benchmark")
    ax.fill_between(cum_port.index, cum_port, cum_bench,
                    where=cum_port >= cum_bench, alpha=0.13, color=pal[0])
    ax.fill_between(cum_port.index, cum_port, cum_bench,
                    where=cum_port < cum_bench,  alpha=0.13, color=pal[4])
    ax.set_title("Cumulative Return vs. Benchmark", fontsize=11, fontweight="bold")
    ax.set_ylabel("Cumulative Return")
    ax.legend(fontsize=9)
    ax.xaxis.set_major_locator(plt.MaxNLocator(5))

    # ── Suptitle ───────────────────────────────────────────────────────────────
    fig.suptitle(
        "Alpha Generation — Wealth Management  |  Alternative Assets  |  2018–2024",
        fontsize=15, fontweight="bold", y=1.01,
    )

    plt.tight_layout()

    if save:
        out_path = OUT_DIR / "summary_report.png"
        fig.savefig(out_path, dpi=config.FIGURE_DPI, bbox_inches="tight")
        print(f"  Summary report saved to {out_path}")

    return fig
