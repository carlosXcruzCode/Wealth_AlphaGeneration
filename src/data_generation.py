"""
data_generation.py — Synthetic alternative asset data generators.

Produces monthly observations (2018-2024) for:
  - Private Equity   (5 funds)  — J-curve NAV via logistic growth
  - Hedge Funds      (8 funds)  — correlated GBM with regime switching
  - Real Assets      (6 assets) — autocorrelated NAV with inflation linkage
  - Structured Credit(4 tranch) — credit spread + default event simulation
  - Macro indicators            — GDP, CPI, credit spread index, VIX proxy (AR-1)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import config

RNG = np.random.default_rng(config.RANDOM_SEED)

DATES = pd.date_range(config.START_DATE, config.END_DATE, freq=config.FREQ)
T = len(DATES)


# ── Private Equity ─────────────────────────────────────────────────────────────

def generate_private_equity(n_funds: int = config.N_PE_FUNDS) -> pd.DataFrame:
    """
    J-curve NAV: capital deployment phase (negative early returns) followed
    by value creation and exit distributions.
    Returns a DataFrame of monthly NAV indexed by date, columns = fund IDs.
    """
    records = {}
    for i in range(n_funds):
        # Logistic growth midpoint varies per fund (month 18-36)
        mid   = RNG.integers(18, 36)
        k     = RNG.uniform(0.15, 0.35)          # growth rate
        peak  = RNG.uniform(1.6, 2.8)            # terminal multiple
        noise = RNG.normal(0, 0.015, T)
        t_arr = np.arange(T)
        nav   = peak / (1 + np.exp(-k * (t_arr - mid))) + noise
        # Early J-curve dip: first 6 months negative contribution
        nav[:6] = nav[:6] - RNG.uniform(0.05, 0.12, 6)
        nav = np.maximum(nav, 0.1)               # floor NAV > 0
        records[f"PE_{i+1:02d}"] = nav
    df = pd.DataFrame(records, index=DATES)
    df.index.name = "date"
    return df


# ── Hedge Funds ────────────────────────────────────────────────────────────────

def generate_hedge_funds(n_funds: int = config.N_HEDGE_FUNDS) -> pd.DataFrame:
    """
    Correlated GBM returns with two regimes: bull (low vol) and bear (high vol).
    Regime switching driven by a Markov chain.
    Returns monthly returns DataFrame.
    """
    # Regime Markov chain  (bull→bear prob, bear→bull prob)
    P_bb = 0.05   # prob transition bull→bear
    P_ub = 0.15   # prob transition bear→bull
    regime = np.zeros(T, dtype=int)   # 0=bull, 1=bear
    for t in range(1, T):
        if regime[t-1] == 0:
            regime[t] = int(RNG.random() < P_bb)
        else:
            regime[t] = int(RNG.random() > P_ub)

    bull_mu  = RNG.uniform(0.005, 0.015, n_funds)
    bear_mu  = RNG.uniform(-0.02, -0.005, n_funds)
    bull_sig = RNG.uniform(0.02,  0.04,  n_funds)
    bear_sig = RNG.uniform(0.04,  0.08,  n_funds)

    # Correlation matrix (mild positive correlation across funds)
    corr_base = RNG.uniform(0.2, 0.5, (n_funds, n_funds))
    corr = (corr_base + corr_base.T) / 2
    np.fill_diagonal(corr, 1.0)
    L = np.linalg.cholesky(np.clip(corr, -0.99, 0.99))

    returns = np.zeros((T, n_funds))
    for t in range(T):
        mu  = bull_mu  if regime[t] == 0 else bear_mu
        sig = bull_sig if regime[t] == 0 else bear_sig
        z   = L @ RNG.standard_normal(n_funds)
        returns[t] = mu + sig * z

    cols = [f"HF_{i+1:02d}" for i in range(n_funds)]
    df = pd.DataFrame(returns, index=DATES, columns=cols)
    df.index.name = "date"
    return df


# ── Real Assets ────────────────────────────────────────────────────────────────

def generate_real_assets(n_assets: int = config.N_REAL_ASSETS) -> pd.DataFrame:
    """
    NAV series with autocorrelation (AR-1) plus CPI linkage (inflation beta).
    Returns monthly NAV DataFrame.
    """
    # Inflation proxy (AR-1)
    cpi = np.zeros(T)
    cpi[0] = 0.002
    for t in range(1, T):
        cpi[t] = 0.7 * cpi[t-1] + RNG.normal(0.002, 0.001)

    records = {}
    for i in range(n_assets):
        beta_cpi = RNG.uniform(0.3, 0.8)       # inflation linkage
        ar1_coef = RNG.uniform(0.6, 0.85)      # autocorrelation
        base_mu  = RNG.uniform(0.003, 0.008)   # baseline drift
        sigma    = RNG.uniform(0.01, 0.025)

        nav = np.zeros(T)
        nav[0] = 1.0
        for t in range(1, T):
            r_t = (ar1_coef * (nav[t-1] - 1.0)
                   + base_mu
                   + beta_cpi * cpi[t]
                   + RNG.normal(0, sigma))
            nav[t] = nav[t-1] * (1 + r_t)
        records[f"RA_{i+1:02d}"] = nav

    df = pd.DataFrame(records, index=DATES)
    df.index.name = "date"
    return df


# ── Structured Credit ──────────────────────────────────────────────────────────

def generate_structured_credit(
    n_tranches: int = config.N_CREDIT_TRANCHES,
) -> pd.DataFrame:
    """
    Tranche returns driven by credit spread simulation (mean-reverting)
    plus stochastic default events.
    Returns monthly return DataFrame.
    """
    # Credit spread (Vasicek mean reversion)
    kappa = 0.3
    theta = 0.02       # long-run mean spread
    sigma_spread = 0.005
    spread = np.zeros(T)
    spread[0] = 0.02
    for t in range(1, T):
        spread[t] = (spread[t-1]
                     + kappa * (theta - spread[t-1])
                     + sigma_spread * RNG.standard_normal())
        spread[t] = max(spread[t], 0.001)

    # Seniority: SC_01 = senior (low yield, low risk) → SC_04 = equity tranche
    records = {}
    for i in range(n_tranches):
        seniority = (i + 1) / n_tranches        # 0.25 → 1.0
        base_yield = 0.003 + seniority * 0.008
        default_prob = 0.002 + seniority * 0.015   # monthly default prob

        rets = np.zeros(T)
        for t in range(T):
            default_hit = RNG.random() < default_prob
            loss = RNG.uniform(0.02, 0.10) if default_hit else 0.0
            rets[t] = base_yield + spread[t] * seniority - loss
        records[f"SC_{i+1:02d}"] = rets

    df = pd.DataFrame(records, index=DATES)
    df.index.name = "date"
    return df


# ── Macro Indicators ───────────────────────────────────────────────────────────

def generate_macro_indicators() -> pd.DataFrame:
    """
    AR(1) processes for GDP growth proxy, CPI, credit spread index, VIX proxy.
    Returns monthly macro DataFrame.
    """
    def ar1(phi, mu, sigma, t=T):
        x = np.zeros(t)
        x[0] = mu
        for i in range(1, t):
            x[i] = phi * x[i-1] + (1 - phi) * mu + sigma * RNG.standard_normal()
        return x

    df = pd.DataFrame({
        "gdp_growth":    ar1(phi=0.7,  mu=0.005,  sigma=0.003),
        "cpi":           ar1(phi=0.75, mu=0.003,  sigma=0.001),
        "credit_spread": ar1(phi=0.85, mu=0.02,   sigma=0.004),
        "vix_proxy":     np.abs(ar1(phi=0.6, mu=18.0, sigma=5.0)),
    }, index=DATES)
    df.index.name = "date"
    return df


# ── Master Dataset ─────────────────────────────────────────────────────────────

def build_master_dataset(
    pe_nav: pd.DataFrame,
    hf_ret: pd.DataFrame,
    ra_nav: pd.DataFrame,
    sc_ret: pd.DataFrame,
) -> pd.DataFrame:
    """
    Convert all NAV series to monthly returns and merge with HF/SC returns.
    Returns a wide DataFrame: rows = dates, columns = asset returns.
    """
    pe_ret = pe_nav.pct_change().iloc[1:]
    ra_ret = ra_nav.pct_change().iloc[1:]
    hf = hf_ret.iloc[1:]
    sc = sc_ret.iloc[1:]

    master = pd.concat([pe_ret, hf, ra_ret, sc], axis=1)
    master.index.name = "date"
    return master


# ── Charting ───────────────────────────────────────────────────────────────────

def plot_return_distribution(master: pd.DataFrame, save_path: pathlib.Path | None = None):
    asset_class_map = {
        "PE": "Private Equity",
        "HF": "Hedge Fund",
        "RA": "Real Assets",
        "SC": "Structured Credit",
    }
    data = master.copy()
    data.columns.name = "asset"
    long = data.reset_index().melt(id_vars="date", var_name="asset", value_name="return")
    long["class"] = long["asset"].str[:2].map(asset_class_map)

    try:
        plt.style.use(config.SEABORN_STYLE)
    except OSError:
        plt.style.use("seaborn-v0_8")

    fig, ax = plt.subplots(figsize=config.FIGURE_SIZE)
    sns.boxplot(data=long, x="class", y="return", palette=config.WEALTH_PALETTE[:4], ax=ax)
    ax.axhline(0, color="black", lw=0.8, linestyle="--")
    ax.set_title("Monthly Return Distribution by Asset Class", fontsize=14, fontweight="bold")
    ax.set_xlabel("Asset Class")
    ax.set_ylabel("Monthly Return")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.1%}"))
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=config.FIGURE_DPI)
    return fig


def plot_correlation_heatmap(master: pd.DataFrame, save_path: pathlib.Path | None = None):
    try:
        plt.style.use(config.SEABORN_STYLE)
    except OSError:
        plt.style.use("seaborn-v0_8")

    corr = master.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
        center=0, vmin=-1, vmax=1, linewidths=0.4, ax=ax,
        annot_kws={"size": 7},
    )
    ax.set_title("Asset Return Correlation Matrix", fontsize=14, fontweight="bold")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=config.FIGURE_DPI)
    return fig


def plot_nav_evolution(
    pe_nav: pd.DataFrame, ra_nav: pd.DataFrame,
    save_path: pathlib.Path | None = None
):
    try:
        plt.style.use(config.SEABORN_STYLE)
    except OSError:
        plt.style.use("seaborn-v0_8")

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for i, col in enumerate(pe_nav.columns):
        axes[0].plot(pe_nav.index, pe_nav[col],
                     color=config.WEALTH_PALETTE[i % len(config.WEALTH_PALETTE)],
                     lw=1.5, label=col)
    axes[0].set_title("Private Equity — NAV Evolution (J-Curve)", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("NAV (× invested)")
    axes[0].legend(fontsize=8)

    for i, col in enumerate(ra_nav.columns):
        axes[1].plot(ra_nav.index, ra_nav[col],
                     color=config.WEALTH_PALETTE[i % len(config.WEALTH_PALETTE)],
                     lw=1.5, label=col)
    axes[1].set_title("Real Assets — NAV Evolution", fontsize=12, fontweight="bold")
    axes[1].set_ylabel("NAV (indexed)")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=config.FIGURE_DPI)
    return fig


def plot_macro_indicators(macro: pd.DataFrame, save_path: pathlib.Path | None = None):
    try:
        plt.style.use(config.SEABORN_STYLE)
    except OSError:
        plt.style.use("seaborn-v0_8")

    cols  = macro.columns.tolist()
    titles = ["GDP Growth Proxy", "CPI (Inflation)", "Credit Spread Index", "VIX Proxy"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))
    for ax, col, title, color in zip(axes.flatten(), cols, titles, config.WEALTH_PALETTE):
        ax.plot(macro.index, macro[col], color=color, lw=1.5)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel(col)
    fig.suptitle("Macro Indicators — Synthetic Time Series", fontsize=14, fontweight="bold")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=config.FIGURE_DPI)
    return fig


# ── Runner (callable from notebook) ───────────────────────────────────────────

def run(save_data: bool = True, save_charts: bool = True):
    """Generate all synthetic data, save CSVs and charts."""
    charts_dir = pathlib.Path(__file__).parents[1] / "outputs" / "charts"
    data_dir   = pathlib.Path(__file__).parents[1] / "data"
    charts_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    print("Generating Private Equity data …")
    pe_nav = generate_private_equity()

    print("Generating Hedge Fund data …")
    hf_ret = generate_hedge_funds()

    print("Generating Real Assets data …")
    ra_nav = generate_real_assets()

    print("Generating Structured Credit data …")
    sc_ret = generate_structured_credit()

    print("Generating Macro Indicators …")
    macro  = generate_macro_indicators()

    print("Building master return dataset …")
    master = build_master_dataset(pe_nav, hf_ret, ra_nav, sc_ret)

    if save_data:
        master.to_csv(data_dir / "synthetic_assets.csv")
        macro.to_csv(data_dir / "macro_indicators.csv")
        pe_nav.to_csv(data_dir / "pe_nav.csv")
        ra_nav.to_csv(data_dir / "ra_nav.csv")
        print(f"  Saved CSVs to {data_dir}")

    print("Generating charts …")
    plot_return_distribution(master,
        save_path=charts_dir / "01_return_distribution.png" if save_charts else None)
    plot_correlation_heatmap(master,
        save_path=charts_dir / "02_correlation_heatmap.png" if save_charts else None)
    plot_nav_evolution(pe_nav, ra_nav,
        save_path=charts_dir / "03_nav_evolution.png" if save_charts else None)
    plot_macro_indicators(macro,
        save_path=charts_dir / "04_macro_indicators.png" if save_charts else None)
    if save_charts:
        print(f"  Saved charts to {charts_dir}")

    return {"master": master, "macro": macro, "pe_nav": pe_nav, "ra_nav": ra_nav,
            "hf_ret": hf_ret, "sc_ret": sc_ret}
