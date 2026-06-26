"""
sentiment.py — Synthetic news corpus + TF-IDF + Logistic Regression sentiment pipeline.

Produces a monthly sentiment score in [-1, +1] per asset class (2018-2024).
Output: data/sentiment_scores.csv
"""

import numpy as np
import pandas as pd
import pathlib
import sys

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import config

RNG = np.random.default_rng(config.RANDOM_SEED + 100)

DATES = pd.date_range(config.START_DATE, config.END_DATE, freq=config.FREQ)

# ── Word banks ─────────────────────────────────────────────────────────────────

POSITIVE_WORDS = [
    "strong returns", "outperforms", "capital appreciation", "record distributions",
    "robust performance", "bullish outlook", "deal flow accelerating",
    "attractive valuation", "alpha generation", "value creation",
    "upside potential", "strong exit multiples", "positive momentum",
    "healthy pipeline", "above benchmark", "high conviction",
    "interest coverage improving", "spread compression", "credit upgrade",
    "solid NOI growth", "occupancy rising", "lease renewals strong",
    "dividend increase", "buyback program", "earnings beat",
    "low default rates", "covenant headroom", "refinancing successful",
]

NEGATIVE_WORDS = [
    "underperforms", "capital impairment", "missed distributions",
    "weak deal flow", "declining valuations", "bearish outlook",
    "covenant breach", "credit downgrade", "spread widening",
    "rising defaults", "redemption pressure", "liquidity concerns",
    "loss provisions", "occupancy declining", "rent concessions",
    "write-down", "margin compression", "negative carry",
    "fund wind-down", "regulatory scrutiny", "leverage constraints",
    "below benchmark", "credit watch negative", "distressed exposure",
    "default event", "restructuring risk", "earnings miss",
]

NEUTRAL_WORDS = [
    "steady performance", "in line with expectations",
    "portfolio rebalancing", "market neutral stance",
    "mixed signals", "monitoring closely",
    "asset repositioning", "moderate outlook",
]

ASSET_CLASS_CONTEXT = {
    "private_equity":    ["PE fund", "LBO", "buyout", "portfolio company",
                          "EBITDA", "leverage ratio", "sponsor"],
    "hedge_fund":        ["long-short", "macro strategy", "alpha", "beta",
                          "volatility", "delta hedging", "arbitrage"],
    "real_assets":       ["infrastructure", "real estate", "cap rate", "NOI",
                          "occupancy", "lease", "REIT", "development pipeline"],
    "structured_credit": ["CLO", "tranche", "credit spread", "default rate",
                          "AAA", "BBB", "mezzanine", "equity tranche", "CDX"],
}


def _generate_headline(asset_class: str, label: int, rng: np.random.Generator) -> str:
    """
    Compose a synthetic news headline.
    label: 1 = positive, 0 = negative, -1 = neutral → mapped to 1/0 for classifier.
    """
    context = rng.choice(ASSET_CLASS_CONTEXT[asset_class])
    if label == 1:
        sentiment_phrase = rng.choice(POSITIVE_WORDS)
    elif label == 0:
        sentiment_phrase = rng.choice(NEGATIVE_WORDS)
    else:
        sentiment_phrase = rng.choice(NEUTRAL_WORDS)

    templates = [
        f"{context}: {sentiment_phrase} reported in latest quarterly update",
        f"Investors note {sentiment_phrase} across {context} segment",
        f"Market commentary: {context} shows {sentiment_phrase}",
        f"Fund manager update — {context} sector exhibits {sentiment_phrase}",
        f"Analyst report flags {sentiment_phrase} in {context} space",
    ]
    return rng.choice(templates)


def generate_news_corpus(
    n_articles_per_period: int = 30,
    asset_classes: list | None = None,
) -> pd.DataFrame:
    """
    Generate a labeled synthetic news corpus for all asset classes across all periods.

    Returns a DataFrame with columns: [date, asset_class, headline, label]
    label: 1=positive, 0=negative (neutral mapped to either based on slight positivity bias).
    """
    if asset_classes is None:
        asset_classes = list(config.ASSET_CLASSES.keys())

    rows = []
    for date in DATES:
        for ac in asset_classes:
            for _ in range(n_articles_per_period):
                # 50% pos / 35% neg / 15% neutral (mapped to 1/0 for binary classifier)
                r = RNG.random()
                if r < 0.50:
                    raw_label = 1    # positive
                    bin_label = 1
                elif r < 0.85:
                    raw_label = 0    # negative
                    bin_label = 0
                else:
                    raw_label = -1   # neutral → soft positive
                    bin_label = 1
                headline = _generate_headline(ac, raw_label, RNG)
                rows.append({"date": date, "asset_class": ac,
                             "headline": headline, "label": bin_label})

    return pd.DataFrame(rows)


def train_sentiment_model(corpus: pd.DataFrame) -> Pipeline:
    """
    Train TF-IDF (bigrams, max 500 features) + Logistic Regression on the corpus.
    Prints classification report on 20% hold-out set.
    """
    X = corpus["headline"].values
    y = corpus["label"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=config.RANDOM_SEED, stratify=y
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=500,
            sublinear_tf=True,
        )),
        ("clf", LogisticRegression(
            max_iter=500,
            random_state=config.RANDOM_SEED,
            C=1.0,
        )),
    ])
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    print(f"\nSentiment Classifier — Hold-out Accuracy: {acc:.3f}")
    print(classification_report(y_test, y_pred,
                                 target_names=["Negative", "Positive"]))
    return model


def score_sentiment(
    corpus: pd.DataFrame,
    model: Pipeline,
) -> pd.DataFrame:
    """
    Compute a monthly sentiment score in [-1, +1] per asset class.

    Score = 2 * P(positive) - 1  averaged over articles in the period.
    Returns DataFrame: index=date, columns=asset_classes.
    """
    proba = model.predict_proba(corpus["headline"].values)[:, 1]   # P(positive)
    corpus = corpus.copy()
    corpus["score"] = 2 * proba - 1     # map [0,1] → [-1,+1]

    scores = (
        corpus.groupby(["date", "asset_class"])["score"]
        .mean()
        .unstack("asset_class")
    )
    scores.index.name = "date"
    scores.columns.name = None
    return scores


# ── Charting ───────────────────────────────────────────────────────────────────

def plot_sentiment_timeseries(
    scores: pd.DataFrame,
    save_path: pathlib.Path | None = None,
):
    import matplotlib.pyplot as plt
    import seaborn as sns

    try:
        plt.style.use(config.SEABORN_STYLE)
    except OSError:
        plt.style.use("seaborn-v0_8")

    fig, ax = plt.subplots(figsize=config.FIGURE_SIZE)
    for i, col in enumerate(scores.columns):
        ax.plot(scores.index, scores[col],
                label=col.replace("_", " ").title(),
                color=config.WEALTH_PALETTE[i % len(config.WEALTH_PALETTE)],
                lw=1.8)
    ax.axhline(0, color="black", lw=0.8, linestyle="--")
    ax.fill_between(scores.index, scores.mean(axis=1), 0,
                    alpha=0.12, color=config.WEALTH_PALETTE[0], label="Avg. Sentiment")
    ax.set_title("Monthly Sentiment Score by Asset Class", fontsize=14, fontweight="bold")
    ax.set_ylabel("Sentiment Score  [-1 Negative → +1 Positive]")
    ax.legend(fontsize=9, loc="lower right")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=config.FIGURE_DPI)
    return fig


def plot_sentiment_vs_returns(
    scores: pd.DataFrame,
    master: pd.DataFrame,
    save_path: pathlib.Path | None = None,
):
    import matplotlib.pyplot as plt
    import seaborn as sns

    try:
        plt.style.use(config.SEABORN_STYLE)
    except OSError:
        plt.style.use("seaborn-v0_8")

    prefix_map = {
        "private_equity":    "PE",
        "hedge_fund":        "HF",
        "real_assets":       "RA",
        "structured_credit": "SC",
    }
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, (ac, pfx) in zip(axes.flatten(), prefix_map.items()):
        if ac not in scores.columns:
            continue
        asset_cols = [c for c in master.columns if c.startswith(pfx)]
        avg_ret = master[asset_cols].mean(axis=1)
        common  = scores.index.intersection(avg_ret.index)
        ax.scatter(
            scores.loc[common, ac],
            avg_ret.loc[common],
            alpha=0.55,
            color=config.WEALTH_PALETTE[list(prefix_map).index(ac)],
            edgecolors="white", linewidths=0.4, s=40,
        )
        # regression line
        x = scores.loc[common, ac].values
        y = avg_ret.loc[common].values
        m, b = np.polyfit(x, y, 1)
        xl = np.linspace(x.min(), x.max(), 100)
        ax.plot(xl, m*xl + b, color="black", lw=1, linestyle="--")
        ax.set_title(ac.replace("_", " ").title(), fontsize=11, fontweight="bold")
        ax.set_xlabel("Sentiment Score")
        ax.set_ylabel("Avg. Monthly Return")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f"{y:.1%}"))

    fig.suptitle("Sentiment Score vs. Realized Returns", fontsize=14, fontweight="bold")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=config.FIGURE_DPI)
    return fig


# ── Runner ─────────────────────────────────────────────────────────────────────

def run(master: pd.DataFrame | None = None,
        save_data: bool = True, save_charts: bool = True):
    """Full sentiment pipeline — generate corpus, train model, score, save."""
    charts_dir = pathlib.Path(__file__).parents[1] / "outputs" / "charts"
    data_dir   = pathlib.Path(__file__).parents[1] / "data"
    charts_dir.mkdir(parents=True, exist_ok=True)

    if master is None and (data_dir / "synthetic_assets.csv").exists():
        master = pd.read_csv(data_dir / "synthetic_assets.csv",
                             index_col="date", parse_dates=True)

    print("Generating synthetic news corpus …")
    corpus = generate_news_corpus(n_articles_per_period=30)
    print(f"  Corpus size: {len(corpus):,} articles")

    print("Training sentiment classifier …")
    model = train_sentiment_model(corpus)

    print("Scoring sentiment by period and asset class …")
    scores = score_sentiment(corpus, model)

    if save_data:
        scores.to_csv(data_dir / "sentiment_scores.csv")
        print(f"  Saved sentiment_scores.csv to {data_dir}")

    print("Generating charts …")
    plot_sentiment_timeseries(
        scores,
        save_path=charts_dir / "05_sentiment_timeseries.png" if save_charts else None,
    )
    if master is not None:
        plot_sentiment_vs_returns(
            scores, master,
            save_path=charts_dir / "06_sentiment_vs_returns.png" if save_charts else None,
        )
    if save_charts:
        print(f"  Saved charts to {charts_dir}")

    return {"scores": scores, "corpus": corpus, "model": model}
