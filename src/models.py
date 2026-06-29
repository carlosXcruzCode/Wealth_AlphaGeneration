"""
models.py — Ensemble ML models for alpha signal detection.

Trains:
  - Random Forest
  - XGBoost
  - LightGBM

on the feature matrix (forward 3-month return quartile classification).
Uses a simple temporal 70/30 train/test split (no look-ahead bias).

Produces:
  - models/rf_model.pkl, xgb_model.pkl, lgbm_model.pkl
  - data/alpha_scores.csv   (composite ensemble score per asset per period)
  - outputs/charts/09-12_*.png
"""

import numpy as np
import pandas as pd
import pathlib
import sys
import joblib
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="lightgbm")
warnings.filterwarnings("ignore", category=UserWarning, module="xgboost")

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, confusion_matrix,
    roc_auc_score, roc_curve
)
from sklearn.preprocessing import label_binarize

import xgboost as xgb
import lightgbm as lgb

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import config

MODELS_DIR = pathlib.Path(__file__).parents[1] / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


# ── Feature / target extraction ────────────────────────────────────────────────

def _get_XY(fm: pd.DataFrame):
    """
    Returns X (feature matrix), y (target), dates, assets from the flat feature matrix.
    Drops non-numeric and metadata columns.
    """
    drop_cols = {"date", "asset", "asset_class", "target", "target_raw"}
    feat_cols = [c for c in fm.columns
                 if c not in drop_cols and fm[c].dtype in (np.float64, np.int64, float, int)]
    X = fm[feat_cols].copy()
    y = fm["target"].values
    dates  = fm["date"].values
    assets = fm["asset"].values
    return X, y, dates, assets, feat_cols


def temporal_split(fm: pd.DataFrame, train_ratio: float = config.TRAIN_RATIO):
    """
    Temporal 70/30 train/test split on the sorted date index.
    Returns (train_fm, test_fm).
    """
    sorted_dates = sorted(fm["date"].unique())
    split_idx    = int(len(sorted_dates) * train_ratio)
    split_date   = sorted_dates[split_idx]
    train = fm[fm["date"] < split_date].copy()
    test  = fm[fm["date"] >= split_date].copy()
    print(f"  Train: {train['date'].min().date()} → {train['date'].max().date()} "
          f"({len(train):,} rows)")
    print(f"  Test : {test['date'].min().date()} → {test['date'].max().date()} "
          f"({len(test):,} rows)")
    return train, test


# ── Model training ─────────────────────────────────────────────────────────────

def train_random_forest(X_train, y_train) -> RandomForestClassifier:
    model = RandomForestClassifier(**config.RF_PARAMS)
    model.fit(X_train, y_train)
    return model


def train_xgboost(X_train, y_train) -> xgb.XGBClassifier:
    n_classes = len(np.unique(y_train))
    model = xgb.XGBClassifier(
        num_class=n_classes,
        objective="multi:softprob",
        **config.XGB_PARAMS,
    )
    model.fit(X_train, y_train)
    return model


def train_lightgbm(X_train, y_train) -> lgb.LGBMClassifier:
    model = lgb.LGBMClassifier(**config.LGBM_PARAMS)
    model.fit(X_train, y_train)
    return model


# ── Ensemble prediction ────────────────────────────────────────────────────────

def ensemble_predict_proba(X, models: dict) -> np.ndarray:
    """
    Soft-voting: average class probabilities across all models.
    Returns probability matrix (n_samples × n_classes).
    """
    probas = []
    for name, model in models.items():
        p = model.predict_proba(X)
        probas.append(p)
    return np.mean(probas, axis=0)


def compute_alpha_score(proba: np.ndarray) -> np.ndarray:
    """
    Convert class probabilities → normalized alpha score in [0, 1].
    Uses expected quartile = sum(class_i * P(class_i)).
    """
    n_classes = proba.shape[1]
    weights   = np.arange(n_classes) / (n_classes - 1)   # 0, 1/3, 2/3, 1
    return proba @ weights


# ── Evaluation helpers ─────────────────────────────────────────────────────────

def evaluate_model(name: str, model, X_test, y_test) -> dict:
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)
    acc  = accuracy_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred, average="macro", zero_division=0)
    y_bin = label_binarize(y_test, classes=sorted(np.unique(y_test)))
    try:
        auc = roc_auc_score(y_bin, y_proba, multi_class="ovr", average="macro")
    except Exception:
        auc = float("nan")
    print(f"  {name:<20} Acc={acc:.3f}  F1(macro)={f1:.3f}  AUC(macro)={auc:.3f}")
    return {"name": name, "model": model, "acc": acc, "f1": f1, "auc": auc,
            "y_pred": y_pred, "y_proba": y_proba}


# ── Charting ───────────────────────────────────────────────────────────────────

def plot_confusion_matrices(
    results: list, y_test, save_path: pathlib.Path | None = None
):
    import matplotlib.pyplot as plt
    import seaborn as sns

    try:
        plt.style.use(config.SEABORN_STYLE)
    except OSError:
        plt.style.use("seaborn-v0_8")

    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5))
    if n == 1:
        axes = [axes]
    labels = [f"Q{i+1}" for i in range(4)]
    for ax, res in zip(axes, results):
        cm = confusion_matrix(y_test, res["y_pred"])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=labels, yticklabels=labels, ax=ax)
        ax.set_title(f"{res['name']}\nAcc={res['acc']:.3f}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    fig.suptitle("Confusion Matrices — Ensemble Models", fontsize=13, fontweight="bold")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=config.FIGURE_DPI)
    return fig


def plot_feature_importance(
    results: list, feat_cols: list, top_n: int = 15,
    save_path: pathlib.Path | None = None
):
    import matplotlib.pyplot as plt

    try:
        plt.style.use(config.SEABORN_STYLE)
    except OSError:
        plt.style.use("seaborn-v0_8")

    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(6 * n, 7))
    if n == 1:
        axes = [axes]
    for ax, res in zip(axes, results):
        model = res["model"]
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
        else:
            continue
        idx = np.argsort(importances)[-top_n:]
        ax.barh(range(top_n), importances[idx],
                color=config.WEALTH_PALETTE[results.index(res) % len(config.WEALTH_PALETTE)])
        ax.set_yticks(range(top_n))
        ax.set_yticklabels([feat_cols[i] for i in idx], fontsize=8)
        ax.set_title(f"{res['name']} — Top {top_n} Features", fontsize=11, fontweight="bold")
        ax.set_xlabel("Importance")
    fig.suptitle("Feature Importance by Model", fontsize=13, fontweight="bold")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=config.FIGURE_DPI)
    return fig


def plot_roc_curves(
    results: list, y_test, save_path: pathlib.Path | None = None
):
    import matplotlib.pyplot as plt

    try:
        plt.style.use(config.SEABORN_STYLE)
    except OSError:
        plt.style.use("seaborn-v0_8")

    classes = sorted(np.unique(y_test))
    n_cls   = len(classes)
    fig, axes = plt.subplots(1, len(results), figsize=(6 * len(results), 5))
    if len(results) == 1:
        axes = [axes]
    y_bin = label_binarize(y_test, classes=classes)

    for ax, res in zip(axes, results):
        for i, cls in enumerate(classes):
            fpr, tpr, _ = roc_curve(y_bin[:, i], res["y_proba"][:, i])
            ax.plot(fpr, tpr, lw=1.5,
                    color=config.WEALTH_PALETTE[i % len(config.WEALTH_PALETTE)],
                    label=f"Q{cls+1}")
        ax.plot([0, 1], [0, 1], "k--", lw=0.8)
        ax.set_title(f"{res['name']}\nROC Curves (OvR)", fontsize=11, fontweight="bold")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.legend(fontsize=8)
    fig.suptitle("ROC Curves — Ensemble Models", fontsize=13, fontweight="bold")
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=config.FIGURE_DPI)
    return fig


def plot_model_comparison(
    results: list, save_path: pathlib.Path | None = None
):
    import matplotlib.pyplot as plt
    import numpy as np

    try:
        plt.style.use(config.SEABORN_STYLE)
    except OSError:
        plt.style.use("seaborn-v0_8")

    names   = [r["name"] for r in results]
    metrics = {"Accuracy": [r["acc"] for r in results],
               "F1 (macro)": [r["f1"] for r in results],
               "AUC (macro)": [r["auc"] for r in results]}

    x     = np.arange(len(names))
    width = 0.25
    fig, ax = plt.subplots(figsize=(10, 5))
    for k, (metric, vals) in enumerate(metrics.items()):
        bars = ax.bar(x + k * width, vals, width,
                      label=metric,
                      color=config.WEALTH_PALETTE[k],
                      edgecolor="white")
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x + width)
    ax.set_xticklabels(names, fontsize=10)
    ax.set_ylim(0, 1.1)
    ax.set_title("Model Comparison — Accuracy / F1 / AUC", fontsize=13, fontweight="bold")
    ax.set_ylabel("Score")
    ax.legend(fontsize=9)
    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=config.FIGURE_DPI)
    return fig


# ── Runner ─────────────────────────────────────────────────────────────────────

def run(save_models: bool = True, save_data: bool = True, save_charts: bool = True):
    charts_dir = pathlib.Path(__file__).parents[1] / "outputs" / "charts"
    data_dir   = pathlib.Path(__file__).parents[1] / "data"
    charts_dir.mkdir(parents=True, exist_ok=True)

    print("Loading feature matrix …")
    feat_path = data_dir / "feature_matrix.csv"
    if not feat_path.exists():
        raise FileNotFoundError(
            f"feature_matrix.csv not found at {feat_path}. "
            "Run notebooks 01–04 first to generate the feature matrix."
        )
    fm = pd.read_csv(feat_path, parse_dates=["date"])
    fm = fm.dropna(subset=["target"])
    fm["target"] = fm["target"].astype(int)

    print("Splitting data (70/30 temporal) …")
    train_fm, test_fm = temporal_split(fm)

    X_train, y_train, _, _, feat_cols = _get_XY(train_fm)
    X_test,  y_test,  dates_test, assets_test, _ = _get_XY(test_fm)

    # Replace ±inf with NaN, then fill all NaNs with the train-set column median.
    X_train = X_train.replace([np.inf, -np.inf], np.nan)
    X_test  = X_test.replace([np.inf, -np.inf], np.nan)
    train_median = X_train.median()
    X_train = X_train.fillna(train_median)
    X_test  = X_test.fillna(train_median)

    print("Training Random Forest …")
    rf = train_random_forest(X_train, y_train)

    print("Training XGBoost …")
    xgb_m = train_xgboost(X_train, y_train)

    print("Training LightGBM …")
    lgbm  = train_lightgbm(X_train, y_train)

    models = {"Random Forest": rf, "XGBoost": xgb_m, "LightGBM": lgbm}

    if save_models:
        joblib.dump(rf,    MODELS_DIR / "rf_model.pkl")
        joblib.dump(xgb_m, MODELS_DIR / "xgb_model.pkl")
        joblib.dump(lgbm,  MODELS_DIR / "lgbm_model.pkl")
        print(f"  Models saved to {MODELS_DIR}")

    print("\nEvaluating models on test set …")
    results = [evaluate_model(name, m, X_test, y_test)
               for name, m in models.items()]

    # Compute ensemble alpha scores on the full dataset
    X_all, _, dates_all, assets_all, _ = _get_XY(fm)
    X_all = X_all.fillna(train_median)
    proba_all = ensemble_predict_proba(X_all, models)
    scores_all = compute_alpha_score(proba_all)

    alpha_df = pd.DataFrame({
        "date":       dates_all,
        "asset":      assets_all,
        "alpha_score": scores_all,
    })
    _PREFIX_MAP = {
        "PE": "private_equity", "HF": "hedge_fund",
        "RA": "real_assets",    "SC": "structured_credit",
    }
    alpha_df["asset_class"] = alpha_df["asset"].str[:2].map(_PREFIX_MAP)
    unknown = alpha_df.loc[alpha_df["asset_class"].isna(), "asset"].unique()
    if len(unknown):
        raise ValueError(f"Unknown asset prefix(es) in alpha_df: {unknown.tolist()}")

    if save_data:
        alpha_df.to_csv(data_dir / "alpha_scores.csv", index=False)
        print(f"  Saved alpha_scores.csv  (rows={len(alpha_df):,})")

    print("\nGenerating charts …")
    plot_confusion_matrices(
        results, y_test,
        save_path=charts_dir / "09_confusion_matrices.png" if save_charts else None,
    )
    plot_feature_importance(
        results, feat_cols,
        save_path=charts_dir / "10_feature_importance.png" if save_charts else None,
    )
    plot_roc_curves(
        results, y_test,
        save_path=charts_dir / "11_roc_curves.png" if save_charts else None,
    )
    plot_model_comparison(
        results,
        save_path=charts_dir / "12_model_comparison.png" if save_charts else None,
    )
    if save_charts:
        print(f"  Saved charts to {charts_dir}")

    return {
        "models":       models,
        "results":      results,
        "feat_cols":    feat_cols,
        "alpha_df":     alpha_df,
        "train_fm":     train_fm,
        "test_fm":      test_fm,
        "X_train":      X_train,
        "X_test":       X_test,
        "y_test":       y_test,
        "train_median": train_median,   # use this to impute future data consistently
    }
