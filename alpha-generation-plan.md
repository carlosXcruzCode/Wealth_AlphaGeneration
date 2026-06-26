# Alpha Generation — Wealth Management Algorithmic Project Plan

## Top-Level Overview

Build a fully self-contained Python algorithmic simulation project focused on **Alpha Generation** for the wealth management industry, with emphasis on **alternative assets** (private equity, hedge funds, real assets, structured credit).

The project produces three types of artifacts:
- **Synthetic data** — realistic alternative asset datasets (returns, NAV, deal flows, macro indicators)
- **Python code** — modular pipeline covering data generation, feature engineering, sentiment simulation, ML ensemble modeling, and portfolio scoring
- **Charts** — static Matplotlib/Seaborn visualizations covering all pipeline stages
- **Notebooks** — one Jupyter notebook per sub-task for interactive exploration

### Confirmed Design Decisions

| Decision | Choice |
|---|---|
| **Asset Universe** | 5 PE funds · 8 Hedge Funds · 6 Real Assets · 4 Structured Credit tranches |
| **Synthetic Data** | Stochastic processes (GBM, Heston, correlated random walks) per asset class |
| **Sentiment Analysis** | Synthetic news corpus + TF-IDF + Logistic Regression, aggregated per asset class |
| **ML Models** | Random Forest + XGBoost + LightGBM with financial feature engineering |
| **Validation** | Simple temporal train/test split — 70% train / 30% test (no look-ahead) |
| **Alpha Score Weights** | 60% ML ensemble + 25% sentiment + 15% risk-adjusted return |
| **Portfolio Construction** | Top-5 per period, inverse-volatility weighting, max 40% per asset class |
| **Execution** | One Jupyter notebook per sub-task (notebooks/ folder) |
| **Visualization** | ~15 static Matplotlib/Seaborn charts + 1 summary 2×3 multi-panel figure |

### Non-Goals
- Real market data ingestion (no API calls to Bloomberg, Reuters, etc.)
- Live trading or order execution
- Deep learning / neural network models
- Interactive dashboards (Plotly/Dash)
- Single main.py pipeline runner (replaced by notebooks)

---

## Sub-Task 1 — Project Scaffolding & Dependencies

### Intent
Establish the project directory structure, dependency manifest, and configuration so all subsequent sub-tasks have a consistent foundation to build on.

### Expected Outcomes
- `requirements.txt` with all required libraries pinned
- `config.py` with global constants (random seed, date range, asset universe, simulation parameters)
- Folder structure: `data/`, `models/`, `outputs/charts/`, `notebooks/`
- `README.md` with project overview

### Todo List
1. Create top-level directory structure: `src/`, `data/`, `models/`, `outputs/charts/`, `notebooks/`
2. Write `requirements.txt` — include: `numpy`, `pandas`, `scikit-learn`, `xgboost`, `lightgbm`, `matplotlib`, `seaborn`, `scipy`, `faker`, `jupyter`, `notebook`
3. Write `src/config.py` — global seed, simulation date range (2018–2024), asset class universe definition (5 PE / 8 HF / 6 RA / 4 SC), hyperparameter defaults for all three ML models, alpha score weights (0.60 / 0.25 / 0.15), Seaborn theme and color palette
4. Write `README.md` summarising project goals, structure, and how to launch each notebook

### Relevant Context
- Greenfield project — no existing code
- Python standard project layout conventions

### Status
[ ] pending

---

## Sub-Task 2 — Synthetic Alternative Asset Data Generation

### Intent
Generate realistic synthetic financial data for four alternative asset classes: Private Equity, Hedge Funds, Real Assets, and Structured Credit. This data forms the ground truth for all downstream modeling.

### Expected Outcomes
- `src/data_generation.py` — functions generating NAV series, returns, deal-flow events, macro indicators
- `data/synthetic_assets.csv` — main dataset (monthly observations, 2018–2024)
- `data/macro_indicators.csv` — GDP growth, inflation, credit spreads, VIX proxy
- Charts: return distribution per asset class, correlation heatmap, NAV evolution over time

### Todo List
1. Implement `generate_private_equity(n_funds=5, periods)` — J-curve NAV pattern using logistic growth + noise; quarterly cash flow events (capital calls, distributions)
2. Implement `generate_hedge_funds(n_funds=8, periods)` — correlated GBM returns with regime switching (bull/bear); Sharpe ratio targeting
3. Implement `generate_real_assets(n_assets=6, periods)` — real estate and infrastructure NAV with autocorrelation + inflation linkage
4. Implement `generate_structured_credit(n_tranches=4, periods)` — tranche-level returns with credit spread simulation and default event injection
5. Implement `generate_macro_indicators(periods)` — GDP proxy, CPI, credit spread index, VIX proxy using AR(1) processes
6. Merge all into a single `synthetic_assets.csv` with consistent date index and asset-class labels
7. Create `notebooks/02_data_generation.ipynb` — load and run data generation, display all charts inline
8. Generate and save charts to `outputs/charts/`: (a) return distribution boxplot by asset class, (b) rolling correlation heatmap, (c) NAV evolution line chart, (d) macro indicators time series

### Relevant Context
- `src/config.py` — seed and date range
- Use `numpy.random` with fixed seed for reproducibility
- J-curve is characteristic of PE: negative early returns, positive compounding later

### Status
[ ] pending

---

## Sub-Task 3 — Sentiment Analysis Pipeline

### Intent
Simulate a news feed corpus for each asset class and build a TF-IDF + Logistic Regression sentiment scoring pipeline that produces a monthly sentiment score per asset class, aggregated as a feature for alpha modeling.

### Expected Outcomes
- `src/sentiment.py` — corpus generator + TF-IDF vectorizer + logistic regression classifier
- `data/sentiment_scores.csv` — monthly sentiment score per asset class (2018–2024)
- Charts: sentiment score time series per asset class, word cloud of positive/negative lexicon (optional), sentiment vs. return scatter

### Todo List
1. Build `generate_news_corpus(n_articles, asset_class, period)` — uses a predefined positive/negative financial word bank (no external API) to produce labeled synthetic headlines using `Faker` + template strings
2. Train `SentimentClassifier` — TF-IDF (max 500 features, bigrams) + Logistic Regression; train on 80% of synthetic corpus, evaluate on 20%
3. Implement `score_sentiment(corpus, model)` — returns a score in [-1, +1] per period per asset class
4. Aggregate monthly sentiment scores for all asset classes → `data/sentiment_scores.csv`
5. Create `notebooks/03_sentiment.ipynb` — run full sentiment pipeline, show classifier metrics and charts inline
6. Generate charts to `outputs/charts/`: (a) sentiment score line chart by asset class over time, (b) scatter plot of sentiment score vs. realized returns

### Relevant Context
- `src/config.py` — asset class universe, date range
- `data/synthetic_assets.csv` — needed for scatter plot in step 5
- Sentiment labels (positive/negative) derived from synthetic returns direction to maintain internal consistency

### Status
[ ] pending

---

## Sub-Task 4 — Feature Engineering

### Intent
Construct the full feature matrix used for ML model training by combining asset return features, technical/statistical indicators, macro variables, and the sentiment scores from Sub-Task 3.

### Expected Outcomes
- `src/features.py` — feature construction functions
- `data/feature_matrix.csv` — final ML-ready feature matrix with target variable (forward 3-month return quartile)
- Charts: feature correlation heatmap, feature importance preview (variance-based)

### Todo List
1. Implement return-based features: rolling 3/6/12-month return, rolling volatility, max drawdown, Sharpe ratio proxy, Calmar ratio proxy
2. Implement statistical features: skewness, kurtosis, autocorrelation lag-1, Hurst exponent approximation
3. Implement macro interaction features: asset return vs. GDP growth spread, credit spread sensitivity, inflation beta
4. Join sentiment scores from `data/sentiment_scores.csv` as features
5. Define target variable: forward 3-month return quartile (Q1–Q4) as classification label
6. Export `data/feature_matrix.csv` with no NaN rows (drop warm-up period of first 12 months)
7. Create `notebooks/04_feature_engineering.ipynb` — build and inspect full feature matrix inline
8. Generate charts to `outputs/charts/`: (a) feature correlation heatmap, (b) target class distribution bar chart

### Relevant Context
- `data/synthetic_assets.csv` and `data/macro_indicators.csv` — source data
- `data/sentiment_scores.csv` — sentiment features
- Warm-up period: first 12 months should be dropped due to rolling window calculations

### Status
[ ] pending

---

## Sub-Task 5 — Ensemble ML Models for Alpha Signal Detection

### Intent
Train three ensemble models (Random Forest, XGBoost, LightGBM) on the feature matrix to classify investment opportunities into alpha quartiles. Combine predictions into a composite alpha score.

### Expected Outcomes
- `src/models.py` — training, evaluation, and ensemble scoring functions
- `models/rf_model.pkl`, `models/xgb_model.pkl`, `models/lgbm_model.pkl` — serialized models
- `data/alpha_scores.csv` — composite alpha score per asset per period
- Charts: (a) confusion matrix per model, (b) feature importance (top 15 features) per model, (c) ROC curves (one-vs-rest), (d) model comparison bar chart (accuracy, F1)

### Todo List
1. Implement `train_random_forest(X_train, y_train)` — with hyperparameter defaults from `config.py`; serialize to `models/`
2. Implement `train_xgboost(X_train, y_train)` — with `eval_metric='mlogloss'`; serialize to `models/`
3. Implement `train_lightgbm(X_train, y_train)` — with `verbose=-1`; serialize to `models/`
4. Implement `ensemble_predict(X, models)` — soft-voting probability average across three models → normalized alpha score [0, 1]
5. Temporal train/test split: first 70% of periods for training, last 30% for testing (no look-ahead bias)
6. Export `data/alpha_scores.csv` with asset, period, and composite alpha score
7. Create `notebooks/05_models.ipynb` — train all models, display metrics and charts inline
8. Generate all charts to `outputs/charts/`: confusion matrix per model, feature importance (top 15), ROC curves, model comparison bar chart

### Relevant Context
- `data/feature_matrix.csv` — model input
- `src/config.py` — hyperparameters for each model
- Walk-forward split is critical to avoid look-ahead bias in financial modeling

### Status
[ ] pending

---

## Sub-Task 6 — Alpha Opportunity Identification & Portfolio Scoring

### Intent
Combine the composite alpha score, sentiment signals, and risk metrics to build a ranked list of investment opportunities and a simulated portfolio allocation, representing the core output of the wealth management system.

### Expected Outcomes
- `src/portfolio.py` — opportunity ranking and portfolio construction functions
- `data/opportunity_ranking.csv` — ranked investment opportunities with scores and metadata
- `data/portfolio_weights.csv` — simulated portfolio allocation weights over time
- Charts: (a) alpha score ranking heatmap (assets × periods), (b) portfolio weights stacked area chart over time, (c) simulated portfolio cumulative return vs. equal-weight benchmark, (d) alpha decay chart (signal half-life)

### Todo List
1. Implement `rank_opportunities(alpha_scores, sentiment_scores, risk_metrics)` — weighted composite score: 60% alpha ML + 25% sentiment + 15% risk-adjusted return; output ranked DataFrame
2. Implement `construct_portfolio(ranked_opportunities, top_n=5)` — select top-N opportunities per period, apply inverse-volatility weighting, enforce max 40% per asset class
3. Simulate portfolio returns using synthetic asset returns and portfolio weights
4. Compute benchmark: equal-weight portfolio across all assets
5. Export `data/opportunity_ranking.csv` and `data/portfolio_weights.csv`
6. Create `notebooks/06_portfolio.ipynb` — run full portfolio pipeline and display all charts inline
7. Generate all charts to `outputs/charts/`: alpha score ranking heatmap, portfolio weights stacked area, cumulative return vs. benchmark, alpha decay chart

### Relevant Context
- `data/alpha_scores.csv` — from Sub-Task 5
- `data/sentiment_scores.csv` — from Sub-Task 3
- `data/feature_matrix.csv` — volatility/risk metrics
- `data/synthetic_assets.csv` — returns for portfolio simulation

### Status
[ ] pending

---

## Sub-Task 7 — Summary Report Notebook & Final Visualizations

### Intent
Produce a final summary notebook and a consolidated multi-panel visualization figure that brings together the key results from all pipeline stages, suitable for executive review.

### Expected Outcomes
- `notebooks/07_summary_report.ipynb` — final notebook loading all outputs and rendering the summary figure inline
- `outputs/summary_report.png` — a 2×3 multi-panel figure with the most important charts from all sub-tasks
- All individual charts from Sub-Tasks 2–6 consistently styled in `outputs/charts/`

### Todo List
1. Implement `src/reporting.py` — `generate_summary_report()` function: composes a 2×3 matplotlib figure with panels: NAV evolution, sentiment scores over time, feature importance (top model), alpha scores heatmap, portfolio weights area chart, cumulative return vs. benchmark
2. Apply consistent Seaborn theme (`seaborn-v0_8-darkgrid`) and `wealth_palette` color palette (defined in `config.py`) across all panels
3. Create `notebooks/07_summary_report.ipynb` — import all data CSVs, call `generate_summary_report()`, display and save `outputs/summary_report.png`
4. Verify all `outputs/charts/*.png` files exist with descriptive filenames (one assertion cell in the notebook)
5. Add a markdown summary cell in the notebook reporting: assets simulated, model accuracies, top-3 ranked opportunities, portfolio annualized return vs. benchmark

### Relevant Context
- All `data/*.csv` files from Sub-Tasks 2–6 must exist before running this notebook
- `src/config.py` — wealth_palette and rcParams definitions used here
- This notebook is the deliverable for executive presentation

### Status
[ ] pending
