# Alpha Generation — Wealth Management (Experimental Framework)

A self-contained Python algorithmic simulation project for **alpha generation** in the wealth management industry, focused on **alternative assets**.

## Project Scope

| Pillar | Approach |
|---|---|
| Synthetic Data | Stochastic processes (GBM, J-curve, AR) for PE · Hedge Funds · Real Assets · Structured Credit |
| Sentiment Analysis | Synthetic news corpus → TF-IDF + Logistic Regression → monthly score per asset class |
| Non-linear Patterns | Ensemble models: Random Forest + XGBoost + LightGBM with financial feature engineering |
| Alpha Scoring | Composite score: 60 % ML + 25 % sentiment + 15 % risk-adjusted return |
| Portfolio | Top-5 opportunities per period, inverse-volatility weighting, max 40 % per asset class |

## Directory Structure

```
Wealth_AlphaGeneration/
├── src/
│   ├── config.py              # Global constants, seeds, palette
│   ├── data_generation.py     # Synthetic asset data generators
│   ├── sentiment.py           # NLP sentiment pipeline
│   ├── features.py            # Feature engineering
│   ├── models.py              # ML ensemble models
│   ├── portfolio.py           # Alpha ranking & portfolio construction
│   └── reporting.py           # Summary report chart
├── data/                      # Generated CSV files
├── models/                    # Serialized .pkl model files
├── outputs/
│   └── charts/                # All .png visualizations
├── notebooks/
│   ├── 01_scaffolding.ipynb
│   ├── 02_data_generation.ipynb
│   ├── 03_sentiment.ipynb
│   ├── 04_feature_engineering.ipynb
│   ├── 05_models.ipynb
│   ├── 06_portfolio.ipynb
│   └── 07_summary_report.ipynb
├── requirements.txt
└── README.md
```

## Asset Universe

| Class | Count | IDs |
|---|---|---|
| Private Equity | 5 | PE_01 … PE_05 |
| Hedge Funds | 8 | HF_01 … HF_08 |
| Real Assets | 6 | RA_01 … RA_06 |
| Structured Credit | 4 | SC_01 … SC_04 |

## Setup

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate        # Windows
# source .venv/bin/activate   # Linux / macOS

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch Jupyter
jupyter notebook
```

## Execution Order

Run the notebooks in order — each sub-task depends on the outputs of the previous one:

1. `01_scaffolding.ipynb` — environment validation
2. `02_data_generation.ipynb` — generate all synthetic CSVs
3. `03_sentiment.ipynb` — build and score the sentiment pipeline
4. `04_feature_engineering.ipynb` — construct the ML feature matrix
5. `05_models.ipynb` — train RF + XGB + LGBM, produce alpha scores
6. `06_portfolio.ipynb` — rank opportunities and build the portfolio
7. `07_summary_report.ipynb` — executive summary figure

## Non-Goals

- Real market data ingestion (no Bloomberg / Reuters API calls)
- Live trading or order execution
- Deep learning / neural network models
- Interactive dashboards (Plotly / Dash)
