# Ishaara — إشارة 📈

An Egyptian stock market (EGX) movement classifier using XGBoost and technical analysis. Ishaara (Arabic for "signal") predicts price direction for EGX-listed stocks across three time horizons — daily, weekly, and monthly — and backtests each strategy with realistic capital management.

![Python](https://img.shields.io/badge/Python-3.9+-blue) ![XGBoost](https://img.shields.io/badge/XGBoost-ML-orange) ![SHAP](https://img.shields.io/badge/SHAP-Explainability-purple) ![License](https://img.shields.io/badge/license-MIT-green)

---

## What it does

Ishaara pulls 6 years of historical OHLCV data for 14 EGX 30 stocks via Yahoo Finance, engineers 21 technical indicators plus a USD/EGP macro feature, trains one XGBoost model per stock per horizon, and backtests the resulting trading signals against a buy-and-hold benchmark.

---

## Key findings

**USD/EGP exchange rate is the most important feature** — more predictive than any technical indicator for Egyptian stocks. This makes fundamental sense: EGX stocks are heavily influenced by currency moves, especially post-2022 devaluation.

**Monthly prediction horizon dominates:**

| Metric | v1 Daily | v2 Weekly | v3 Monthly |
|---|---|---|---|
| Win Rate | 46.4% | 53.4% | **57.0%** |
| Total Return | 92.8% | 104.3% | **105.0%** |
| Max Drawdown | -24.0% | -12.6% | **-8.0%** |
| Sharpe Ratio | 1.16 | 2.83 | **5.27** |
| Final Value (EGP) | 192,784 | 204,259 | **205,047** |

Starting capital: 100,000 EGP | Test period: Jan 2023 → Apr 2026

**vs Buy & Hold:** Passive buy & hold returned +265% in the same period — Ishaara underperforms raw returns in a strong bull market, which is expected for any active strategy. However Ishaara achieves superior risk-adjusted returns: Sharpe 5.27 vs estimated buy & hold ~1.2, with max drawdown of only -8% vs buy & hold ~-35%.

---

## Stock universe (EGX 30)

```
COMI.CA  CIB Bank              EAST.CA  Eastern Company
AMOC.CA  Alexandria Mineral    ETEL.CA  Telecom Egypt
ESRS.CA  Ezz Steel             TMGH.CA  Talaat Moustafa
SKPC.CA  Sidi Kerir Petrochem  PHDC.CA  Palm Hills
ABUK.CA  Abu Kir Fertilizers   ORWE.CA  Orascom Construction
JUFO.CA  Juhayna Food          HRHO.CA  Heliopolis Housing
EKHO.CA  Egyptian Kuwaiti      SWDY.CA  Suwady Electric
```

Plus `USDEGP=X` — USD/EGP exchange rate as a macro feature.

---

## Features engineered

| Category | Features |
|---|---|
| Trend | SMA(10,20,50), EMA(12,26) |
| Momentum | RSI(14), MACD, MACD Signal, MACD Histogram |
| Volatility | Bollinger Bands (upper, lower, mid, width, pct), ATR(14) |
| Volume | OBV, Volume SMA Ratio |
| Returns | 1-day, 5-day, 10-day price returns |
| Macro | USD/EGP daily return |

After SHAP analysis, 5 low-importance features were dropped for v2/v3:
`bb_mid`, `bb_upper`, `sma_50`, `macd_signal`, `sma_20`

---

## Project structure

```
ishaara/
├── data/
│   ├── raw/                      # Per-stock OHLCV CSVs from Yahoo Finance
│   └── processed/                # Features, predictions, models, charts
├── notebooks/
│   ├── 01_data.ipynb             # Data ingestion via yfinance
│   ├── 02_features.ipynb         # Technical indicator engineering
│   ├── 02b_eda.ipynb             # EDA — label dist, RSI, indicator check
│   ├── 03_model.ipynb            # XGBoost training + SHAP + v1/v2/v3
│   └── 04_backtest.ipynb         # Backtesting + benchmark comparison
├── docs/
│   └── technical_indicators.md   # Plain-language indicator guide
├── requirements.txt
└── README.md
```

---

## Pipeline

```
Yahoo Finance (yfinance)
        │
        │  14 EGX stocks + USDEGP=X
        │  2018-2026 daily OHLCV
        ▼
21 technical indicators
+ USD/EGP macro feature
        │
        │  Time-based split
        │  Train: 2018-2022
        │  Test:  2023-2026
        ▼
3 model versions
  v1 → predict next-day direction
  v2 → predict 5-day direction
  v3 → predict 20-day direction
        │
        │  SHAP explainability
        ▼
Backtest with capital management
vs Buy & Hold benchmark
```

---

## Model architecture

One XGBoost classifier per stock per version (14 stocks × 3 versions = 42 models).

```python
XGBClassifier(
    n_estimators=300,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=neg/pos,  # handles class imbalance
)
```

Time-based train/test split — never random shuffle on financial data.

---

## SHAP explainability

Global SHAP reveals feature importance across all predictions:

```
1. usdegp_return      ← most important — macro drives EGX
2. volume_sma_ratio   ← unusual volume signals moves
3. bb_lower           ← Bollinger Band position
4. ema_26             ← long-term trend
5. obv                ← volume-confirmed direction
```

Local SHAP explains individual predictions:

> "On September 16, 2024, Ishaara predicted AMOC.CA UP because:
> RSI=28 (deeply oversold), price near lower Bollinger Band,
> stock fell all week — classic mean reversion setup."

---

## Setup

**1. Clone the repo**
```bash
git clone https://github.com/yourusername/ishaara.git
cd ishaara
```

**2. Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate   # Mac/Linux
venv\Scripts\activate      # Windows
```

**3. Install dependencies**
```bash
pip install -r requirements.txt
```

---

## Usage

**Run the full pipeline (first time):**
```
notebooks/01_data.ipynb       # ~2 min — pulls data from Yahoo Finance
notebooks/02_features.ipynb   # ~1 min — engineers all indicators
notebooks/02b_eda.ipynb       # ~1 min — generates EDA charts
notebooks/03_model.ipynb      # ~5 min — trains all 42 models
notebooks/04_backtest.ipynb   # ~3 min — runs backtests
```

All outputs saved to `data/processed/`.

---

## Honest limitations

- **Next-day prediction is hard** — 51-54% accuracy is realistic with public data. Professional quant funds with satellite and alternative data rarely exceed 58%.
- **Bull market underperformance** — any active strategy that moves in/out of positions will miss sustained rallies. Ishaara is a risk management tool, not a bull market maximizer.
- **No transaction costs** — real trading on EGX incurs brokerage fees (~0.15-0.35%) which would reduce returns, especially for v1 Daily with 2,666 trades.
- **Regime sensitivity** — models trained on 2018-2022 data face a regime shift in 2023+ (post-devaluation recovery). Walk-forward retraining would improve generalization.

---

## Potential improvements

- Arabic news sentiment as a feature (high impact)
- Oil and gold price features for commodity stocks
- Walk-forward retraining every 3 months
- Ensemble of XGBoost + LightGBM
- Sector index features (EGX banking, real estate indices)

---

## Tech stack

| Tool | Purpose |
|---|---|
| `yfinance` | Historical OHLCV data from Yahoo Finance |
| `pandas` | Data manipulation and feature engineering |
| `numpy` | Mathematical computations |
| `xgboost` | Gradient boosted tree classifier |
| `shap` | Model explainability |
| `scikit-learn` | Metrics and evaluation |
| `matplotlib` / `seaborn` | Static visualizations |
| `plotly` | Interactive charts |

---

## License

MIT — free to use, modify, and distribute.

---

Built by [Adham](https://github.com/adhamkhaled787) — Computer Engineering student at Alexandria University.
