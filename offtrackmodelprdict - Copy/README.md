# ΑLPHA — Multi-Horizon Stock Return Predictor

A full-stack quantitative system predicting next 1d / 5d / 21d / 63d stock returns using
48 engineered factors across momentum, volatility, volume, market-relative, fundamental,
and technical categories.

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Start the backend

```bash
python app.py
```

Backend runs on **http://localhost:5000**

### 3. Open the dashboard

Open `index.html` in your browser (double-click or `open index.html`).

> The dashboard auto-detects the backend. If the backend isn't running,
> it falls back to **demo mode** with synthetic data so the UI is still explorable.

---

## Architecture

```
stock_predictor/
├── app.py          ← Flask API (data, features, models, predictions)
├── index.html      ← Single-page dashboard (HTML/CSS/JS + Chart.js)
├── requirements.txt
└── README.md
```

### Backend (`app.py`)

| Route | Description |
|---|---|
| `GET /api/status` | Model info, training status |
| `GET /api/universe` | 20-stock universe |
| `GET /api/predict/all` | Composite scores for all stocks |
| `GET /api/predict/<ticker>` | 4-horizon predictions for one stock |
| `GET /api/features/<ticker>` | All 48 factors, categorized |
| `GET /api/backtest/<ticker>` | 126-day walk-forward simulation |
| `GET /api/feature_importance` | Top factors per horizon |
| `GET /api/market_overview` | Sector-level aggregates |
| `GET /api/portfolio` | Long/short portfolio construction |

### Dashboard Pages

- **Dashboard** — heatmap, sector scores, long/short tiles, score distribution
- **Universe** — sortable/searchable table of all stocks with every signal
- **Predict** — per-stock horizon predictions, factor breakdown, feature importance
- **Backtest** — portfolio vs benchmark chart, drawdown profile, Sharpe/MDD
- **Factors** — complete documentation of all 48 factors with formulas

---

## Data Sources

| Mode | Description |
|---|---|
| **Demo (default)** | Synthetic GBM + jump-diffusion prices, realistic fundamentals |
| **Live** | Install `yfinance` and the system will use real OHLCV data automatically |
| **Production** | Swap `generate_synthetic_ohlcv` for Polygon/Refinitiv in `app.py` |

---

## Model Details

- **Algorithm:** LightGBM (if installed) → Ridge Regression fallback
- **Training:** Rolling 3-year window, walk-forward, weekly retraining
- **Features:** 48 factors (momentum, volatility, volume, beta, fundamentals, technicals)
- **Labels:** Forward returns at 1d, 5d, 21d, 63d horizons
- **Composite:** `0.05×pred_1d + 0.15×pred_5d + 0.35×pred_21d + 0.45×pred_63d`
- **Portfolio:** Top 20% long, bottom 20% short, equal-weighted, daily rebalance

---

## Extending the System

### Add live data
```python
# In app.py, replace generate_synthetic_ohlcv with:
import yfinance as yf
df = yf.download(ticker, period="2y")
df.columns = df.columns.droplevel(1)
df.rename(columns={"Open":"open","High":"high","Low":"low","Close":"close",
                   "Volume":"volume","Adj Close":"adjclose"}, inplace=True)
```

### Add analyst estimates
Add `est_rev_1m`, `earnings_surprise_last`, `dispersion` columns to `FEATURE_COLS`
and populate from I/B/E/S or Zacks API in `compute_features_for_stock`.

### Add options data
```python
import yfinance as yf
iv = yf.Ticker(ticker).options  # add implied_volatility, put_call_ratio
```
