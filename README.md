# EURUSD H1 → RL-ready feature + bracket-trading pipeline

This project is adapted for EURUSD 1-hour candlestick data such as:

```csv
Gmt time,Open,High,Low,Close,Volume
01.07.2020 00:00:00.000,1.12336,1.12336,1.12275,1.12306,4148.0298
```

It gives you a complete research pipeline:

1. Load and validate raw H1 data (or any OHLCV timeframe).
2. Parse GMT timestamps safely.
3. Build causal stationary features normalized by ATR/price.
4. Visualize candles, indicators, volatility, sessions, feature correlations, trades, equity, and drawdown.
5. Tune a simple trend-following baseline on train/validation splits while keeping the test split sealed.
6. Train PPO with a `MultiDiscrete([direction, SL bucket, TP/R bucket])` action space.
7. Validate with **walk-forward** cross-validation (rolling out-of-sample windows) rather than a single train/val split.
8. Reveal the test split only once via `final_holdout_eval.py` after the model is frozen.

## Data setup

Place your training and test CSV files in `data/`:

```text
data/EURUSD_Candlestick_1_Hour_BID_01.07.2020-15.07.2023.csv   # primary training (~3 years)
data/test_EURUSD_Candlestick_1_Hour_BID_20.02.2023-22.02.2025.csv  # holdout test (~2 years)
```

## Quick start

```bash
pip install -r requirements.txt
```

### 1. Run the pre-test pipeline (baseline search + validation charts)

```bash
python run_pipeline.py
```

This keeps the test split sealed and writes validation-only artifacts.

### 2. Train PPO with sliding walk-forward validation

```bash
python train_ppo.py
```

Trains one model per fold, selects the best checkpoint by a consistency score, then promotes the final fold to `models/best_model/` if the walk-forward gate passes.

By default, the sliding-window scheme simulates retraining every 6 months.

### 3. One-time holdout evaluation

```bash
python final_holdout_eval.py
```

Loads the production model, evaluates it on the **separate holdout CSV** (`test_EURUSD...`), and writes reports to `outputs/final_holdout/`.

## Important defaults

- `SOURCE_TZ = UTC` — timestamps are treated as GMT.
- `DECISION_TIMEFRAME = 1H` — no downsampling; features are computed on the raw H1 bars.
- `EXECUTION_TIMEFRAME = 1H` — the bracket environment simulates TP/SL using the same H1 bars.
- Features are causal and mostly stationary: ATR-normalized distances, ratios, session flags, candle shape ratios.
- The observation set is **25 features**. Four redundant ones were dropped in the 2026-06-02 collinearity audit.
- Position size is fixed-fractional risk-based; the RL agent controls direction and bracket shape, not size.
- `run_pipeline.py` performs a temporal train/validation/test split, tunes on train/val, and keeps test sealed.
- `final_holdout_eval.py` loads the **separate test CSV** (not an internal split) as the one-time holdout.

## Files

- `config.py`: all main parameters.
- `data_loader.py`: CSV parsing, timezone handling, validation, resampling.
- `features.py`: causal indicators and stationary feature matrix.
- `leakage_checks.py`: simple future-append stability test.
- `env_bracket.py`: Gymnasium-compatible bracket trading environment.
- `baselines.py`: random and EMA/ATR rule policies.
- `evaluate.py`: metrics, trade-log summary, drawdown.
- `visualize.py`: Plotly visualization functions.
- `train_ppo.py`: optional PPO training scaffold with walk-forward support.
- `run_pipeline.py`: one-command pre-test pipeline with validation-only outputs.
- `final_holdout_eval.py`: explicit one-time holdout evaluation entry point (uses test CSV).
- `notebooks/`: Jupyter notebooks for analysis.
