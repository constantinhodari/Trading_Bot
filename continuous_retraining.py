from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from config import CFG
from data_loader import resample_ohlcv
from ensemble_trader import EnsembleTrader
from features import prepare_feature_frame
from real_time_pipeline import RealTimeDataPipeline


class ContinuousRetrainingSystem:
    """Versioned, paper-safe retraining loop for the ensemble path."""

    def __init__(self, config: dict[str, Any] | None = None):
        self.config = config or CFG.REAL_TIME_CONFIG
        self.pipeline = RealTimeDataPipeline(
            symbol=self.config.get("symbol", "EURUSD"),
            data_source=self.config.get("data_source", "csv"),
        )
        self.model_path = Path(self.config.get("model_path", "./models"))
        self.lookback_days = int(self.config.get("lookback_days", 365))
        self.min_training_samples = int(self.config.get("min_training_samples", 5000))
        self.current_version = 0
        self.best_model_path: Path | None = None
        self.model_performance: list[dict[str, Any]] = []
        self.ensemble: EnsembleTrader | None = None

    def initialize(self) -> None:
        self.pipeline.load_historical_data(self.config.get("historical_data_path", CFG.csv_path))

    def run_once(self) -> bool:
        train_df = self.pipeline.get_training_data(self.lookback_days)
        return self._train_new_model(train_df)

    def _prepare_features(self, raw_df: pd.DataFrame):
        decision = resample_ohlcv(raw_df, CFG.pandas_tf)
        return prepare_feature_frame(
            decision,
            warmup_bars=CFG.warmup_bars,
            atr_period=CFG.atr_period,
            rsi_period=CFG.rsi_period,
        )

    def _train_new_model(self, raw_df: pd.DataFrame) -> bool:
        if len(raw_df) < self.min_training_samples:
            print(f"Insufficient training samples: {len(raw_df)} < {self.min_training_samples}")
            return False

        feat, feature_cols = self._prepare_features(raw_df)
        split = int(len(feat) * 0.8)
        train_feat = feat.iloc[:split]
        val_feat = feat.iloc[split:]
        if train_feat.empty or val_feat.empty:
            print("Retraining split produced empty train or validation data.")
            return False

        version = self.current_version + 1
        save_path = self.model_path / "ensemble" / f"version_{version}"
        ensemble = EnsembleTrader(self.config.get("ensemble_config", CFG.ENSEMBLE_CONFIG["models"]))
        ensemble.train_ensemble(train_feat, raw_df, feature_cols, save_path=save_path)
        performance = ensemble.evaluate_members(val_feat, raw_df, feature_cols)

        score = self._score_performance(performance)
        if self._is_better_than_best(score):
            self.current_version = version
            self.best_model_path = save_path
            self.ensemble = ensemble
            self.model_performance.append({
                "version": version,
                "timestamp": datetime.utcnow().isoformat(),
                "score": score,
                "performance": performance,
            })
            print(f"New best ensemble version {version} saved at {save_path}")
            return True

        print("New ensemble did not improve over current best.")
        return False

    def _score_performance(self, performance: dict[str, dict[str, float]]) -> float:
        if not performance:
            return -float("inf")
        vals = []
        for perf in performance.values():
            vals.append(
                perf.get("sharpe", 0.0)
                + 0.05 * perf.get("return", 0.0)
                - perf.get("drawdown", 0.0)
            )
        return float(sum(vals) / len(vals))

    def _is_better_than_best(self, score: float) -> bool:
        if not self.model_performance:
            return True
        return score > float(self.model_performance[-1]["score"])

    def run_continuous_retraining(self) -> None:
        try:
            import schedule
        except ImportError as exc:
            raise ImportError("Install schedule to run continuous retraining: pip install schedule") from exc
        import time

        freq = self.config.get("retraining_frequency", "daily")
        if freq == "weekly":
            schedule.every().monday.at("00:00").do(self.run_once)
        elif freq == "monthly":
            schedule.every(30).days.do(self.run_once)
        elif freq == "hourly":
            schedule.every().hour.do(self.run_once)
        else:
            schedule.every().day.at("00:00").do(self.run_once)

        while True:
            schedule.run_pending()
            time.sleep(60)
