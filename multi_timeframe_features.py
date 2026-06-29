from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd


OHLCV = ["Open", "High", "Low", "Close", "Volume"]


def _canonical_rule(timeframe: str) -> str:
    mapping = {
        "1m": "1min", "M1": "1min", "1min": "1min",
        "5m": "5min", "M5": "5min", "5min": "5min",
        "15m": "15min", "M15": "15min", "15min": "15min",
        "1h": "1h", "1H": "1h", "H1": "1h",
        "4h": "4h", "4H": "4h", "H4": "4h",
    }
    return mapping.get(timeframe, timeframe)


@dataclass
class MultiTimeframeFeatureExtractor:
    """Build causal technical features across several candle timeframes."""

    timeframes: tuple[str, ...] = ("1h", "4h")

    def __init__(self, timeframes: Iterable[str] | None = None):
        self.timeframes = tuple(timeframes or ("1h", "4h"))

    def resample_data(self, df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
        if not isinstance(df.index, pd.DatetimeIndex):
            raise TypeError("Multi-timeframe extraction requires a DatetimeIndex.")
        missing = [c for c in OHLCV if c not in df.columns]
        if missing:
            raise ValueError(f"Missing OHLCV columns: {missing}")

        rule = _canonical_rule(timeframe)
        return df.resample(rule, label="right", closed="right").agg({
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum",
        }).dropna(subset=["Open", "High", "Low", "Close"])

    def extract_technical_features(self, df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        close = df["Close"].astype(float)
        high = df["High"].astype(float)
        low = df["Low"].astype(float)
        volume = df["Volume"].astype(float)

        ret = close.pct_change()
        out["ret1"] = ret
        out["ret5"] = close.pct_change(5)
        out["log_ret1"] = np.log(close / close.shift(1))
        out["volatility20"] = ret.rolling(20, min_periods=20).std()
        out["volume_z20"] = (volume - volume.rolling(20, min_periods=20).mean()) / (
            volume.rolling(20, min_periods=20).std().replace(0, np.nan)
        )

        delta = close.diff()
        gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
        loss = -delta.clip(upper=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
        rs = gain / loss.replace(0, np.nan)
        out["rsi14"] = 100 - (100 / (1 + rs))

        ema12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
        ema26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
        macd = ema12 - ema26
        out["macd"] = macd
        out["macd_signal"] = macd.ewm(span=9, adjust=False, min_periods=9).mean()
        out["macd_hist"] = out["macd"] - out["macd_signal"]

        sma20 = close.rolling(20, min_periods=20).mean()
        std20 = close.rolling(20, min_periods=20).std()
        out["bb_position"] = (close - sma20) / (2 * std20.replace(0, np.nan))
        out["bb_width_close"] = (4 * std20) / close.replace(0, np.nan)

        prev_close = close.shift(1)
        tr = pd.concat([
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ], axis=1).max(axis=1)
        atr = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
        out["atr_close"] = atr / close.replace(0, np.nan)
        out["range_atr"] = (high - low) / atr.replace(0, np.nan)

        out.columns = [f"{timeframe}_{c}" for c in out.columns]
        return out.replace([np.inf, -np.inf], np.nan)

    def extract_all_timeframes(self, df: pd.DataFrame, align_to: str = "1h") -> pd.DataFrame:
        aligned = []
        align_rule = _canonical_rule(align_to)
        base_index = self.resample_data(df, align_to).index
        for tf in self.timeframes:
            resampled = self.resample_data(df, tf)
            features = self.extract_technical_features(resampled, tf)
            aligned.append(features.resample(align_rule, label="right", closed="right").last().ffill())
        combined = pd.concat(aligned, axis=1).sort_index().ffill()
        return combined.reindex(base_index).ffill().dropna()

    def get_observation(self, features: pd.DataFrame, current_idx: int, window_size: int = 60) -> np.ndarray:
        width = len(features.columns)
        start = max(0, current_idx - window_size)
        window = features.iloc[start:current_idx].to_numpy(dtype=np.float32)
        if len(window) < window_size:
            pad = np.zeros((window_size - len(window), width), dtype=np.float32)
            window = np.vstack([pad, window])
        return np.nan_to_num(window, nan=0.0, posinf=10.0, neginf=-10.0).flatten()
