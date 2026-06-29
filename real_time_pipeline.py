from __future__ import annotations

from pathlib import Path

import pandas as pd

from config import CFG
from data_loader import load_mt_ohlcv_csv


class RealTimeDataPipeline:
    """Small data pipeline abstraction for historical plus appended live bars."""

    def __init__(self, symbol: str = "EURUSD", data_source: str = "csv"):
        self.symbol = symbol
        self.data_source = data_source
        self.historical_data = pd.DataFrame()
        self.live_data = pd.DataFrame()

    def load_historical_data(self, path: str | Path | None = None) -> pd.DataFrame:
        source = Path(path or CFG.csv_path)
        self.historical_data = load_mt_ohlcv_csv(
            source,
            time_col=CFG.time_col,
            source_tz=CFG.source_tz,
            timestamp_is_bar_open=CFG.timestamp_is_bar_open,
            bar_duration=CFG.pandas_execution_tf,
        )
        return self.historical_data

    def append_bar(self, bar: dict) -> None:
        row = pd.DataFrame([bar])
        if "Time" in row.columns:
            row.index = pd.to_datetime(row.pop("Time"), utc=True)
        elif "Gmt time" in row.columns:
            row.index = pd.to_datetime(row.pop("Gmt time"), utc=True, dayfirst=True)
        else:
            raise ValueError("Live bar must include Time or Gmt time.")
        self.live_data = pd.concat([self.live_data, row]).sort_index()

    def latest_data(self) -> pd.DataFrame:
        frames = [df for df in (self.historical_data, self.live_data) if not df.empty]
        if not frames:
            return pd.DataFrame()
        return pd.concat(frames).sort_index()

    def get_training_data(self, lookback_days: int | None = None) -> pd.DataFrame:
        data = self.latest_data()
        if data.empty or lookback_days is None:
            return data
        cutoff = data.index.max() - pd.Timedelta(days=int(lookback_days))
        return data.loc[cutoff:]
