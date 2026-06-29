from __future__ import annotations

from pathlib import Path
from typing import Any

import json
import numpy as np

from multi_timeframe_features import MultiTimeframeFeatureExtractor


class HierarchicalTrader:
    """Hi-DARTS-style shell for timeframe-specialist routing.

    This class is intentionally conservative: it provides the selection and
    persistence surface without pretending the meta-agent is trained when no
    dedicated meta-environment exists yet.
    """

    def __init__(self, timeframes: list[str] | None = None):
        self.timeframes = timeframes or ["1h", "4h"]
        self.feature_extractor = MultiTimeframeFeatureExtractor(self.timeframes)
        self.meta_agent: Any | None = None
        self.timeframe_agents: dict[str, Any] = {}
        self.current_agent: str | None = None

    def register_timeframe_agent(self, timeframe: str, agent: Any) -> None:
        if timeframe not in self.timeframes:
            self.timeframes.append(timeframe)
        self.timeframe_agents[timeframe] = agent

    def train_hierarchical(self, *args, **kwargs) -> None:
        raise NotImplementedError(
            "Hierarchical training needs a dedicated meta-agent environment. "
            "Use train_ensemble_walk_forward() for the implemented production path."
        )

    def predict(self, observation: np.ndarray, market_data=None):
        if not self.timeframe_agents:
            raise RuntimeError("No timeframe specialist agents are registered.")

        selected_tf = self._select_timeframe(market_data)
        agent = self.timeframe_agents[selected_tf]
        action, _ = agent.predict(observation, deterministic=True)
        self.current_agent = selected_tf
        return action, selected_tf

    def _select_timeframe(self, market_data=None) -> str:
        if self.meta_agent is not None and market_data is not None:
            features = self._extract_volatility_features(market_data)
            choice, _ = self.meta_agent.predict(features, deterministic=True)
            return self.timeframes[int(choice) % len(self.timeframes)]

        # Rule fallback: use faster timeframe in higher recent volatility, slower
        # timeframe otherwise. This keeps behavior deterministic before a true
        # meta-agent is trained.
        if market_data is not None and "Close" in market_data:
            ret = market_data["Close"].pct_change().tail(24).std()
            midpoint = max(1, len(self.timeframes) // 2)
            return self.timeframes[0] if ret and ret > 0.001 else self.timeframes[midpoint]
        return self.timeframes[-1]

    def _extract_volatility_features(self, market_data) -> np.ndarray:
        close = market_data["Close"].astype(float)
        returns = close.pct_change()
        values = np.array([
            returns.tail(12).std(),
            returns.tail(24).std(),
            returns.tail(72).std(),
            close.tail(24).pct_change(23).iloc[-1] if len(close) >= 24 else 0.0,
        ], dtype=np.float32)
        return np.nan_to_num(values, nan=0.0).reshape(1, -1)

    def save_manifest(self, save_path: str | Path) -> None:
        path = Path(save_path)
        path.mkdir(parents=True, exist_ok=True)
        (path / "hierarchical_manifest.json").write_text(json.dumps({
            "timeframes": self.timeframes,
            "registered_agents": list(self.timeframe_agents),
        }, indent=2))
