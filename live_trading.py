from __future__ import annotations

import time
from datetime import datetime
from typing import Any


class LiveTrader:
    """Paper-first trade execution facade.

    Real broker SDKs are imported lazily only when the selected broker needs
    them. The default config uses paper mode.
    """

    def __init__(self, broker: str = "paper", config: dict[str, Any] | None = None):
        self.broker = broker
        self.config = config or {}
        self.positions: dict[str, dict[str, Any]] = {}
        self.trade_history: list[dict[str, Any]] = []
        self.client = None
        self.is_live = broker != "paper" and not self.config.get("paper_trading", True)
        self.max_position_size = float(self.config.get("max_position_size", 0.1))
        self.stop_loss_atr_multiplier = float(self.config.get("stop_loss_atr", 1.5))
        self.take_profit_atr_multiplier = float(self.config.get("take_profit_atr", 2.5))
        self._connect_broker()

    def _connect_broker(self) -> None:
        if self.broker == "paper":
            print("LiveTrader running in paper mode.")
            return
        if self.broker == "alpaca":
            from alpaca.trading.client import TradingClient
            self.client = TradingClient(
                api_key=self.config.get("alpaca_api_key"),
                secret_key=self.config.get("alpaca_secret_key"),
                paper=self.config.get("paper_trading", True),
            )
        elif self.broker == "binance":
            from binance.client import Client
            self.client = Client(
                api_key=self.config.get("binance_api_key"),
                api_secret=self.config.get("binance_secret_key"),
            )
        elif self.broker == "mt5":
            import MetaTrader5 as mt5
            if not mt5.initialize():
                raise RuntimeError("Failed to initialize MetaTrader5.")
            self.client = mt5
        else:
            raise ValueError(f"Unsupported broker: {self.broker}")

    def execute_trade(self, action, confidence: float, price: float, atr: float):
        action_id = int(action[0] if hasattr(action, "__len__") else action)
        if action_id == 0:
            return None

        min_confidence = float(self.config.get("min_confidence", 0.6))
        if confidence < min_confidence:
            print(f"Skipping trade: confidence {confidence:.2f} < {min_confidence:.2f}")
            return None

        side = "buy" if action_id == 1 else "sell"
        capital = self._get_capital()
        risk_cash = capital * float(self.config.get("risk_per_trade", 0.005))
        stop_distance = max(float(atr) * self.stop_loss_atr_multiplier, 1e-12)
        size = min(risk_cash / stop_distance, capital * self.max_position_size)

        if side == "buy":
            sl = price - stop_distance
            tp = price + float(atr) * self.take_profit_atr_multiplier
        else:
            sl = price + stop_distance
            tp = price - float(atr) * self.take_profit_atr_multiplier

        trade = self._place_order(side, size, price, sl, tp)
        if trade:
            key = str(trade.get("order_id", f"order_{int(time.time())}"))
            record = {
                "side": side,
                "entry_price": price,
                "size": size,
                "sl": sl,
                "tp": tp,
                "timestamp": datetime.utcnow().isoformat(),
                "confidence": confidence,
                "paper": not self.is_live,
            }
            self.positions[key] = record
            self.trade_history.append(record)
        return trade

    def _place_order(self, side: str, size: float, price: float, sl: float, tp: float):
        if not self.is_live:
            return self._paper_place_order(side, size, price, sl, tp)
        if self.broker == "mt5":
            return self._mt5_place_order(side, size, price, sl, tp)
        raise NotImplementedError(f"Live order placement for {self.broker} is not implemented.")

    def _paper_place_order(self, side: str, size: float, price: float, sl: float, tp: float):
        return {
            "order_id": f"paper_{int(time.time())}",
            "status": "filled",
            "side": side,
            "size": size,
            "price": price,
            "sl": sl,
            "tp": tp,
        }

    def _mt5_place_order(self, side: str, size: float, price: float, sl: float, tp: float):
        raise NotImplementedError("MT5 live order placement requires account-specific symbol and volume rules.")

    def _get_capital(self) -> float:
        if not self.is_live:
            return float(self.config.get("starting_capital", 10_000.0))
        if self.broker == "alpaca":
            return float(self.client.get_account().cash)
        return float(self.config.get("starting_capital", 10_000.0))
