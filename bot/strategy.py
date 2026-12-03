"""Trend-following breakout strategy. Pure functions: row in, decision out.

Entry: close breaks the N-bar channel in the direction of the EMA trend, regime not crisis.
Exit:  close breaks the shorter opposite channel, or the ATR trailing stop is hit.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .config import StrategyConfig

HOLD, ENTER_LONG, ENTER_SHORT, EXIT = "hold", "enter_long", "enter_short", "exit"
_REQUIRED = ("ema_fast", "ema_slow", "atr", "entry_high", "entry_low", "exit_high", "exit_low")


@dataclass
class Decision:
    action: str
    stop: float | None = None
    reason: str = ""


def decide(row, position_dir: int, cfg: StrategyConfig) -> Decision:
    if any(_nan(row[k]) for k in _REQUIRED) or row["regime"] == "unknown":
        return Decision(HOLD, reason="warming up")
    close, a = row["close"], row["atr"]

    if position_dir > 0:
        if close < row["exit_low"]:
            return Decision(EXIT, reason="close below exit channel")
        return Decision(HOLD)
    if position_dir < 0:
        if close > row["exit_high"]:
            return Decision(EXIT, reason="close above exit channel")
        return Decision(HOLD)

    if row["regime"] == "crisis":
        return Decision(HOLD, reason="crisis regime")
    if close > row["entry_high"] and row["ema_fast"] > row["ema_slow"]:
        return Decision(ENTER_LONG, stop=close - cfg.atr_stop_mult * a, reason="breakout up")
    if cfg.allow_short and close < row["entry_low"] and row["ema_fast"] < row["ema_slow"]:
        return Decision(ENTER_SHORT, stop=close + cfg.atr_stop_mult * a, reason="breakout down")
    return Decision(HOLD)


def trail_stop(row, position_dir: int, stop: float, cfg: StrategyConfig) -> float:
    """Stops only ever move in the trade's favour."""
    if _nan(row["atr"]):
        return stop
    if position_dir > 0:
        return max(stop, row["close"] - cfg.atr_stop_mult * row["atr"])
    if position_dir < 0:
        return min(stop, row["close"] + cfg.atr_stop_mult * row["atr"])
    return stop


def _nan(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))
