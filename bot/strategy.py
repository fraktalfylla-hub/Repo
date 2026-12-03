"""Strategies. Pure functions: feature row (+ position state) in, decision out.

breakout  Trend following. Enter when close breaks the N-bar channel in the EMA-trend
          direction; exit on the shorter opposite channel or the ATR trailing stop.
meanrev   Buy dips in an uptrend (sell rips in a downtrend): enter when the z-score of
          close vs its moving average is beyond -/+ entry_z and price is on the trend side
          of the slow EMA; exit back at the mean, after max_hold bars, or at a fixed stop.
tsmom     Time-series momentum. Long while the return over `mom_lookback` bars is
          positive, short (if allowed) while negative; wide ATR trailing stop.

All strategies skip new entries in the "crisis" (extreme volatility) regime.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .config import StrategyConfig

HOLD, ENTER_LONG, ENTER_SHORT, EXIT = "hold", "enter_long", "enter_short", "exit"

REQUIRED = {
    "breakout": ("ema_fast", "ema_slow", "atr", "entry_high", "entry_low", "exit_high", "exit_low"),
    "meanrev": ("ema_slow", "atr", "z"),
    "tsmom": ("atr", "mom"),
}


@dataclass
class Decision:
    action: str
    stop: float | None = None
    reason: str = ""


def decide(row, position_dir: int, cfg: StrategyConfig, bars_held: int = 0) -> Decision:
    if cfg.name not in REQUIRED:
        raise ValueError(f"Unknown strategy {cfg.name!r}; choose from {sorted(REQUIRED)}")
    if any(_nan(row[k]) for k in REQUIRED[cfg.name]) or row["regime"] == "unknown":
        return Decision(HOLD, reason="warming up")
    if position_dir != 0:
        return _exit_rule(row, position_dir, cfg, bars_held)
    if row["regime"] == "crisis":
        return Decision(HOLD, reason="crisis regime")
    return _entry_rule(row, cfg)


def _entry_rule(row, cfg: StrategyConfig) -> Decision:
    close, a = row["close"], row["atr"]
    long_stop, short_stop = close - cfg.atr_stop_mult * a, close + cfg.atr_stop_mult * a

    if cfg.name == "breakout":
        if close > row["entry_high"] and row["ema_fast"] > row["ema_slow"]:
            return Decision(ENTER_LONG, long_stop, "breakout up")
        if cfg.allow_short and close < row["entry_low"] and row["ema_fast"] < row["ema_slow"]:
            return Decision(ENTER_SHORT, short_stop, "breakout down")

    elif cfg.name == "meanrev":
        if row["z"] <= -cfg.mr_entry_z and close > row["ema_slow"]:
            return Decision(ENTER_LONG, long_stop, f"dip z={row['z']:.2f} in uptrend")
        if cfg.allow_short and row["z"] >= cfg.mr_entry_z and close < row["ema_slow"]:
            return Decision(ENTER_SHORT, short_stop, f"rip z={row['z']:.2f} in downtrend")

    elif cfg.name == "tsmom":
        if row["mom"] > 0:
            return Decision(ENTER_LONG, long_stop, f"momentum {row['mom']:+.1%}")
        if cfg.allow_short and row["mom"] < 0:
            return Decision(ENTER_SHORT, short_stop, f"momentum {row['mom']:+.1%}")

    return Decision(HOLD)


def _exit_rule(row, d: int, cfg: StrategyConfig, bars_held: int) -> Decision:
    close = row["close"]
    if cfg.name == "breakout":
        if d > 0 and close < row["exit_low"]:
            return Decision(EXIT, reason="close below exit channel")
        if d < 0 and close > row["exit_high"]:
            return Decision(EXIT, reason="close above exit channel")

    elif cfg.name == "meanrev":
        if d * row["z"] >= cfg.mr_exit_z:
            return Decision(EXIT, reason="back at the mean")
        if bars_held >= cfg.mr_max_hold:
            return Decision(EXIT, reason="max hold time")

    elif cfg.name == "tsmom":
        if d * row["mom"] < 0:
            return Decision(EXIT, reason="momentum flipped")

    return Decision(HOLD)


def trail_stop(row, position_dir: int, stop: float, cfg: StrategyConfig) -> float:
    """Stops only ever move in the trade's favour. Mean reversion keeps its fixed stop."""
    if cfg.name == "meanrev" or _nan(row["atr"]):
        return stop
    if position_dir > 0:
        return max(stop, row["close"] - cfg.atr_stop_mult * row["atr"])
    if position_dir < 0:
        return min(stop, row["close"] + cfg.atr_stop_mult * row["atr"])
    return stop


def _nan(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x))
