"""Deterministic features. Every value at row t uses only data up to and including bar t."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import StrategyConfig


def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False, min_periods=n).mean()


def atr(df: pd.DataFrame, n: int) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [df["high"] - df["low"], (df["high"] - prev_close).abs(), (df["low"] - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def add_features(df: pd.DataFrame, cfg: StrategyConfig) -> pd.DataFrame:
    out = df.copy()
    out["ema_fast"] = ema(out["close"], cfg.ema_fast)
    out["ema_slow"] = ema(out["close"], cfg.ema_slow)
    out["atr"] = atr(out, cfg.atr_period)
    # shift(1): channels are built from the PREVIOUS N bars, so a close above them is a breakout
    out["entry_high"] = out["high"].rolling(cfg.entry_lookback).max().shift(1)
    out["entry_low"] = out["low"].rolling(cfg.entry_lookback).min().shift(1)
    out["exit_high"] = out["high"].rolling(cfg.exit_lookback).max().shift(1)
    out["exit_low"] = out["low"].rolling(cfg.exit_lookback).min().shift(1)

    ma = out["close"].rolling(cfg.mr_lookback).mean()
    sd = out["close"].rolling(cfg.mr_lookback).std()
    out["z"] = (out["close"] - ma) / sd
    out["mom"] = out["close"] / out["close"].shift(cfg.mom_lookback) - 1

    log_ret = np.log(out["close"]).diff()
    out["rvol"] = log_ret.rolling(cfg.vol_window).std()
    out["rvol_base"] = out["rvol"].rolling(cfg.vol_baseline, min_periods=cfg.vol_window * 4).median()

    regime = np.where(out["ema_fast"] > out["ema_slow"], "trend_up", "trend_down")
    crisis = out["rvol"] > cfg.crisis_vol_mult * out["rvol_base"]
    out["regime"] = np.where(crisis, "crisis", regime)
    out.loc[out["ema_slow"].isna() | out["rvol_base"].isna(), "regime"] = "unknown"
    return out
