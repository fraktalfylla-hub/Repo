"""Bar-by-bar backtester.

Execution model (no look-ahead):
- Decisions are made on the CLOSE of bar t and executed at the OPEN of bar t+1.
- Stops are checked intrabar against high/low; a gap through the stop fills at the open.
- Every fill pays taker fee + slippage against us.
- Besides close-to-close equity we track the WORST intrabar equity, because prop firms
  judge their limits on equity at any moment, not only at candle closes.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import Config
from .features import add_features
from .risk import RiskEngine
from .strategy import ENTER_LONG, ENTER_SHORT, EXIT, decide, trail_stop

_TF_SECONDS = {"m": 60, "h": 3600, "d": 86400, "w": 604800}


def timeframe_seconds(tf: str) -> int:
    return int(tf[:-1]) * _TF_SECONDS[tf[-1]]


def bars_per_year(tf: str) -> float:
    return 365 * 86400 / timeframe_seconds(tf)


@dataclass
class Trade:
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    direction: int
    qty: float
    entry: float
    exit: float
    pnl: float          # net of both fees
    fees: float
    reason: str


@dataclass
class BacktestResult:
    equity: pd.Series                 # equity at each bar close
    worst_equity: pd.Series           # lowest equity seen inside each bar
    position: pd.Series               # signed qty held at each bar close
    trades: list[Trade]
    halt_reason: str
    metrics: dict = field(default_factory=dict)


def with_strategy_params(cfg: Config, **params) -> Config:
    new = copy.deepcopy(cfg)
    for k, v in params.items():
        if not hasattr(new.strategy, k):
            raise ValueError(f"Unknown strategy param {k}")
        setattr(new.strategy, k, v)
    return new


def run_backtest(df: pd.DataFrame, cfg: Config, start: int = 0, end: int | None = None,
                 features: pd.DataFrame | None = None) -> BacktestResult:
    """Trade bars [start, end). Features are computed on the full frame so the
    warm-up before `start` is available, but no orders happen before `start`."""
    feats = features if features is not None else add_features(df, cfg.strategy)
    end = len(feats) if end is None else min(end, len(feats))
    fee, slip = cfg.costs.taker_fee, cfg.costs.slippage
    risk = RiskEngine(cfg.risk, cfg.initial_equity)

    cols = ["open", "high", "low", "close", *[c for c in feats.columns if c not in
                                               ("open", "high", "low", "close", "volume")]]
    rows = feats[cols].iloc[start:end].to_dict("records")
    index = feats.index[start:end]

    cash = cfg.initial_equity
    pos = 0.0
    entry_px = stop = entry_fee = 0.0
    entry_time = None
    bars_held = 0
    pending: tuple | None = None
    trades: list[Trade] = []
    eq_close = np.empty(len(rows))
    eq_worst = np.empty(len(rows))
    pos_arr = np.zeros(len(rows))

    def close_position(px: float, ts, reason: str):
        nonlocal cash, pos
        exit_fee = abs(pos) * px * fee
        gross = pos * (px - entry_px)
        cash += gross - exit_fee
        trades.append(Trade(entry_time, ts, int(np.sign(pos)), abs(pos), entry_px, px,
                            gross - exit_fee - entry_fee, exit_fee + entry_fee, reason))
        pos = 0.0

    last_i = len(rows) - 1
    for i, row in enumerate(rows):
        ts = index[i]
        o, h, l, c = row["open"], row["high"], row["low"], row["close"]
        worst = cash + pos * (o - entry_px)

        # 1) execute the order decided at the previous close
        if pending is not None:
            kind = pending[0]
            if kind == "exit" and pos != 0:
                close_position(o * (1 - slip * np.sign(pos)), ts, pending[1])
            elif kind == "enter" and pos == 0:
                d, s = pending[1], pending[2]
                px = o * (1 + slip * d)
                gapped_through = (d > 0 and px <= s) or (d < 0 and px >= s)
                qty = 0.0 if gapped_through else risk.position_size(cash, px, s)
                if qty > 0:
                    entry_fee = qty * px * fee
                    cash -= entry_fee
                    pos, entry_px, stop, entry_time = d * qty, px, s, ts
                    bars_held = 0
            pending = None
            worst = min(worst, cash + pos * (o - entry_px))

        # 2) intrabar stop
        if pos > 0:
            if l <= stop:
                close_position(min(o, stop) * (1 - slip), ts, "stop")
                worst = min(worst, cash)
            else:
                worst = min(worst, cash + pos * (l - entry_px))
        elif pos < 0:
            if h >= stop:
                close_position(max(o, stop) * (1 + slip), ts, "stop")
                worst = min(worst, cash)
            else:
                worst = min(worst, cash + pos * (h - entry_px))

        # 3) mark to market at the close and update risk state
        equity = cash + pos * (c - entry_px)
        eq_close[i] = equity
        eq_worst[i] = min(worst, equity)
        pos_arr[i] = pos
        risk.update(equity, ts)

        if i == last_i:
            break

        # 4) decide what to do at the next open
        flatten = risk.flatten_reason(equity)
        if flatten:
            if pos != 0:
                pending = ("exit", "risk: " + flatten)
            elif risk.halted:            # flat and permanently halted: nothing more can happen
                eq_close[i + 1:] = equity
                eq_worst[i + 1:] = equity
                break
            continue

        direction = int(np.sign(pos))
        if pos != 0:
            bars_held += 1
        dec = decide(row, direction, cfg.strategy, bars_held)
        if dec.action == EXIT:
            pending = ("exit", dec.reason)
        elif dec.action in (ENTER_LONG, ENTER_SHORT):
            pending = ("enter", 1 if dec.action == ENTER_LONG else -1, dec.stop)
        if pos != 0:
            stop = trail_stop(row, direction, stop, cfg.strategy)

    if pos != 0:  # mark out the open position at the last close for reporting
        close_position(rows[last_i]["close"], index[last_i], "end of data")
        eq_close[last_i] = cash

    res = BacktestResult(
        equity=pd.Series(eq_close, index=index),
        worst_equity=pd.Series(eq_worst, index=index),
        position=pd.Series(pos_arr, index=index),
        trades=trades,
        halt_reason=risk.halt_reason,
    )
    res.metrics = compute_metrics(res, cfg, feats["close"].iloc[start:end])
    return res


def compute_metrics(res: BacktestResult, cfg: Config, close: pd.Series) -> dict:
    eq = res.equity
    init = cfg.initial_equity
    ppy = bars_per_year(cfg.exchange.timeframe)
    rets = eq.pct_change().fillna(eq.iloc[0] / init - 1)
    years = len(eq) / ppy
    final = float(eq.iloc[-1])
    wins = [t.pnl for t in res.trades if t.pnl > 0]
    losses = [t.pnl for t in res.trades if t.pnl <= 0]
    std = rets.std()
    return {
        "bars": len(eq),
        "start": str(eq.index[0]),
        "end": str(eq.index[-1]),
        "total_return": final / init - 1,
        "cagr": (final / init) ** (1 / years) - 1 if years > 0 and final > 0 else float("nan"),
        "sharpe": float(rets.mean() / std * math.sqrt(ppy)) if std > 0 else 0.0,
        "max_drawdown": float((1 - eq / eq.cummax()).max()),
        "max_intrabar_drawdown": float((1 - res.worst_equity / eq.cummax().clip(lower=init)).max()),
        "trades": len(res.trades),
        "win_rate": len(wins) / len(res.trades) if res.trades else float("nan"),
        "profit_factor": sum(wins) / -sum(losses) if losses and sum(losses) < 0 else float("nan"),
        "avg_trade": float(np.mean([t.pnl for t in res.trades])) if res.trades else float("nan"),
        "fees_paid": sum(t.fees for t in res.trades),
        "exposure": float((res.position != 0).mean()),
        "buy_and_hold": float(close.iloc[-1] / close.iloc[0] - 1),
        "halt_reason": res.halt_reason,
    }
