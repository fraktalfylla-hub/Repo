"""Prop-firm challenge simulator.

Starts a challenge at many points in history, runs the bot with its own (stricter) risk
limits, and judges each run against the firm's rules using WORST INTRABAR equity.

Caveat: the windows overlap, so the runs are not independent. Treat the pass rate as a
rough indication of how the strategy behaves under the rules, not as a probability.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .backtest import BacktestResult, run_backtest, timeframe_seconds
from .config import Config
from .features import add_features


@dataclass
class ChallengeOutcome:
    start: pd.Timestamp
    result: str          # "pass", "fail_daily", "fail_drawdown", "timeout"
    days: float          # days until resolution
    final_return: float
    trades: int


def judge(res: BacktestResult, cfg: Config) -> tuple[str, pd.Timestamp]:
    p, init = cfg.prop, cfg.initial_equity
    eq, worst = res.equity, res.worst_equity
    day = (eq.index - pd.Timedelta(hours=cfg.risk.day_reset_hour_utc)).normalize()
    # Day-start equity = previous day's closing equity (first day: initial balance).
    day_close = eq.groupby(day).last()
    day_start = day_close.shift(1).fillna(init).reindex(day).to_numpy()
    peak = np.maximum.accumulate(np.concatenate([[init], eq.to_numpy()]))[:-1]
    dd_ref = peak if p.trailing_drawdown else np.full(len(eq), init)

    if p.daily_loss_base == "initial":
        daily_breach = worst.to_numpy() <= day_start - p.daily_loss_limit * init
    else:
        daily_breach = worst.to_numpy() <= day_start * (1 - p.daily_loss_limit)
    dd_breach = worst.to_numpy() <= dd_ref * (1 - p.max_drawdown)
    target_amt = init * p.profit_target
    eq_np = eq.to_numpy()

    # A trading day = a day with at least one entry or exit.
    shift = pd.Timedelta(hours=cfg.risk.day_reset_hour_utc)
    active_days = sorted({(t - shift).normalize() for tr in res.trades for t in (tr.entry_time, tr.exit_time)})

    best_day = -np.inf
    prev_day = None
    for i in range(len(eq)):
        if prev_day is not None and day[i] != prev_day:
            best_day = max(best_day, eq_np[i - 1] - day_start[i - 1])     # close the previous day
        prev_day = day[i]
        if dd_breach[i]:
            return "fail_drawdown", eq.index[i]
        if daily_breach[i]:
            return "fail_daily", eq.index[i]
        profit = eq_np[i] - init
        if profit >= target_amt:
            traded_days = sum(1 for d in active_days if d <= day[i])
            best = max(best_day, eq_np[i] - day_start[i])
            consistent = (p.max_day_profit_share is None
                          or best <= p.max_day_profit_share * max(target_amt, profit))
            if traded_days >= p.min_trading_days and consistent:
                return "pass", eq.index[i]
    return "timeout", eq.index[-1]


def simulate_challenges(df: pd.DataFrame, cfg: Config, n_starts: int = 200) -> dict:
    cfg = copy.deepcopy(cfg)
    if cfg.risk.profit_target is None:
        cfg.risk.profit_target = cfg.prop.profit_target  # stop trading once the target is hit
    feats = add_features(df, cfg.strategy)

    bars_per_day = 86400 / timeframe_seconds(cfg.exchange.timeframe)
    warm = int(np.argmax(feats["regime"].to_numpy() != "unknown"))
    length = int(cfg.prop.max_days * bars_per_day) if cfg.prop.max_days else None
    last_start = len(feats) - (length or int(30 * bars_per_day))
    if last_start <= warm:
        raise ValueError("Not enough data for the challenge length plus indicator warm-up")
    starts = np.unique(np.linspace(warm, last_start, n_starts).astype(int))

    outcomes = []
    for s in starts:
        res = run_backtest(df, cfg, start=s, end=(s + length) if length else None, features=feats)
        result, when = judge(res, cfg)
        outcomes.append(ChallengeOutcome(
            start=feats.index[s], result=result,
            days=(when - feats.index[s]).total_seconds() / 86400,
            final_return=res.metrics["total_return"], trades=len(res.trades)))

    counts = pd.Series([o.result for o in outcomes]).value_counts()
    n = len(outcomes)
    passed = [o.days for o in outcomes if o.result == "pass"]
    return {
        "runs": n,
        "pass_rate": counts.get("pass", 0) / n,
        "fail_daily_rate": counts.get("fail_daily", 0) / n,
        "fail_drawdown_rate": counts.get("fail_drawdown", 0) / n,
        "timeout_rate": counts.get("timeout", 0) / n,
        "median_days_to_pass": float(np.median(passed)) if passed else float("nan"),
        "outcomes": outcomes,
    }
