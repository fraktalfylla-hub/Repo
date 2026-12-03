"""Pre-registered strategy search with an untouched holdout year.

Protocol (fixed BEFORE looking at any result):
  * Candidates: 3 strategies x 3 coins x 3 timeframes = 27.
  * Walk-forward on everything: parameters picked on the previous 365 days, traded on
    the next 90 days, rolled forward. Each candidate's out-of-sample (OOS) returns are
    split at HOLDOUT_START = last candle - 365 days.
  * Selection uses ONLY the development period (before the holdout):
        OOS Sharpe >= 0.5, OOS return > 0, and >= 50 % of folds profitable.
  * Only candidates that pass are evaluated on the holdout year, once.
  * Costs: taker fee 0.055 % + 0.05 % slippage per fill. Finalists are also shown with
    maker-like costs (0.02 % + 0.01 %) as a sensitivity check, not for selection.

Usage: .venv/bin/python scripts/research.py [--jobs N]
"""
from __future__ import annotations

import argparse
import copy
import itertools
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bot.backtest import bars_per_year  # noqa: E402
from bot.config import Config  # noqa: E402
from bot.data import load_csv, resample_ohlcv  # noqa: E402
from bot.walkforward import walk_forward  # noqa: E402

COINS = {"BTC": "data/coinbaseexchange_BTCUSD_1h.csv",
         "ETH": "data/coinbaseexchange_ETHUSD_1h.csv",
         "SOL": "data/coinbaseexchange_SOLUSD_1h.csv"}
TIMEFRAMES = {"1h": dict(vol_window=48, vol_baseline=1000),
              "4h": dict(vol_window=30, vol_baseline=500),
              "1d": dict(vol_window=20, vol_baseline=120)}
STRATEGIES = ["breakout", "meanrev", "tsmom"]
TRAIN_DAYS, TEST_DAYS, HOLDOUT_DAYS = 365, 90, 365
MIN_SHARPE, MIN_POS_FOLDS = 0.5, 0.5


def grid_for(strategy: str, tf: str) -> dict:
    per_day = bars_per_year(tf) / 365
    days = lambda *ds: [max(1, int(round(d * per_day))) for d in ds]  # noqa: E731
    if strategy == "breakout":
        return {"entry_lookback": [20, 55, 100], "atr_stop_mult": [2.0, 3.0, 4.0]}
    if strategy == "meanrev":
        hold = days(1, 3) if tf != "1d" else [3, 7]
        return {"mr_lookback": [20, 50], "mr_entry_z": [1.5, 2.0, 2.5], "mr_max_hold": hold}
    if strategy == "tsmom":
        return {"mom_lookback": days(7, 30, 90), "atr_stop_mult": [3.0, 5.0]}
    raise ValueError(strategy)


def make_cfg(strategy: str, tf: str, maker: bool = False) -> Config:
    cfg = Config()
    cfg.exchange.timeframe = tf
    cfg.strategy.name = strategy
    for k, v in TIMEFRAMES[tf].items():
        setattr(cfg.strategy, k, v)
    cfg.prop.enabled = False                      # research the bare strategy
    cfg.risk.max_drawdown = cfg.risk.max_daily_loss = 0.99
    if maker:
        cfg.costs.taker_fee, cfg.costs.slippage = 0.0002, 0.0001
    return cfg


def stats(r: pd.Series, tf: str) -> dict:
    if len(r) == 0 or r.std() == 0:
        return {"sharpe": 0.0, "return": 0.0, "max_dd": 0.0}
    curve = (1 + r).cumprod()
    return {"sharpe": float(r.mean() / r.std() * np.sqrt(bars_per_year(tf))),
            "return": float(curve.iloc[-1] - 1),
            "max_dd": float((1 - curve / curve.cummax()).max())}


def load(coin: str, tf: str) -> pd.DataFrame:
    df = load_csv(COINS[coin])
    return df if tf == "1h" else resample_ohlcv(df, tf)


def evaluate(job) -> dict:
    strategy, coin, tf, maker = job
    df = load(coin, tf)
    cfg = make_cfg(strategy, tf, maker)
    per_day = bars_per_year(tf) / 365
    wf = walk_forward(df, cfg, int(TRAIN_DAYS * per_day), int(TEST_DAYS * per_day),
                      grid=grid_for(strategy, tf), min_trades=3)
    holdout_start = df.index[-1] - pd.Timedelta(days=HOLDOUT_DAYS)
    r = wf["oos_returns"]
    dev_folds = [f for f in wf["folds"] if pd.Timestamp(f["test_end"]) < holdout_start]
    dev = stats(r[r.index < holdout_start], tf)
    dev["pos_folds"] = float(np.mean([f["oos_return"] > 0 for f in dev_folds])) if dev_folds else 0.0
    dev["trades"] = int(sum(f["oos_trades"] for f in dev_folds))
    close = df["close"]
    bh = close[(close.index >= r.index[0]) & (close.index < holdout_start)].pct_change().dropna()
    dev["buy_hold_sharpe"] = stats(bh, tf)["sharpe"]
    passed = (dev["sharpe"] >= MIN_SHARPE and dev["return"] > 0 and dev["pos_folds"] >= MIN_POS_FOLDS)
    out = {"strategy": strategy, "coin": coin, "tf": tf, "maker_costs": maker,
           "dev": dev, "passed": passed, "dev_start": str(r.index[0]), "holdout_start": str(holdout_start)}
    if passed or maker:
        hold = stats(r[r.index >= holdout_start], tf)
        bh_h = close[close.index >= holdout_start].pct_change().dropna()
        hold["buy_hold_return"] = float(close[close.index >= holdout_start].iloc[-1]
                                        / close[close.index >= holdout_start].iloc[0] - 1)
        hold["buy_hold_sharpe"] = stats(bh_h, tf)["sharpe"]
        out["holdout"] = hold
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    args = ap.parse_args()
    jobs = [(s, c, t, False) for s, c, t in itertools.product(STRATEGIES, COINS, TIMEFRAMES)]
    # slowest (1h) first for better parallel packing
    jobs.sort(key=lambda j: {"1h": 0, "4h": 1, "1d": 2}[j[2]])
    with ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(evaluate, jobs))
        finalists = [(r["strategy"], r["coin"], r["tf"], True) for r in results if r["passed"]]
        results += list(pool.map(evaluate, finalists))

    Path("results").mkdir(exist_ok=True)
    Path("results/research.json").write_text(json.dumps(results, indent=2))

    print(f"\nDEVELOPMENT PERIOD (walk-forward OOS, before holdout). Pass = Sharpe>={MIN_SHARPE}, "
          f"return>0, >={MIN_POS_FOLDS:.0%} folds positive\n")
    print(f"{'strategy':9} {'coin':4} {'tf':3} {'sharpe':>7} {'return':>8} {'maxDD':>7} "
          f"{'pos.folds':>9} {'trades':>6} {'B&H shp':>7}  pass")
    for r in sorted((r for r in results if not r["maker_costs"]), key=lambda r: -r["dev"]["sharpe"]):
        d = r["dev"]
        print(f"{r['strategy']:9} {r['coin']:4} {r['tf']:3} {d['sharpe']:7.2f} {d['return']:8.1%} "
              f"{d['max_dd']:7.1%} {d['pos_folds']:9.0%} {d['trades']:6d} {d['buy_hold_sharpe']:7.2f}  "
              f"{'YES' if r['passed'] else ''}")

    fin = [r for r in results if "holdout" in r]
    print(f"\nHOLDOUT YEAR (from {results[0]['holdout_start'][:10]}): only candidates that passed\n")
    if not fin:
        print("  none passed the development criteria")
    for r in fin:
        h = r["holdout"]
        print(f"  {r['strategy']:9} {r['coin']:4} {r['tf']:3} {'maker' if r['maker_costs'] else 'taker'}  "
              f"sharpe {h['sharpe']:5.2f}  return {h['return']:7.1%}  maxDD {h['max_dd']:6.1%}   "
              f"| buy&hold {h['buy_hold_return']:7.1%} (sharpe {h['buy_hold_sharpe']:.2f})")


if __name__ == "__main__":
    main()
