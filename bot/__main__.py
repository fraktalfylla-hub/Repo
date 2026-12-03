"""Command line: python -m bot <command> [options]"""
from __future__ import annotations

import argparse
import json
import logging
import sys

from .backtest import bars_per_year, run_backtest
from .config import load_config, validate
from .data import load_csv, load_history, synthetic_ohlcv


def _data(args, cfg):
    if args.synthetic:
        print("!! Synthetic data: tests the plumbing only, says nothing about real markets.\n")
        return synthetic_ohlcv(timeframe=cfg.exchange.timeframe, seed=args.seed)
    if args.csv:
        return load_csv(args.csv)
    return load_history(cfg, days=args.days, refresh=not args.offline)


def _print(d: dict):
    for k, v in d.items():
        if isinstance(v, float):
            pct = any(w in k for w in ("return", "drawdown", "rate", "cagr", "win", "exposure", "hold"))
            v = f"{v:.2%}" if pct else f"{v:.3f}"
        print(f"  {k:24s} {v}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="bot")
    p.add_argument("-c", "--config", default="config.yaml")
    sub = p.add_subparsers(dest="cmd", required=True)

    def data_args(sp):
        sp.add_argument("--days", type=int, default=3 * 365)
        sp.add_argument("--csv", help="use a local OHLCV csv instead of downloading")
        sp.add_argument("--offline", action="store_true", help="use cached data only")
        sp.add_argument("--synthetic", action="store_true", help="generated data (plumbing test)")
        sp.add_argument("--seed", type=int, default=0)

    sp = sub.add_parser("fetch", help="download/update candle cache")
    sp.add_argument("--days", type=int, default=3 * 365)

    sp = sub.add_parser("backtest", help="single backtest with the bot's risk limits")
    data_args(sp)
    sp.add_argument("--raw", action="store_true",
                    help="disable drawdown/daily halts to see the bare strategy")
    sp.add_argument("--trades", type=int, default=0, help="print the last N trades")

    sp = sub.add_parser("walkforward", help="out-of-sample parameter test")
    data_args(sp)
    sp.add_argument("--train-days", type=int, default=180)
    sp.add_argument("--test-days", type=int, default=60)

    sp = sub.add_parser("challenge", help="simulate prop-firm challenges across history")
    data_args(sp)
    sp.add_argument("--runs", type=int, default=200)

    sp = sub.add_parser("check", help="verify the Bybit API connection (read-only by default)")
    sp.add_argument("--test-trade", action="store_true",
                    help="open the minimum size with a stop-loss, move the stop, then close")

    sp = sub.add_parser("run", help="live loop")
    sp.add_argument("--mode", choices=["paper", "exchange"], default="paper")
    sp.add_argument("--poll", type=int, default=20)

    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        cfg = load_config(args.config)
    except FileNotFoundError:
        if args.cmd in ("run", "check"):
            sys.exit(f"Config file {args.config} not found (copy config.example.yaml)")
        cfg = load_config(None)
    for w in validate(cfg):
        print("WARNING:", w)

    if args.cmd == "fetch":
        df = load_history(cfg, days=args.days)
        print(f"{len(df)} candles {df.index[0]} -> {df.index[-1]}")

    elif args.cmd == "backtest":
        df = _data(args, cfg)
        if args.raw:
            cfg.prop.enabled = False
            cfg.risk.max_drawdown = cfg.risk.max_daily_loss = 0.99
        res = run_backtest(df, cfg)
        print("Backtest (fees + slippage included):")
        _print(res.metrics)
        for t in res.trades[-args.trades:] if args.trades else []:
            print(f"  {t.entry_time} {'LONG ' if t.direction > 0 else 'SHORT'} "
                  f"{t.entry:.2f}->{t.exit:.2f} pnl {t.pnl:+.2f} ({t.reason})")

    elif args.cmd == "walkforward":
        from .walkforward import walk_forward
        df = _data(args, cfg)
        cfg.prop.enabled = False
        cfg.risk.max_drawdown = cfg.risk.max_daily_loss = 0.99
        per_day = bars_per_year(cfg.exchange.timeframe) / 365
        res = walk_forward(df, cfg, int(args.train_days * per_day), int(args.test_days * per_day))
        for f in res["folds"]:
            print(f"  {f['test_start'][:10]} -> {f['test_end'][:10]}  params={f['params']}  "
                  f"IS sharpe {f['in_sample_sharpe']:.2f}  OOS sharpe {f['oos_sharpe']:.2f}  "
                  f"OOS ret {f['oos_return']:+.2%}")
        print("Summary:")
        _print({k: v for k, v in res.items() if k != "folds"})

    elif args.cmd == "challenge":
        from .prop import simulate_challenges
        df = _data(args, cfg)
        res = simulate_challenges(df, cfg, n_starts=args.runs)
        print(f"Prop challenge simulation: target {cfg.prop.profit_target:.0%}, "
              f"daily limit {cfg.prop.daily_loss_limit:.0%}, max DD {cfg.prop.max_drawdown:.0%}"
              f"{' (trailing)' if cfg.prop.trailing_drawdown else ''}, {cfg.prop.max_days} days")
        _print({k: v for k, v in res.items() if k != "outcomes"})
        print("  (overlapping windows: not independent trials, read as indicative only)")

    elif args.cmd == "check":
        from .check import run_check
        run_check(cfg, args.test_trade)

    elif args.cmd == "run":
        from .live import Runner, check_real_money_guard
        check_real_money_guard(cfg, args.mode)
        Runner(cfg, args.mode).run(args.poll)


if __name__ == "__main__":
    main()
