"""Funding-rate research, pre-registered. Hyperliquid funding (May 2023 ->), Coinbase spot.

Everything is daily (UTC). Signals use data up to the close of day d; positions are held
over day d+1. Development = before HOLDOUT_START, holdout = the last 365 days.

A) CARRY (delta-neutral: long spot + short perp, earns funding, no price risk)
   7-day average funding, annualized. Enter when > 10 %, exit when < 2 %.
   Cost per round trip 0.5 % of notional (4 fills: spot taker 0.1 %, perp taker 0.055 %,
   0.05 % slippage each). Basis moves between spot and perp are ignored (small, mean-reverting,
   but not zero). Returns are per unit of notional; capital needed is ~1.2-2x notional.

B) CONTRARIAN FUNDING SIGNAL (single perp position, works on a prop account)
   3-day average funding, ranked against its own history (expanding, min 90 days).
   Top 20 % -> short, bottom 20 % -> long, otherwise flat.
   Perp P&L includes funding (long pays, short receives) and taker costs 0.105 % per side.
   Also reports the information coefficient: Spearman correlation between the signal
   and the next 3-day return, on non-overlapping samples.

"Works" (fixed in advance): development Sharpe >= 0.5 AND holdout Sharpe > 0.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bot.data import load_csv, resample_ohlcv  # noqa: E402

COINS = ["BTC", "ETH", "SOL"]
HOLDOUT_DAYS = 365
CARRY_ENTER, CARRY_EXIT, CARRY_RT_COST = 0.10, 0.02, 0.005
SIG_DAYS, MIN_HISTORY, TOP, BOTTOM, PERP_COST = 3, 90, 0.8, 0.2, 0.00105


def load(coin: str) -> pd.DataFrame:
    f = pd.read_csv(ROOT / f"data/funding_hl_{coin}.csv", parse_dates=["time"]).set_index("time")["rate"]
    funding = f.resample("D").sum()
    px = resample_ohlcv(load_csv(ROOT / f"data/coinbaseexchange_{coin}USD_1h.csv"), "1d")["close"]
    df = pd.DataFrame({"funding": funding, "close": px}).dropna()
    df["ret"] = df["close"].pct_change()
    return df.iloc[1:]


def stats(r: pd.Series) -> dict:
    r = r.dropna()
    if len(r) < 2 or r.std() == 0:
        return {"ann_return": 0.0, "sharpe": 0.0, "max_dd": 0.0}
    curve = (1 + r).cumprod()
    return {"ann_return": float(curve.iloc[-1] ** (365 / len(r)) - 1),
            "sharpe": float(r.mean() / r.std() * np.sqrt(365)),
            "max_dd": float((1 - curve / curve.cummax()).max())}


def carry(df: pd.DataFrame) -> pd.DataFrame:
    sig = df["funding"].rolling(7).mean() * 365
    pos = np.zeros(len(df))
    inside = False
    for i, s in enumerate(sig.to_numpy()):
        if not np.isnan(s):
            inside = s > CARRY_ENTER or (inside and s > CARRY_EXIT)
        pos[i] = inside
    held = pd.Series(pos, index=df.index).shift(1).fillna(0)      # decided at d, held on d+1
    cost = held.diff().abs().fillna(held.iloc[0]) * CARRY_RT_COST / 2
    always = df["funding"].copy()
    always.iloc[0] -= CARRY_RT_COST / 2
    return pd.DataFrame({"strategy": held * df["funding"] - cost, "always_in": always, "held": held})


def contrarian(df: pd.DataFrame) -> pd.DataFrame:
    s = df["funding"].rolling(SIG_DAYS).mean()
    pct = s.expanding(MIN_HISTORY).rank(pct=True)
    target = pd.Series(np.where(pct >= TOP, -1.0, np.where(pct <= BOTTOM, 1.0, 0.0)), index=df.index)
    target[pct.isna()] = 0.0
    held = target.shift(1).fillna(0)
    pnl = held * df["ret"] - held * df["funding"] - held.diff().abs().fillna(0) * PERP_COST
    fwd = df["close"].shift(-SIG_DAYS) / df["close"] - 1
    return pd.DataFrame({"strategy": pnl, "buy_hold": df["ret"], "held": held, "signal": s, "fwd": fwd})


def ic(frame: pd.DataFrame) -> tuple[float, float, int]:
    x = frame[["signal", "fwd"]].dropna().iloc[::SIG_DAYS]
    if len(x) < 10:
        return float("nan"), float("nan"), len(x)
    rho = x["signal"].rank().corr(x["fwd"].rank())
    t = rho * np.sqrt((len(x) - 2) / max(1e-12, 1 - rho ** 2))
    return float(rho), float(t), len(x)


def main():
    rows = []
    for coin in COINS:
        df = load(coin)
        h0 = df.index[-1] - pd.Timedelta(days=HOLDOUT_DAYS)
        c, k = carry(df), contrarian(df)
        for period, mask in (("dev", df.index < h0), ("holdout", df.index >= h0)):
            cs, ks = c[mask], k[mask]
            rho, t, n = ic(ks)
            rows.append({
                "coin": coin, "period": period, "from": str(cs.index[0].date()), "to": str(cs.index[-1].date()),
                "carry": stats(cs["strategy"]), "carry_always": stats(cs["always_in"]),
                "carry_time_in": float(cs["held"].mean()),
                "contra": stats(ks["strategy"]), "contra_time_in": float((ks["held"] != 0).mean()),
                "contra_trades": int((ks["held"].diff().abs() > 0).sum()),
                "buy_hold": stats(ks["buy_hold"]), "ic": rho, "ic_t": t, "ic_n": n,
            })

    print("A) CARRY  (per unit notional; capital needed ~1.2-2x)\n")
    print(f"{'coin':4} {'period':8} {'dates':23} {'ann.ret':>8} {'sharpe':>7} {'maxDD':>6} {'time in':>8} | {'always-in ret':>13}")
    for r in rows:
        print(f"{r['coin']:4} {r['period']:8} {r['from']}..{r['to']} {r['carry']['ann_return']:8.1%} "
              f"{r['carry']['sharpe']:7.2f} {r['carry']['max_dd']:6.1%} {r['carry_time_in']:8.0%} | "
              f"{r['carry_always']['ann_return']:13.1%}")

    print("\nB) CONTRARIAN FUNDING SIGNAL  (1x perp, funding + costs included)\n")
    print(f"{'coin':4} {'period':8} {'ann.ret':>8} {'sharpe':>7} {'maxDD':>6} {'time in':>8} {'trades':>6} "
          f"{'IC':>6} {'IC t':>5} | {'B&H ret':>8} {'B&H shp':>7}")
    for r in rows:
        print(f"{r['coin']:4} {r['period']:8} {r['contra']['ann_return']:8.1%} {r['contra']['sharpe']:7.2f} "
              f"{r['contra']['max_dd']:6.1%} {r['contra_time_in']:8.0%} {r['contra_trades']:6d} "
              f"{r['ic']:6.2f} {r['ic_t']:5.1f} | {r['buy_hold']['ann_return']:8.1%} {r['buy_hold']['sharpe']:7.2f}")

    print("\nVERDICT (works = dev Sharpe >= 0.5 AND holdout Sharpe > 0)")
    for coin in COINS:
        d, h = [r for r in rows if r["coin"] == coin]
        for name in ("carry", "contra"):
            ok = d[name]["sharpe"] >= 0.5 and h[name]["sharpe"] > 0
            print(f"  {name:6} {coin}: dev {d[name]['sharpe']:5.2f}  holdout {h[name]['sharpe']:5.2f}  "
                  f"-> {'WORKS' if ok else 'no'}")

    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    pd.json_normalize(rows).to_csv(out / "funding_research.csv", index=False)


if __name__ == "__main__":
    main()
