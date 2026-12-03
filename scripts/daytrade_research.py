"""Day-trading research on 15-minute candles. Pre-registered: parameters are FIXED below,
nothing is optimised. Every position is closed the same day. Long and short allowed.

Strategies
  orb    Opening range breakout around the US stock open. Range = 09:30-10:30 New York
         time (Mon-Fri). Trade the first break of the range until 16:00 NY.
         Stop = the other side of the range.
  asia   Asia-range breakout at the London open. Range = 00:00-07:00 UTC. Trade the
         first break 07:00-16:00 UTC. Stop = the other side of the range.
  vwap   Fade large deviations from the day's VWAP (from 00:00 UTC). From 02:00 UTC, if a
         15m close is > 3 ATR(14) from VWAP, enter against it at the next open.
         Stop 1.5 ATR, exit at VWAP, otherwise at 22:00 UTC.
One trade per day per strategy; no re-entry after a stop.

Execution (conservative): stop/breakout orders fill at the level or worse (gaps at the
open); if a bar touches entry and stop, or both sides of the range, it counts as a loss.
Costs per side: taker 0.055 % + slippage 0.02 %.

Results are in R (1 R = the distance from entry to stop). Development = before the last
365 days; holdout = the last 365 days.
"Works" (fixed in advance): dev average R > 0 with t-stat >= 2, AND holdout average R > 0.

Also simulates the HyroTrader $5K trial (+5 % in 7 days, -5 % daily of start, -10 % max,
>= 5 trading days, best day <= 40 % of target) with fixed risk per trade.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bot.data import load_csv  # noqa: E402

FEE, SLIP = 0.00055, 0.0002
HOLDOUT_DAYS = 365
COINS = {"BTC": "data/coinbaseexchange_BTCUSD_15m.csv", "ETH": "data/coinbaseexchange_ETHUSD_15m.csv"}


def _r(side, entry, exit_, stop):
    """Net result in R, fees included. entry/exit already include slippage."""
    risk = abs(entry - stop)
    gross = side * (exit_ - entry)
    fees = FEE * (entry + exit_)
    return (gross - fees) / risk, gross / risk


def breakout_day(rh, rl, o, h, l, c):
    """First break of [rl, rh] within the window; stop at the other side; exit at the end."""
    if not (rh > rl):
        return None
    side = 0
    for i in range(len(o)):
        if side == 0:
            up, dn = h[i] >= rh, l[i] <= rl
            if up and dn:                                   # both sides in one bar: assume a loss
                entry = max(o[i], rh) * (1 + SLIP)
                return _r(1, entry, rl * (1 - SLIP), rl)
            if up:
                side, entry, stop = 1, max(o[i], rh) * (1 + SLIP), rl
                if entry <= stop:
                    return None
                if l[i] <= stop:
                    return _r(1, entry, stop * (1 - SLIP), stop)
            elif dn:
                side, entry, stop = -1, min(o[i], rl) * (1 - SLIP), rh
                if entry >= stop:
                    return None
                if h[i] >= stop:
                    return _r(-1, entry, stop * (1 + SLIP), stop)
            continue
        if side > 0 and l[i] <= stop:
            return _r(1, entry, min(o[i], stop) * (1 - SLIP), stop)
        if side < 0 and h[i] >= stop:
            return _r(-1, entry, max(o[i], stop) * (1 + SLIP), stop)
    if side == 0:
        return None
    return _r(side, entry, c[-1] * (1 - side * SLIP), stop)


def run_breakout(df, tz, range_from, range_to, exit_at, weekdays_only):
    local = df.tz_convert(tz)
    t = local.index.hour * 60 + local.index.minute
    out = []
    for day, g in local.groupby(local.index.date):
        if weekdays_only and pd.Timestamp(day).weekday() >= 5:
            continue
        tt = t[local.index.date == day]
        rng = g[(tt >= range_from) & (tt < range_to)]
        win = g[(tt >= range_to) & (tt < exit_at)]
        if len(rng) < (range_to - range_from) // 15 or len(win) < 4:
            continue
        res = breakout_day(rng["high"].max(), rng["low"].min(), win["open"].to_numpy(),
                           win["high"].to_numpy(), win["low"].to_numpy(), win["close"].to_numpy())
        if res is not None:
            out.append((pd.Timestamp(day), *res))
    return out


def run_vwap(df, dev_atr=3.0, stop_atr=1.5, start=2 * 60, end=22 * 60):
    prev_c = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - prev_c).abs(), (df["low"] - prev_c).abs()], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    tp = (df["high"] + df["low"] + df["close"]) / 3
    day = df.index.normalize()
    vwap = (tp * df["volume"]).groupby(day).cumsum() / df["volume"].groupby(day).cumsum()
    t = df.index.hour * 60 + df.index.minute
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    a, v, tm = atr.to_numpy(), vwap.to_numpy(), np.asarray(t)
    days = day.to_numpy()
    out, i, n = [], 0, len(df)
    traded = None
    while i < n - 1:
        if days[i] != traded and start <= tm[i] < end - 15 and np.isfinite(a[i]) and a[i] > 0 \
                and abs(c[i] - v[i]) > dev_atr * a[i] and days[i + 1] == days[i]:
            side = -1 if c[i] > v[i] else 1
            j = i + 1
            entry = o[j] * (1 + side * SLIP)
            stop = entry - side * stop_atr * a[i]
            res = None
            while j < n and days[j] == days[i] and tm[j] < end:
                target = v[j - 1]
                if (side > 0 and l[j] <= stop) or (side < 0 and h[j] >= stop):
                    px = (min(o[j], stop) if side > 0 else max(o[j], stop)) * (1 - side * SLIP)
                    res = _r(side, entry, px, stop)
                    break
                if (side > 0 and h[j] >= target) or (side < 0 and l[j] <= target):
                    res = _r(side, entry, target * (1 - side * SLIP), stop)
                    break
                j += 1
            if res is None:
                j = min(j, n) - 1
                res = _r(side, entry, c[j] * (1 - side * SLIP), stop)
            out.append((pd.Timestamp(days[i]), *res))
            traded = days[i]
            i = j + 1
            continue
        i += 1
    return out


def summary(r: np.ndarray, gross: np.ndarray) -> dict:
    n = len(r)
    if n < 2:
        return {"n": n}
    sd = r.std(ddof=1)
    return {"n": n, "avg_R": r.mean(), "t": r.mean() / sd * np.sqrt(n) if sd > 0 else 0.0,
            "win": (r > 0).mean(), "gross_R": gross.mean(), "cost_R": gross.mean() - r.mean(),
            "total_R": r.sum()}


def hyro(trades: pd.DataFrame, risk: float, days=7, target=0.05, daily=0.05, maxloss=0.10,
         min_days=5, share=0.4) -> dict:
    """Fixed-fractional of the starting balance. One window starting on every calendar day."""
    by_day = trades.groupby("date")["R"].sum()
    all_days = pd.date_range(trades["date"].min(), trades["date"].max(), freq="D")
    daily_r = by_day.reindex(all_days, fill_value=0.0)
    traded = trades.groupby("date").size().reindex(all_days, fill_value=0) > 0
    res = {"pass": 0, "fail": 0, "no": 0}
    for s in range(len(all_days) - days):
        eq, best, tdays, outcome = 0.0, -np.inf, 0, "no"
        for k in range(s, s + days):
            pnl = daily_r.iloc[k] * risk
            # worst case inside the day: a full loss on the day's trade before any win
            if min(pnl, -risk if traded.iloc[k] else 0.0) <= -daily or eq + min(pnl, 0) <= -maxloss:
                outcome = "fail"
                break
            eq += pnl
            tdays += int(traded.iloc[k])
            best = max(best, pnl)
            if eq >= target and tdays >= min_days and best <= share * max(target, eq):
                outcome = "pass"
                break
        res[outcome] += 1
    total = sum(res.values())
    return {k: v / total for k, v in res.items()}


def main():
    rows, all_trades = [], {}
    for coin, path in COINS.items():
        df = load_csv(ROOT / path)
        strategies = {
            "orb": run_breakout(df, "America/New_York", 9 * 60 + 30, 10 * 60 + 30, 16 * 60, True),
            "asia": run_breakout(df, "UTC", 0, 7 * 60, 16 * 60, False),
            "vwap": run_vwap(df),
        }
        h0 = (df.index[-1] - pd.Timedelta(days=HOLDOUT_DAYS)).tz_localize(None).normalize()
        for name, tr in strategies.items():
            t = pd.DataFrame(tr, columns=["date", "R", "gross"])
            t["date"] = pd.to_datetime(t["date"]).dt.tz_localize(None)
            all_trades[(name, coin)] = t
            for period, m in (("dev", t["date"] < h0), ("holdout", t["date"] >= h0)):
                rows.append({"strategy": name, "coin": coin, "period": period,
                             **summary(t.loc[m, "R"].to_numpy(), t.loc[m, "gross"].to_numpy())})

    tbl = pd.DataFrame(rows)
    print("RESULTS PER TRADE (R = risk to the stop; costs included)\n")
    print(f"{'strategy':8} {'coin':4} {'period':8} {'trades':>6} {'avg R':>7} {'t-stat':>7} {'win %':>6} "
          f"{'R before costs':>15} {'costs in R':>11} {'total R':>8}")
    for r in rows:
        print(f"{r['strategy']:8} {r['coin']:4} {r['period']:8} {r['n']:6d} {r['avg_R']:7.3f} {r['t']:7.2f} "
              f"{r['win']:6.0%} {r['gross_R']:15.3f} {r['cost_R']:11.3f} {r['total_R']:8.1f}")

    print("\nVERDICT (works = dev avg R > 0 with t >= 2 AND holdout avg R > 0)")
    for (name, coin) in all_trades:
        d = tbl[(tbl.strategy == name) & (tbl.coin == coin) & (tbl.period == "dev")].iloc[0]
        h = tbl[(tbl.strategy == name) & (tbl.coin == coin) & (tbl.period == "holdout")].iloc[0]
        ok = d["avg_R"] > 0 and d["t"] >= 2 and h["avg_R"] > 0
        print(f"  {name:5} {coin}: dev {d['avg_R']:+.3f} R (t {d['t']:+.1f})  holdout {h['avg_R']:+.3f} R  -> "
              f"{'WORKS' if ok else 'no'}")

    print("\nHYROTRADER $5K TRIAL, all 7-day windows, whole period (pass / fail / not passed in time)")
    print(f"{'strategy':8} {'coin':4} " + " ".join(f"{f'risk {r:.1%}':>20}" for r in (0.005, 0.01, 0.015, 0.02, 0.025)))
    for (name, coin), t in all_trades.items():
        cells = []
        for risk in (0.005, 0.01, 0.015, 0.02, 0.025):
            o = hyro(t, risk)
            cells.append(f"{o['pass']:5.0%}/{o['fail']:4.0%}/{o['no']:4.0%}")
        print(f"{name:8} {coin:4} " + " ".join(f"{c:>20}" for c in cells))

    (ROOT / "results").mkdir(exist_ok=True)
    tbl.to_csv(ROOT / "results/daytrade_research.csv", index=False)


if __name__ == "__main__":
    main()
