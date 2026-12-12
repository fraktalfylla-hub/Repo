"""Derivatives positioning: liquidations, open interest, long/short ratio. Pre-registered.

Data: data/coinalyze/<COIN>.csv (scripts/fetch_coinalyze.py), daily, 19 large perps, Nov 2022 ->.
Prices = Binance USDT perp. OI and liquidations summed over Binance + Bybit + OKX.
Signals use day t's data; trades open at day t+1's open (00:00 UTC). The unfinished current
day is dropped. sigma = sd of the previous 30 daily log returns. Percentiles = rank within
the trailing 180 days (today included). OI is measured in coins (USD OI / price), so price
moves do not count as new positions.

T1 flush     Contrarian after a liquidation wave.
             long liquidations / yesterday's OI >= 95th percentile -> LONG
             short liquidations / yesterday's OI >= 95th percentile -> SHORT
             Exit at the close 3 days later, stop 2 sigma.
T2 crowd     Contrarian against a crowded side that keeps adding positions.
             long/short account ratio >= 90th pct AND 3-day OI change >= 80th pct -> SHORT
             long/short account ratio <= 10th pct AND 3-day OI change >= 80th pct -> LONG
             Exit at the close 5 days later, stop 2 sigma.
T3 oi_xs     Weekly, Monday open: rank the 19 coins by 7-day OI change. Long the 5 with the
             largest decrease, short the 5 with the largest increase, equal weight, 7 days.
One position per coin at a time (T1, T2). Daily bars: a stop fills at the stop, or at the
open if the day opens beyond it.
Costs per side: taker 0.055 % + slippage 0.02 % (BTC, ETH) or 0.05 % (others).
Development = before the last 365 days; holdout = the last 365 days.
"Works" (fixed in advance): dev mean > 0 with t >= 2 AND holdout mean > 0.
T1/T2: R per trade pooled over coins, t from calendar-month averages (coins are correlated).
T3: weekly long-short return, t from weekly returns.
5 variants are tested.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAKER = 0.00055
PCT_WIN = 180


def slip(coin):
    return 0.0002 if coin in ("BTC", "ETH") else 0.0005


def load() -> dict[str, pd.DataFrame]:
    out = {}
    for f in sorted((ROOT / "data/coinalyze").glob("*.csv")):
        d = pd.read_csv(f, index_col=0, parse_dates=True).iloc[:-1]          # drop unfinished day
        d = d[d.index >= d["oi"].first_valid_index()].copy()
        lr = np.log(d["close"]).diff()
        d["sigma"] = lr.rolling(30).std()
        d["oi_coins"] = d["oi"] / d["close"]
        prev_oi = d["oi"].shift(1)
        pr = lambda s: s.rolling(PCT_WIN).rank(pct=True)                      # noqa: E731
        d["p_liq_long"] = pr(d["liq_long"] / prev_oi)
        d["p_liq_short"] = pr(d["liq_short"] / prev_oi)
        d["p_ls"] = pr(d["ls_ratio"])
        d["p_oi3"] = pr(d["oi_coins"].pct_change(3))
        out[f.stem] = d
    return out


def trade(d, t, side, hold, coin):
    """Signal on row t; enter at the open of row t+1; exit at the close of row t+hold or at the stop."""
    o, h, l, c = (d[k].to_numpy() for k in ("open", "high", "low", "close"))
    s = slip(coin)
    entry = o[t + 1] * (1 + side * s)
    stop = entry * (1 - side * 2 * d["sigma"].iloc[t])
    last = min(t + hold, len(d) - 1)
    exit_px, k = None, last
    for j in range(t + 1, last + 1):
        if (side > 0 and l[j] <= stop) or (side < 0 and h[j] >= stop):
            gap = o[j] if j > t + 1 else stop
            exit_px = (min(gap, stop) if side > 0 else max(gap, stop)) * (1 - side * s)
            k = j
            break
    if exit_px is None:
        exit_px = c[last] * (1 - side * s)
    net = side * (exit_px - entry) - TAKER * (entry + exit_px)
    return net / abs(entry - stop), k


def event_test(data, rules, hold):
    rows = []
    for coin, d in data.items():
        free = 0
        for t in range(len(d) - 1):
            if t < free or not np.isfinite(d["sigma"].iloc[t]):
                continue
            for label, side, cond in rules:
                if cond(d.iloc[t]):
                    r, k = trade(d, t, side, hold, coin)
                    rows.append((d.index[t + 1], coin, label, r))
                    free = k + 1
                    break
    return pd.DataFrame(rows, columns=["time", "coin", "label", "R"])


def oi_xs(data):
    close = pd.DataFrame({c: d["close"] for c, d in data.items()})
            # Monday 00:00 open = Sunday close, so use close-to-close weeks ending Sunday
    oi = pd.DataFrame({c: d["oi_coins"] for c, d in data.items()})
    sundays = close.index[close.index.day_of_week == 6]
    rows = []
    for a, b in zip(sundays[:-1], sundays[1:]):
        chg = (oi.loc[a] / oi.shift(7).loc[a] - 1).dropna()
        if len(chg) < 15:
            continue
        ranked = chg.sort_values()
        longs, shorts = ranked.index[:5], ranked.index[-5:]
        ret = close.loc[b] / close.loc[a] - 1
        cost = lambda cs: np.mean([2 * (TAKER + slip(c)) for c in cs])        # noqa: E731
        r = ret[longs].mean() - ret[shorts].mean() - cost(longs) - cost(shorts)
        rows.append((b, r))
    return pd.DataFrame(rows, columns=["time", "ret"])


def t_monthly(x: pd.DataFrame, col: str) -> float:
    m = x.groupby(x.time.dt.tz_localize(None).dt.to_period("M"))[col].mean()
    return m.mean() / m.std(ddof=1) * np.sqrt(len(m)) if len(m) > 2 and m.std() > 0 else np.nan


def main():
    data = load()
    end = min(d.index[-1] for d in data.values())
    h0 = end - pd.Timedelta(days=365)
    print(f"{len(data)} coins, data to {end.date()}, holdout from {h0.date()}\n")

    t1 = event_test(data, [("T1 flush LONG after long liquidations", 1, lambda r: r.p_liq_long >= 0.95),
                           ("T1 flush SHORT after short liquidations", -1, lambda r: r.p_liq_short >= 0.95)], 3)
    t2 = event_test(data, [("T2 crowd SHORT crowded longs", -1, lambda r: r.p_ls >= 0.90 and r.p_oi3 >= 0.80),
                           ("T2 crowd LONG crowded shorts", 1, lambda r: r.p_ls <= 0.10 and r.p_oi3 >= 0.80)], 5)
    print(f"{'variant':42} | {'dev n':>5} {'mean R':>7} {'t(mo)':>6} {'win':>4} | {'hold n':>6} {'mean R':>7} "
          f"{'win':>4} | {'coins +':>7} verdict")
    rows = []
    for label, g in pd.concat([t1, t2]).groupby("label", sort=False):
        dv, ho = g[g.time < h0], g[g.time >= h0]
        t = t_monthly(dv, "R")
        ok = dv.R.mean() > 0 and t >= 2 and ho.R.mean() > 0
        pos = (g.groupby("coin").R.mean() > 0).sum()
        print(f"{label:42} | {len(dv):5d} {dv.R.mean():+7.3f} {t:+6.2f} {(dv.R > 0).mean():4.0%} | {len(ho):6d} "
              f"{ho.R.mean():+7.3f} {(ho.R > 0).mean():4.0%} | {pos:3d}/{g.coin.nunique():<3d} "
              f"{'WORKS' if ok else ''}")
        rows.append({"variant": label, "dev_n": len(dv), "dev_mean": dv.R.mean(), "dev_t": t,
                     "hold_n": len(ho), "hold_mean": ho.R.mean(), "works": ok})

    w = oi_xs(data)
    dv, ho = w[w.time < h0], w[w.time >= h0]
    t = dv.ret.mean() / dv.ret.std(ddof=1) * np.sqrt(len(dv))
    ok = dv.ret.mean() > 0 and t >= 2 and ho.ret.mean() > 0
    ann = lambda s: (1 + s).prod() ** (52 / len(s)) - 1                       # noqa: E731
    print(f"{'T3 oi_xs long OI-drop / short OI-surge':42} | {len(dv):5d} weeks {ann(dv.ret):+7.1%}/yr t {t:+.2f} | "
          f"{len(ho):3d} weeks {ann(ho.ret):+7.1%}/yr | {'WORKS' if ok else ''}")
    rows.append({"variant": "T3 oi_xs", "dev_n": len(dv), "dev_mean": dv.ret.mean(), "dev_t": t,
                 "hold_n": len(ho), "hold_mean": ho.ret.mean(), "works": ok})
    pd.DataFrame(rows).to_csv(ROOT / "results/positioning_research.csv", index=False)


if __name__ == "__main__":
    main()
