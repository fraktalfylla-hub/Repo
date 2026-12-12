"""Structural / event angles not tested before. Pre-registered; 1h Coinbase candles BTC/ETH/SOL.

A  gap     "CME gap": weekend move between CME's Friday close (16:00 Chicago) and Sunday reopen
           (17:00 Chicago). If |gap| >= 1 %: trade back toward the Friday price at the reopen.
           Target = Friday price (limit, maker), stop the same distance the other way (1:1),
           max 5 days. Pure chance ~50 % hit rate.
B  extreme After a UTC day with a move >= 2.5 sigma (sigma = sd of the previous 30 daily returns):
           crash -> long, spike -> short at the next day's open. Stop 2 sigma, exit after 3 days.
           Rationale: liquidation cascades overshoot.
C  squeeze When 10-day realised vol is in the lowest 10 % of the past year: trade the first break
           of the last 5 days' range within the next 5 days. Stop = other side of the range,
           exit after 10 days. Rationale: calm periods are followed by large moves.
D  pairs   ETH/BTC, SOL/BTC, SOL/ETH: z-score of the log price ratio vs its 30-day mean/sd.
           |z| >= 2 -> long the laggard, short the leader (equal notional) at the daily close.
           Exit when z crosses 0 or after 15 days. Return per unit notional per leg.

Costs per side: taker 0.055 % + slippage 0.02 % (target limit orders: maker 0.02 %).
A bar touching stop and target counts as a draw. Breakout bar touching both sides = loss.
Development = before the last 365 days, holdout = the last 365 days.
"Works" (fixed in advance): dev mean > 0 with t >= 2 AND holdout mean > 0.
About 20 variants are tested, so ~1 may pass the dev bar by chance: the holdout decides.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bot.data import load_csv  # noqa: E402

TAKER, MAKER, SLIP = 0.00055, 0.0002, 0.0002
COINS = {"BTC": "data/coinbaseexchange_BTCUSD_1h.csv", "ETH": "data/coinbaseexchange_ETHUSD_1h.csv",
         "SOL": "data/coinbaseexchange_SOLUSD_1h.csv"}
HOLDOUT_DAYS = 365


def walk(o, h, l, c, start, d, entry, stop, target, max_bars):
    """Hold from bar `start` (all of it after entry). Returns (R, pct) net of costs."""
    risk = abs(entry - stop)
    end = min(start + max_bars, len(c))
    exit_px, cost = None, TAKER
    for j in range(start, end):
        hs = l[j] <= stop if d > 0 else h[j] >= stop
        ht = target is not None and (h[j] >= target if d > 0 else l[j] <= target)
        if hs and ht:
            exit_px, cost = entry, TAKER                       # order unknown: draw
            break
        if hs:
            px = (min(o[j], stop) if d > 0 else max(o[j], stop)) if j > start else stop
            exit_px, cost = px * (1 - d * SLIP), TAKER
            break
        if ht:
            exit_px, cost = target, MAKER
            break
    if exit_px is None:
        exit_px = c[end - 1] * (1 - d * SLIP)
    net = d * (exit_px - entry) - TAKER * entry - cost * exit_px
    return net / risk, net / entry, end if exit_px is None else j


def daily(df):
    return df.resample("1D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()


def test_gap(df):
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    ct = df.index.tz_convert("America/Chicago")
    fri = np.flatnonzero((ct.day_of_week == 4) & (ct.hour == 16))
    sun = np.flatnonzero((ct.day_of_week == 6) & (ct.hour == 17))
    out = []
    for fi in fri:
        k = np.searchsorted(sun, fi)
        if k >= len(sun) or sun[k] - fi > 60:
            continue
        si = sun[k]
        F, S = o[fi], o[si]
        gap = S / F - 1
        if abs(gap) < 0.01:
            continue
        d = -np.sign(gap)
        entry = S * (1 + d * SLIP)
        stop = entry - d * abs(S - F)
        r, p, _ = walk(o, h, l, c, si, d, entry, stop, F, 120)
        out.append((df.index[si], "fade" if True else "", r, p))
    return pd.DataFrame(out, columns=["time", "side", "R", "pct"])


def test_extreme(df):
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    d1 = daily(df)
    lr = np.log(d1["close"]).diff()
    sig = lr.rolling(30).std().shift(1)
    out, free_from = [], df.index[0]
    for day, x, s in zip(d1.index, lr, sig):
        if not (np.isfinite(x) and np.isfinite(s)) or abs(x) < 2.5 * s:
            continue
        t0 = day + pd.Timedelta(days=1)
        if t0 < free_from:
            continue
        i = df.index.searchsorted(t0)
        if i >= len(df) - 72 or df.index[i] != t0:
            continue
        d = 1 if x < 0 else -1
        entry = o[i] * (1 + d * SLIP)
        stop = entry * (1 - d * 2 * s)
        r, p, j = walk(o, h, l, c, i, d, entry, stop, None, 72)
        out.append((t0, "long after crash" if d > 0 else "short after spike", r, p))
        free_from = df.index[min(j, len(df) - 1)]
    return pd.DataFrame(out, columns=["time", "side", "R", "pct"])


def test_squeeze(df):
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    d1 = daily(df)
    rv = np.log(d1["close"]).diff().rolling(10).std()
    pct = rv.rolling(365).rank(pct=True)
    rh, rl = d1["high"].rolling(5).max(), d1["low"].rolling(5).min()
    out, free_from = [], df.index[0]
    for day in d1.index[pct.to_numpy() <= 0.10]:
        t0 = day + pd.Timedelta(days=1)
        if t0 < free_from:
            continue
        hi, lo = rh.loc[day], rl.loc[day]
        a, b = df.index.searchsorted(t0), df.index.searchsorted(t0 + pd.Timedelta(days=5))
        for j in range(a, min(b, len(df) - 1)):
            up, dn = h[j] >= hi, l[j] <= lo
            if not (up or dn):
                continue
            if up and dn:                                     # both sides in one bar: a loss
                entry = max(o[j], hi) * (1 + SLIP)
                net = (lo * (1 - SLIP) - entry) - TAKER * (entry + lo)
                out.append((df.index[j], "breakout", net / (entry - lo), net / entry))
                free_from = df.index[j + 1]
                break
            d = 1 if up else -1
            entry = (max(o[j], hi) if up else min(o[j], lo)) * (1 + d * SLIP)
            stop = lo if up else hi
            if (up and l[j] <= stop) or (dn and h[j] >= stop):  # stopped in the entry bar
                net = d * (stop * (1 - d * SLIP) - entry) - TAKER * (entry + stop)
                r, p, k = net / abs(entry - stop), net / entry, j
            else:
                r, p, k = walk(o, h, l, c, j + 1, d, entry, stop, None, 240)
            out.append((df.index[j], "breakout", r, p))
            free_from = df.index[min(k, len(df) - 1)]
            break
        else:
            free_from = df.index[min(b, len(df) - 1)]
    return pd.DataFrame(out, columns=["time", "side", "R", "pct"])


def test_pair(da, db):
    px = pd.concat([da["close"], db["close"]], axis=1, keys=["a", "b"], sort=True).dropna()
    r = np.log(px["a"] / px["b"])
    z = ((r - r.rolling(30).mean()) / r.rolling(30).std()).to_numpy()
    a, b = px["a"].to_numpy(), px["b"].to_numpy()
    out, t = [], 30
    while t < len(px) - 1:
        if not np.isfinite(z[t]) or abs(z[t]) < 2:
            t += 1
            continue
        d = -np.sign(z[t])                                    # +1: long a / short b
        k = t + 1
        while k < min(t + 15, len(px) - 1) and z[k] * z[t] > 0:
            k += 1
        ret = d * (a[k] / a[t] - 1) - d * (b[k] / b[t] - 1) - 4 * (TAKER + SLIP)
        out.append((px.index[t], "relative value", np.nan, ret))
        t = k + 1
    return pd.DataFrame(out, columns=["time", "side", "R", "pct"])


def stats(x):
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return n, np.nan, np.nan, np.nan
    sd = x.std(ddof=1)
    return n, x.mean(), x.mean() / sd * np.sqrt(n) if sd > 0 else 0.0, (x > 0).mean()


def main():
    data = {k: load_csv(ROOT / p) for k, p in COINS.items()}
    h0 = min(df.index[-1] for df in data.values()) - pd.Timedelta(days=HOLDOUT_DAYS)
    tests = []
    for coin, df in data.items():
        tests += [("A gap", coin, test_gap(df)), ("B extreme", coin, test_extreme(df)),
                  ("C squeeze", coin, test_squeeze(df))]
    d = {k: daily(v) for k, v in data.items()}
    for a, b in (("ETH", "BTC"), ("SOL", "BTC"), ("SOL", "ETH")):
        tests.append(("D pairs", f"{a}/{b}", test_pair(d[a], d[b])))

    print(f"Holdout from {h0.date()}. Unit: R per trade (A-C), % per trade per leg (D). Costs included.\n")
    print(f"{'test':10} {'market':8} {'side':18} | {'dev n':>5} {'mean':>7} {'t':>5} {'win':>4} | "
          f"{'hold n':>6} {'mean':>7} {'win':>4} | {'trades/yr':>9} verdict")
    rows = []
    for name, mkt, t in tests:
        if t.empty:
            continue
        col = "pct" if name.startswith("D") else "R"
        years = (t.time.max() - t.time.min()).days / 365 or 1
        for side, g in t.groupby("side"):
            dn, dm, dt, dw = stats(g.loc[g.time < h0, col].to_numpy())
            hn, hm, _, hw = stats(g.loc[g.time >= h0, col].to_numpy())
            ok = dm > 0 and dt >= 2 and hm > 0
            fmt = (lambda v: f"{v:7.2%}") if col == "pct" else (lambda v: f"{v:7.3f}")
            print(f"{name:10} {mkt:8} {side:18} | {dn:5d} {fmt(dm)} {dt:5.1f} {dw:4.0%} | {hn:6d} {fmt(hm)} "
                  f"{hw:4.0%} | {len(g) / years:9.1f} {'WORKS' if ok else ''}")
            rows.append({"test": name, "market": mkt, "side": side, "dev_n": dn, "dev_mean": dm, "dev_t": dt,
                         "dev_win": dw, "hold_n": hn, "hold_mean": hm, "hold_win": hw, "works": ok})
    pd.DataFrame(rows).to_csv(ROOT / "results/structural_research.csv", index=False)


if __name__ == "__main__":
    main()
