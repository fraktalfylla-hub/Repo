"""Out-of-sample check of the squeeze breakout (structural_research.py test C) on NEW coins.

Rules unchanged: 10-day realised vol in the lowest 10 % of the past 365 days -> trade the
first break of the last 5 days' high/low within the next 5 days; stop at the other side;
exit at the close 10 days after entry. One position per coin at a time.

Daily Hyperliquid candles, so on the entry day the order of high/low is unknown: if the day
touches both sides of the range it counts as a loss (stricter than the 1h test). Calibration:
BTC/ETH/SOL are also run on daily bars and compared with the 1h result.
Universe (fixed in advance): every coin except BTC/ETH/SOL with >= 730 days of data and median
daily dollar volume >= 5 M$. Delisted coins are included.
Costs per side: taker 0.055 % + slippage 0.05 % (0.02 % for BTC/ETH/SOL).
"Works": mean R > 0 with t >= 2, t computed on calendar-month averages (coins are correlated),
AND mean R > 0 in the last 365 days.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAKER = 0.00055
MAJORS = ("BTC", "ETH", "SOL")


def squeeze_trades(d: pd.DataFrame, slip: float) -> list[tuple]:
    o, h, l, c = (d[k].to_numpy() for k in ("open", "high", "low", "close"))
    lr = np.log(d["close"]).diff()
    pct = lr.rolling(10).std().rolling(365).rank(pct=True).to_numpy()
    rh, rl = d["high"].rolling(5).max().to_numpy(), d["low"].rolling(5).min().to_numpy()
    out, t, n = [], 0, len(d)
    while t < n - 1:
        if not (pct[t] <= 0.10):
            t += 1
            continue
        hi, lo = rh[t], rl[t]
        done = False
        for j in range(t + 1, min(t + 6, n)):
            up, dn = h[j] >= hi, l[j] <= lo
            if not (up or dn):
                continue
            if up and dn:
                d_, entry, px = 1, max(o[j], hi) * (1 + slip), lo * (1 - slip)
                k = j
            else:
                d_ = 1 if up else -1
                entry = (max(o[j], hi) if up else min(o[j], lo)) * (1 + d_ * slip)
                stop = lo if up else hi
                px, k = None, min(j + 10, n - 1)
                for m in range(j + 1, min(j + 11, n)):
                    if (d_ > 0 and l[m] <= stop) or (d_ < 0 and h[m] >= stop):
                        px = (min(o[m], stop) if d_ > 0 else max(o[m], stop)) * (1 - d_ * slip)
                        k = m
                        break
                if px is None:
                    px = c[k] * (1 - d_ * slip)
            stop_px = lo if d_ > 0 else hi
            net = d_ * (px - entry) - TAKER * (entry + px)
            out.append((d.index[j], net / abs(entry - stop_px)))
            t, done = k + 1, True
            break
        if not done:
            t += 6
    return out


def summarize(tr: pd.DataFrame, h0) -> dict:
    m = tr.groupby(tr.time.dt.tz_localize(None).dt.to_period("M"))["R"].mean()
    t_m = m.mean() / m.std(ddof=1) * np.sqrt(len(m)) if len(m) > 2 else np.nan
    hold = tr[tr.time >= h0]["R"]
    return {"n": len(tr), "mean": tr.R.mean(), "win": (tr.R > 0).mean(), "t_month": t_m,
            "hold_n": len(hold), "hold_mean": hold.mean() if len(hold) else np.nan}


def main():
    df = pd.read_csv(ROOT / "data/hl_candles_1d.csv", parse_dates=["date"])
    h0 = df.date.max() - pd.Timedelta(days=365)
    per_coin, rows = {}, []
    for coin, g in df.groupby("coin"):
        g = g.set_index("date").sort_index()
        if coin not in MAJORS and (len(g) < 730 or g.dollar_volume.median() < 5e6):
            continue
        tr = squeeze_trades(g, 0.0002 if coin in MAJORS else 0.0005)
        if tr:
            per_coin[coin] = pd.DataFrame(tr, columns=["time", "R"]).assign(coin=coin)

    print(f"Data to {df.date.max().date()}, holdout from {h0.date()}\n")
    print("Calibration, BTC/ETH/SOL on daily bars (1h test had dev +0.34 / +0.14 / -0.04 R):")
    for coin in MAJORS:
        s = summarize(per_coin[coin], h0)
        print(f"  {coin}: n {s['n']:3d}  mean {s['mean']:+.3f} R  win {s['win']:.0%}")

    new = pd.concat([v for k, v in per_coin.items() if k not in MAJORS], ignore_index=True)
    s = summarize(new, h0)
    print(f"\nNEW COINS ({new.coin.nunique()} coins, {len(new)} trades, "
          f"{len(new) / ((new.time.max() - new.time.min()).days / 365):.0f} trades/yr in total)")
    print(f"  mean {s['mean']:+.3f} R per trade, win {s['win']:.0%}, t (monthly) {s['t_month']:+.2f}")
    print(f"  last 365 days: n {s['hold_n']}, mean {s['hold_mean']:+.3f} R")
    ok = s["mean"] > 0 and s["t_month"] >= 2 and s["hold_mean"] > 0
    print(f"  VERDICT: {'WORKS' if ok else 'does not work'}")
    print("\nPer year (new coins):")
    print(new.groupby(new.time.dt.year)["R"].agg(["count", "mean"]).round(3).to_string())
    by = new.groupby("coin")["R"].agg(["count", "mean"])
    print(f"\nCoins with positive mean: {(by['mean'] > 0).sum()} of {len(by)}")
    new.to_csv(ROOT / "results/squeeze_oos_trades.csv", index=False)


if __name__ == "__main__":
    main()
