"""Scheduled macro events vs BTC/ETH, 15m candles. Pre-registered.

Events: FOMC rate decisions (statement 14:00 New York time on the last meeting day),
parsed from the Fed's own calendar page (data/events/fomc.htm). Notation votes excluded.

Tests (fixed in advance), T = the release time:
  vol      mean |return| T -> T+1h, vs the same weekday and clock time on non-event days
  follow   enter at the close of the first 15m bar after T, in its direction; stop at the
           other end of that bar; exit at T+4h. Taker 0.055 % + 0.02 % slippage per side.
  fade     the opposite of follow, same risk distance and exit
  drift    long from T-24h to T-15m, net of a round trip; vs all 24h windows at that clock time
"Works": dev t >= 2 AND holdout mean > 0 (holdout = the last 365 days).
Samples are small (8 decisions a year), so only a large effect could show up.
"""
from __future__ import annotations

import html
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bot.data import load_csv  # noqa: E402

COST = 2 * (0.00055 + 0.0002)
MONTHS = {m: i for i, m in enumerate(["January", "February", "March", "April", "May", "June", "July", "August",
                                      "September", "October", "November", "December"], 1)}
ABBR = {m[:3]: i for m, i in MONTHS.items()}
COINS = {"BTC": "data/coinbaseexchange_BTCUSD_15m.csv", "ETH": "data/coinbaseexchange_ETHUSD_15m.csv"}


def fomc_times() -> list[pd.Timestamp]:
    s = (ROOT / "data/events/fomc.htm").read_text(encoding="utf-8")
    out = []
    for m in re.finditer(r'<h4><a id="\d+">(\d{4}) FOMC Meetings</a></h4>(.*?)(?=<h4><a id="\d+">\d{4} FOMC Meetings|$)', s, re.S):
        year = int(m.group(1))
        for mm in re.finditer(r'fomc-meeting__month[^>]*><strong>([^<]+)</strong>.*?fomc-meeting__date[^>]*>([^<]+)<',
                              m.group(2), re.S):
            month, date = html.unescape(mm.group(1)).strip(), html.unescape(mm.group(2)).strip()
            if "notation" in date or "unscheduled" in date:
                continue
            last_day = int(re.findall(r"\d+", date)[-1])
            mon = MONTHS.get(month) or ABBR[month.split("/")[-1][:3]]
            out.append(pd.Timestamp(year=year, month=mon, day=last_day, hour=14, tz="America/New_York").tz_convert("UTC"))
    return sorted(out)


def stats(x: np.ndarray) -> dict:
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return {"n": n, "mean": np.nan, "t": np.nan}
    sd = x.std(ddof=1)
    return {"n": n, "mean": x.mean(), "t": x.mean() / sd * np.sqrt(n) if sd > 0 else 0.0}


def at(df, ts):
    i = df.index.searchsorted(ts)
    return i if i < len(df) and df.index[i] == ts else None


def follow_trade(df, i0, direction_sign):
    """Bar i0 = first 15m bar after T. Entry at its close; stop at its other end; exit T+4h."""
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    move = np.sign(c[i0] - o[i0])
    if move == 0:
        return np.nan
    d = move * direction_sign
    entry = c[i0] * (1 + d * 0.0002)
    risk = max(h[i0] - l[i0], entry * 0.001)
    stop = entry - d * risk
    for j in range(i0 + 1, min(i0 + 16, len(c))):
        if (d > 0 and l[j] <= stop) or (d < 0 and h[j] >= stop):
            px = (min(o[j], stop) if d > 0 else max(o[j], stop)) * (1 - d * 0.0002)
            return (d * (px - entry) - 0.00055 * (entry + px)) / risk
    px = c[min(i0 + 15, len(c) - 1)] * (1 - d * 0.0002)
    return (d * (px - entry) - 0.00055 * (entry + px)) / risk


def main():
    events = fomc_times()
    print(f"FOMC decisions parsed: {len(events)} ({events[0].date()} .. {events[-1].date()})\n")
    rows = []
    for coin, path in COINS.items():
        df = load_csv(ROOT / path)
        c = df["close"]
        ev = [t for t in events if df.index[0] + pd.Timedelta(days=2) < t < df.index[-1] - pd.Timedelta(hours=5)]
        h0 = df.index[-1] - pd.Timedelta(days=365)
        # baseline: same weekday + clock time (UTC) on every non-event day
        ret1h = c.shift(-4) / c - 1
        ev_set = set(ev)
        out = []
        for t in ev:
            i = at(df, t)
            if i is None or i < 96:
                continue
            base_mask = (df.index.day_of_week == t.day_of_week) & (df.index.hour == t.hour) & (df.index.minute == 0)
            base_idx = [k for k in np.flatnonzero(base_mask) if df.index[k] not in ev_set]
            out.append({
                "t": t,
                "vol": abs(c.iloc[i + 4] / c.iloc[i] - 1) if i + 4 < len(c) else np.nan,
                "base_vol": np.nanmean(np.abs(ret1h.iloc[base_idx])),
                "follow": follow_trade(df, i, +1),
                "fade": follow_trade(df, i, -1),
                "drift": c.iloc[i - 1] / c.iloc[i - 96] - 1 - COST,
            })
        e = pd.DataFrame(out)
        hour = events[0].hour
        all24 = (c / c.shift(95) - 1)[(df.index.hour == hour - 1) & (df.index.minute == 45)] - COST
        for period, m in (("dev", e.t < h0), ("holdout", e.t >= h0)):
            s = e[m]
            rows.append({"coin": coin, "period": period, "events": len(s),
                         "vol_ratio": s.vol.mean() / s.base_vol.mean(),
                         **{f"follow_{k}": v for k, v in stats(s.follow.to_numpy()).items()},
                         **{f"fade_{k}": v for k, v in stats(s.fade.to_numpy()).items()},
                         **{f"drift_{k}": v for k, v in stats(s.drift.to_numpy()).items()},
                         "drift_baseline": float(all24[(all24.index < h0) if period == "dev" else (all24.index >= h0)].mean())})

    print(f"{'coin':4} {'period':8} {'n':>3} {'1h move vs normal':>18} | {'follow R':>9} {'t':>5} | {'fade R':>7} {'t':>5} | "
          f"{'24h drift':>9} {'t':>5} {'normal 24h':>10}")
    for r in rows:
        print(f"{r['coin']:4} {r['period']:8} {r['events']:3d} {r['vol_ratio']:17.1f}x | {r['follow_mean']:9.3f} "
              f"{r['follow_t']:5.1f} | {r['fade_mean']:7.3f} {r['fade_t']:5.1f} | {r['drift_mean']:9.2%} "
              f"{r['drift_t']:5.1f} {r['drift_baseline']:10.2%}")
    print("\nVERDICT (dev t >= 2 and holdout mean > 0)")
    for coin in COINS:
        d, h = [r for r in rows if r["coin"] == coin]
        for k in ("follow", "fade", "drift"):
            ok = d[f"{k}_t"] >= 2 and h[f"{k}_mean"] > 0
            print(f"  {coin} {k:6}: dev {d[f'{k}_mean']:+.3f} (t {d[f'{k}_t']:+.1f}), holdout {h[f'{k}_mean']:+.3f} "
                  f"-> {'WORKS' if ok else 'no'}")
    pd.DataFrame(rows).to_csv(ROOT / "results/event_research.csv", index=False)


if __name__ == "__main__":
    main()
