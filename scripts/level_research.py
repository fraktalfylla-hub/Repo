"""Do popular price levels make price bounce or break? Pre-registered, 15m candles.

Levels (fixed in advance):
  day    previous UTC day's high (resistance) and low (support)
  week   previous ISO week's high and low (weeks start Monday 00:00 UTC)
  round  round numbers: BTC every 5 000 USD, ETH every 250 USD (from either side)
Event: the first touch of a level from one side (per day for day/round levels, per week
for week levels). A touch = the previous 15m bar was entirely on one side and this bar
reaches the level.

At every event two opposite trades are measured with a symmetric stop and target X away
(X = 0.5 % and 1.0 %), i.e. 1:1, max 2 days, then out at the close:
  bounce   limit order AT the level against the approach (maker 0.02 % in, maker 0.02 %
           at target, taker 0.055 % + 0.02 % slippage at the stop)
  break    with the approach, entered at the level as a stop order (taker + slippage),
           maker at target, taker + slippage at the stop
On the touch bar only the side ahead of the approach is checked (the other extreme may
predate the touch). A later bar touching both stop and target counts as a draw.
With pure chance, a 1:1 trade hits its target ~50 % of the time.

Development = before the last 365 days, holdout = the last 365 days.
"Works" (fixed in advance): dev average R > 0 with t >= 2 AND holdout average R > 0.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bot.data import load_csv  # noqa: E402

MAKER, TAKER, SLIP = 0.0002, 0.00055, 0.0002
COINS = {"BTC": ("data/coinbaseexchange_BTCUSD_15m.csv", 5000.0),
         "ETH": ("data/coinbaseexchange_ETHUSD_15m.csv", 250.0)}
XS = (0.005, 0.010)
MAX_BARS = 2 * 96
HOLDOUT_DAYS = 365


def events(df: pd.DataFrame, step: float) -> pd.DataFrame:
    """All first touches. side=+1: approached from below (level above), -1: from above."""
    h, l, c = df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
    day = df.index.normalize()
    week = (df.index - pd.to_timedelta(df.index.day_of_week, unit="D")).normalize()
    daily = df.groupby(day).agg(hi=("high", "max"), lo=("low", "min"))
    weekly = df.groupby(week).agg(hi=("high", "max"), lo=("low", "min"))
    pdh = daily["hi"].shift(1).reindex(day).to_numpy()
    pdl = daily["lo"].shift(1).reindex(day).to_numpy()
    pwh = weekly["hi"].shift(1).reindex(week).to_numpy()
    pwl = weekly["lo"].shift(1).reindex(week).to_numpy()
    dkey, wkey = day.to_numpy(), week.to_numpy()

    out, seen = [], set()
    for i in range(1, len(df)):
        cands = [("day", pdh[i], 1, dkey[i]), ("day", pdl[i], -1, dkey[i]),
                 ("week", pwh[i], 1, wkey[i]), ("week", pwl[i], -1, wkey[i])]
        lo_r, hi_r = np.floor(c[i - 1] / step) * step, np.ceil(c[i - 1] / step) * step
        if hi_r > c[i - 1]:
            cands.append(("round", hi_r, 1, dkey[i]))
        if lo_r < c[i - 1]:
            cands.append(("round", lo_r, -1, dkey[i]))
        for kind, lvl, side, key in cands:
            if not np.isfinite(lvl):
                continue
            touched = (side > 0 and h[i - 1] < lvl <= h[i]) or (side < 0 and l[i - 1] > lvl >= l[i])
            if touched and (kind, lvl, side, key) not in seen:
                seen.add((kind, lvl, side, key))
                out.append((df.index[i], i, kind, float(lvl), side))
    return pd.DataFrame(out, columns=["time", "i", "kind", "level", "side"])


def trade(o, h, l, c, i, lvl, direction, approach, x, entry_cost, entry_slip):
    """1:1 trade from the level at bar i. direction +1 long / -1 short. Returns (net R, win).

    On the touch bar only the extreme AHEAD of the approach is known to come after the touch
    (approach from below: the high), so only a stop/target on that side is checked there.
    If a later bar touches both stop and target, the order is unknown: it counts as a draw
    (0 R before costs)."""
    entry = lvl * (1 + direction * entry_slip)
    stop, target = entry * (1 - direction * x), entry * (1 + direction * x)
    risk = entry * x
    exit_px, exit_cost = None, 0.0
    for j in range(i, min(i + MAX_BARS, len(o))):
        hit_stop = l[j] <= stop if direction > 0 else h[j] >= stop
        hit_tgt = h[j] >= target if direction > 0 else l[j] <= target
        if j == i:
            ahead_is_up = approach > 0
            stop_is_up = direction < 0
            hit_stop = hit_stop and stop_is_up == ahead_is_up
            hit_tgt = False                       # conservative: never a win on the touch bar
        if hit_stop and hit_tgt:
            exit_px, exit_cost = entry, TAKER     # unknown order: draw
            break
        if hit_stop:
            gap = o[j] if j > i else stop
            px = min(gap, stop) if direction > 0 else max(gap, stop)
            exit_px, exit_cost = px * (1 - direction * SLIP), TAKER
            break
        if hit_tgt:
            exit_px, exit_cost = target, MAKER
            break
    if exit_px is None:
        j = min(i + MAX_BARS, len(o)) - 1
        exit_px, exit_cost = c[j] * (1 - direction * SLIP), TAKER
    gross = direction * (exit_px - entry)
    fees = entry * entry_cost + exit_px * exit_cost
    return (gross - fees) / risk, int(gross > 0)


def summary(r: np.ndarray, win: np.ndarray) -> dict:
    n = len(r)
    if n < 5:
        return {"n": n, "avg": np.nan, "t": np.nan, "win": np.nan}
    sd = r.std(ddof=1)
    return {"n": n, "avg": r.mean(), "t": r.mean() / sd * np.sqrt(n) if sd > 0 else 0.0, "win": win.mean()}


def main():
    rows = []
    for coin, (path, step) in COINS.items():
        df = load_csv(ROOT / path)
        o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
        ev = events(df, step)
        h0 = df.index[-1] - pd.Timedelta(days=HOLDOUT_DAYS)
        for x in XS:
            res = []
            for e in ev.itertuples():
                rb, wb = trade(o, h, l, c, e.i, e.level, -e.side, e.side, x, MAKER, 0.0)     # bounce: fade
                rk, wk = trade(o, h, l, c, e.i, e.level, e.side, e.side, x, TAKER, SLIP)     # break: follow
                res.append((e.time, e.kind, rb, wb, rk, wk))
            t = pd.DataFrame(res, columns=["time", "kind", "rb", "wb", "rk", "wk"])
            for kind in ("day", "week", "round"):
                for period, m in (("dev", t.time < h0), ("holdout", t.time >= h0)):
                    s = t[(t.kind == kind) & m]
                    for trade_type, rc, wc in (("bounce", "rb", "wb"), ("break", "rk", "wk")):
                        rows.append({"coin": coin, "level": kind, "x": x, "type": trade_type, "period": period,
                                     **summary(s[rc].to_numpy(), s[wc].to_numpy())})

    tbl = pd.DataFrame(rows)
    print("Each row: all first touches of a level type. 1:1 stop/target, costs included.")
    print("'win %' near 50 % = no reaction. avg R > 0 after costs = tradeable.\n")
    print(f"{'coin':4} {'level':6} {'X':>5} {'type':7} | {'dev n':>6} {'win %':>6} {'avg R':>7} {'t':>6} | "
          f"{'hold n':>6} {'win %':>6} {'avg R':>7} | verdict")
    for (coin, lvl, x, typ), g in tbl.groupby(["coin", "level", "x", "type"], sort=False):
        d = g[g.period == "dev"].iloc[0]
        hh = g[g.period == "holdout"].iloc[0]
        ok = d["avg"] > 0 and d["t"] >= 2 and hh["avg"] > 0
        print(f"{coin:4} {lvl:6} {x:5.1%} {typ:7} | {d['n']:6.0f} {d['win']:6.1%} {d['avg']:7.3f} {d['t']:6.2f} | "
              f"{hh['n']:6.0f} {hh['win']:6.1%} {hh['avg']:7.3f} | {'WORKS' if ok else ''}")
    (ROOT / "results").mkdir(exist_ok=True)
    tbl.to_csv(ROOT / "results/level_research.csv", index=False)


if __name__ == "__main__":
    main()
