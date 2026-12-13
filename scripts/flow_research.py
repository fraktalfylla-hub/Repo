"""New listings, Coinbase premium, taker order flow. Pre-registered.

A listing  Short every new Hyperliquid perp at the open of its 3rd daily candle (day 2), hold
           14 days (exit at the close of day 15), stop +25 % (fills at the stop, or at the open
           if the day opens above it). Rationale: airdrop / unlock supply and fading hype.
           Hedged: long BTC with the same notional over the same days, so a falling market
           does not count as an edge. The verdict uses the HEDGED result.
           Universe: coins first listed > 30 days after the data starts (2023-02-26), with a
           median dollar volume >= 1 M$ over their first 3 days. Delisted coins included.
           Costs per side: taker 0.055 % + slippage 0.10 % (new, thin coins); BTC leg 0.02 %.
           Funding is ignored (new listings usually pay shorts, so this is conservative).
           Split (fixed in advance because listings are few): dev = listed 2023-2024,
           holdout = listed 2025-2026. t from calendar-month averages.
B premium  Coinbase premium = Coinbase USD price / (Binance USDT price x USDT-USD) - 1 at each
           daily close, averaged over 7 days, z-scored against the trailing 180 days.
           Weekly at the Sunday close: long if z > 0, short if z < 0 ("always"), or only when
           |z| > 1, otherwise flat ("strong"). Traded on the Binance perp, BTC and ETH.
           Costs only when the position changes: taker 0.055 % + slippage 0.02 % per unit.
           Rationale: US (institutional) demand shows up on Coinbase first.
C flow     Weekly at the Sunday close: rank the 19 coins of data/coinalyze by 7-day taker buy
           volume / total volume. Long the 5 with the most buying, short the 5 with the least,
           equal weight, 7 days; full turnover charged every week.
           Rationale: aggressive (informed) buying predicts returns.
B, C: development = before the last 365 days, holdout = the last 365 days; t from weekly returns.
"Works" (fixed in advance): dev mean > 0 with t >= 2 AND holdout mean > 0.
6 variants are tested.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAKER, SLIP_MAJOR, SLIP_ALT, SLIP_NEW = 0.00055, 0.0002, 0.0005, 0.0010


def verdict(dev_mean, dev_t, hold_mean):
    return "WORKS" if dev_mean > 0 and dev_t >= 2 and hold_mean > 0 else ""


def t_stat(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return x.mean() / x.std(ddof=1) * np.sqrt(len(x)) if len(x) > 2 and x.std() > 0 else np.nan


# ---------------------------------------------------------------- A: new listings
def listings():
    d = pd.read_csv(ROOT / "data/hl_candles_1d.csv", parse_dates=["date"])
    start = d.date.min()
    btc = d[d.coin == "BTC"].set_index("date")
    rows = []
    for coin, g in d.groupby("coin"):
        g = g.sort_values("date").reset_index(drop=True)
        if coin == "BTC" or g.date.iloc[0] <= start + pd.Timedelta(days=30) or len(g) < 4:
            continue
        if g.dollar_volume.iloc[:3].median() < 1e6:
            continue
        o, h, c = g.open.to_numpy(), g.high.to_numpy(), g.close.to_numpy()
        entry = o[2] * (1 - SLIP_NEW)
        stop = entry * 1.25
        last = min(15, len(g) - 1)
        exit_px, k = None, last
        for j in range(2, last + 1):
            if h[j] >= stop:
                exit_px = (max(o[j], stop) if j > 2 else stop) * (1 + SLIP_NEW)
                k = j
                break
        if exit_px is None:
            exit_px = c[k] * (1 + SLIP_NEW)
        raw = (entry - exit_px) / entry - TAKER * (entry + exit_px) / entry
        d0, d1 = g.date[2], g.date[k]
        if d0 not in btc.index or d1 not in btc.index:
            continue
        hedge = btc.close[d1] / btc.open[d0] - 1 - 2 * (TAKER + SLIP_MAJOR)
        rows.append((d0, coin, raw, raw + hedge, k < last))
    return pd.DataFrame(rows, columns=["time", "coin", "raw", "hedged", "stopped"])


# ---------------------------------------------------------------- B: Coinbase premium
def premium(asset: str):
    s = pd.read_csv(ROOT / "data/coinalyze_spot/spot.csv", index_col=0, parse_dates=True).iloc[:-1]
    prem = s[f"{asset}_cb"] / (s[f"{asset}_bn"] * s["usdt_usd"]) - 1
    p7 = prem.rolling(7).mean()
    z = (p7 - p7.rolling(180).mean()) / p7.rolling(180).std()
    perp = pd.read_csv(ROOT / f"data/coinalyze/{asset.upper()}.csv", index_col=0, parse_dates=True)["close"].iloc[:-1]
    sundays = perp.index[(perp.index.day_of_week == 6) & perp.index.isin(z.dropna().index)]
    out = {}
    for variant in ("always", "strong"):
        pos_prev, rows = 0.0, []
        for a, b in zip(sundays[:-1], sundays[1:]):
            zz = z.loc[a]
            pos = np.sign(zz) if variant == "always" or abs(zz) > 1 else 0.0
            cost = abs(pos - pos_prev) * (TAKER + SLIP_MAJOR)
            rows.append((b, pos * (perp.loc[b] / perp.loc[a] - 1) - cost, pos))
            pos_prev = pos
        out[variant] = pd.DataFrame(rows, columns=["time", "ret", "pos"])
    return out, prem


# ---------------------------------------------------------------- C: taker flow
def flow():
    data = {f.stem: pd.read_csv(f, index_col=0, parse_dates=True).iloc[:-1]
            for f in sorted((ROOT / "data/coinalyze").glob("*.csv"))}
    close = pd.DataFrame({c: d["close"] for c, d in data.items()})
    ratio = pd.DataFrame({c: d["buy_volume"].rolling(7).sum() / d["volume"].rolling(7).sum()
                          for c, d in data.items()})
    sundays = close.index[close.index.day_of_week == 6]
    sl = lambda c: SLIP_MAJOR if c in ("BTC", "ETH") else SLIP_ALT              # noqa: E731
    rows = []
    for a, b in zip(sundays[:-1], sundays[1:]):
        r = ratio.loc[a].dropna()
        if len(r) < 15:
            continue
        ranked = r.sort_values()
        longs, shorts = ranked.index[-5:], ranked.index[:5]
        ret = close.loc[b] / close.loc[a] - 1
        cost = np.mean([2 * (TAKER + sl(c)) for c in longs]) + np.mean([2 * (TAKER + sl(c)) for c in shorts])
        rows.append((b, ret[longs].mean() - ret[shorts].mean() - cost))
    return pd.DataFrame(rows, columns=["time", "ret"])


def weekly_line(name, w, h0):
    dv, ho = w[w.time < h0], w[w.time >= h0]
    ann = lambda s: (1 + s).prod() ** (52 / len(s)) - 1 if len(s) else np.nan  # noqa: E731
    t = t_stat(dv.ret)
    print(f"{name:34} | {len(dv):4d} wk {ann(dv.ret):+7.1%}/yr t {t:+5.2f} | {len(ho):3d} wk {ann(ho.ret):+7.1%}/yr | "
          f"{verdict(dv.ret.mean(), t, ho.ret.mean())}")
    return {"test": name, "dev_n": len(dv), "dev_mean": dv.ret.mean(), "dev_t": t,
            "hold_n": len(ho), "hold_mean": ho.ret.mean()}


def main():
    rows = []
    # A
    L = listings()
    hold = L.time >= pd.Timestamp("2025-01-01", tz=L.time.dt.tz)
    print("A NEW LISTINGS (short day 2 -> day 15, stop +25 %), % per trade, costs included")
    for name, m in (("dev 2023-2024", ~hold), ("holdout 2025-2026", hold)):
        s = L[m]
        mon = s.groupby(s.time.dt.tz_localize(None).dt.to_period("M"))["hedged"].mean()
        print(f"  {name:18} n {len(s):3d} | raw {s.raw.mean():+7.2%} (win {(s.raw > 0).mean():.0%}) | "
              f"hedged {s.hedged.mean():+7.2%} (win {(s.hedged > 0).mean():.0%}, t(month) {t_stat(mon):+.2f}) | "
              f"stopped {s.stopped.mean():.0%}")
    dv, ho = L[~hold], L[hold]
    t_dev = t_stat(dv.groupby(dv.time.dt.tz_localize(None).dt.to_period("M"))["hedged"].mean())
    print(f"  VERDICT (hedged): {verdict(dv.hedged.mean(), t_dev, ho.hedged.mean()) or 'does not work'}")
    print("  per listing year (hedged mean, n):",
          {int(y): (round(g.hedged.mean() * 100, 1), len(g)) for y, g in L.groupby(L.time.dt.year)})
    rows.append({"test": "A listing short (hedged)", "dev_n": len(dv), "dev_mean": dv.hedged.mean(), "dev_t": t_dev,
                 "hold_n": len(ho), "hold_mean": ho.hedged.mean()})

    # B, C
    W = flow()
    h0 = W.time.max() - pd.Timedelta(days=365)
    print(f"\nB/C weekly, holdout from {h0.date()}")
    for asset in ("btc", "eth"):
        out, prem = premium(asset)
        print(f"  ({asset.upper()} premium: median {prem.median():+.3%}, data from {prem.dropna().index[0].date()})")
        for variant, w in out.items():
            rows.append(weekly_line(f"B premium {asset.upper()} {variant}", w, h0))
    rows.append(weekly_line("C flow long buyers / short sellers", W, h0))
    pd.DataFrame(rows).to_csv(ROOT / "results/flow_research.csv", index=False)


if __name__ == "__main__":
    main()
