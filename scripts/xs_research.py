"""Cross-sectional (coin vs coin) research on Hyperliquid perps. Pre-registered.

Universe (re-chosen at every rebalance, no hindsight): the 20 coins with the highest
30-day average dollar volume at that moment, with >= 60 days of trading history.
Delisted coins are included while they traded (no survivorship bias from today's list).

Every 7 days, at the close: rank the universe by a signal, go long the top 4 and short
the bottom 4, equal weight (+/-12.5 % each, gross 100 %, market-neutral). Held until the
next rebalance at constant weights.

Signals (3 tests, fixed in advance):
  mom7    7-day return                (long winners, short losers)
  mom28   28-day return               (long winners, short losers)
  fund7   7-day average funding rate  (long LOWEST funding, short HIGHEST)

P&L: price return + funding (long pays, short receives) - costs.
Costs: 0.15 % per unit of turnover (taker 0.045 % + 0.1 % slippage for alts); also shown
at 0.30 % as a stress test.
Development = before the last 365 days; holdout = the last 365 days.
"Works" (fixed in advance): dev Sharpe >= 0.5 AND holdout Sharpe > 0, at 0.15 % costs.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TOP_N, MIN_HISTORY, ADV_DAYS, REBAL, LEG = 20, 60, 30, 7, 4
COSTS = {"base": 0.0015, "stress": 0.0030}
HOLDOUT_DAYS = 365


def load():
    c = pd.read_csv(ROOT / "data/hl_candles_1d.csv", parse_dates=["date"])
    close = c.pivot(index="date", columns="coin", values="close").sort_index()
    dvol = c.pivot(index="date", columns="coin", values="dollar_volume").reindex(close.index)
    close = close.asfreq("D")
    dvol = dvol.reindex(close.index).fillna(0)
    fund = {}
    for f in (ROOT / "data/hl_funding").glob("*.csv"):
        s = pd.read_csv(f, parse_dates=["time"])
        if len(s):
            fund[f.stem] = s.set_index("time")["rate"].resample("D").sum()
    funding = pd.DataFrame(fund).reindex(close.index)
    funding.index = close.index
    return close, dvol, funding


def universe(close, dvol):
    adv = dvol.rolling(ADV_DAYS, min_periods=ADV_DAYS).mean()
    history = close.notna().cumsum()
    ok = (history >= MIN_HISTORY) & close.notna() & (adv > 0)
    ranked = adv.where(ok).rank(axis=1, ascending=False)
    return ranked <= TOP_N


def signals(close, funding):
    return {
        "mom7": close / close.shift(7) - 1,
        "mom28": close / close.shift(28) - 1,
        "fund7": -funding.rolling(7, min_periods=7).mean(),   # higher = lower funding = long
    }


def backtest(sig, univ, close, funding, cost):
    rets = close.pct_change(fill_method=None)
    dates = close.index
    start = int(np.argmax(univ.sum(axis=1).to_numpy() >= TOP_N))
    w = pd.DataFrame(0.0, index=dates, columns=close.columns)
    current = pd.Series(0.0, index=close.columns)
    turnover = pd.Series(0.0, index=dates)
    for i in range(start, len(dates)):
        d = dates[i]
        if (i - start) % REBAL == 0:
            s = sig.loc[d].where(univ.loc[d]).dropna()
            new = pd.Series(0.0, index=close.columns)
            if len(s) >= 2 * LEG:
                order = s.sort_values()
                new[order.index[-LEG:]] = 0.5 / LEG
                new[order.index[:LEG]] = -0.5 / LEG
            turnover[d] = (new - current).abs().sum()
            current = new
        w.loc[d] = current
    held = w.shift(1).fillna(0.0)                       # decided at close d, held on d+1
    price = (held * rets.fillna(0.0)).sum(axis=1)
    fund = -(held * funding.fillna(0.0)).sum(axis=1)
    costs = turnover.shift(1).fillna(0.0) * cost
    long_leg = (held.clip(lower=0) * rets.fillna(0.0)).sum(axis=1)
    short_leg = (held.clip(upper=0) * rets.fillna(0.0)).sum(axis=1)
    out = pd.DataFrame({"pnl": price + fund - costs, "price": price, "funding": fund, "costs": costs,
                        "long_leg": long_leg, "short_leg": short_leg})
    return out.iloc[start + 1:]


def stats(r: pd.Series) -> dict:
    r = r.dropna()
    if len(r) < 2 or r.std() == 0:
        return {"ann": 0.0, "sharpe": 0.0, "maxdd": 0.0}
    curve = (1 + r).cumprod()
    return {"ann": float(curve.iloc[-1] ** (365 / len(r)) - 1),
            "sharpe": float(r.mean() / r.std() * np.sqrt(365)),
            "maxdd": float((1 - curve / curve.cummax()).max())}


def main():
    close, dvol, funding = load()
    univ = universe(close, dvol)
    sigs = signals(close, funding)
    rets = close.pct_change(fill_method=None)
    ew = rets.where(univ.shift(1, fill_value=False)).mean(axis=1)   # equal-weight universe, long only
    btc = rets["BTC"]

    results = {}
    for name, sig in sigs.items():
        for cname, cost in COSTS.items():
            results[(name, cname)] = backtest(sig, univ, close, funding, cost)

    any_res = next(iter(results.values()))
    h0 = any_res.index[-1] - pd.Timedelta(days=HOLDOUT_DAYS)
    print(f"Universe: top {TOP_N} of {close.shape[1]} Hyperliquid perps by 30d volume, "
          f"{univ.any().sum()} distinct coins used over time")
    print(f"Development {any_res.index[0].date()} -> {h0.date()}, holdout -> {any_res.index[-1].date()}\n")

    hdr = f"{'signal':6} {'costs':6} {'period':8} {'ann.ret':>8} {'sharpe':>7} {'maxDD':>6} | {'price':>7} {'funding':>8} {'costs':>7} | {'long leg':>8} {'short leg':>9}"
    print(hdr)
    rows = []
    for (name, cname), df in results.items():
        for period, mask in (("dev", df.index < h0), ("holdout", df.index >= h0)):
            p = df[mask]
            st = stats(p["pnl"])
            yr = lambda col: p[col].sum() * 365 / len(p)  # noqa: E731
            print(f"{name:6} {cname:6} {period:8} {st['ann']:8.1%} {st['sharpe']:7.2f} {st['maxdd']:6.1%} | "
                  f"{yr('price'):7.1%} {yr('funding'):8.1%} {yr('costs'):7.1%} | {yr('long_leg'):8.1%} {yr('short_leg'):9.1%}")
            rows.append({"signal": name, "costs": cname, "period": period, **st})
    for label, r in (("EW universe (long only)", ew), ("BTC buy & hold", btc)):
        for period, mask in (("dev", (r.index >= any_res.index[0]) & (r.index < h0)), ("holdout", r.index >= h0)):
            st = stats(r[mask])
            print(f"  benchmark {label:24} {period:8} {st['ann']:8.1%} sharpe {st['sharpe']:5.2f} maxDD {st['maxdd']:5.1%}")

    print("\nVERDICT (works = dev Sharpe >= 0.5 AND holdout Sharpe > 0, base costs)")
    for name in sigs:
        d = next(r for r in rows if r["signal"] == name and r["costs"] == "base" and r["period"] == "dev")
        h = next(r for r in rows if r["signal"] == name and r["costs"] == "base" and r["period"] == "holdout")
        ok = d["sharpe"] >= 0.5 and h["sharpe"] > 0
        print(f"  {name:6} dev {d['sharpe']:5.2f}  holdout {h['sharpe']:5.2f}  -> {'WORKS' if ok else 'no'}")

    (ROOT / "results").mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(ROOT / "results/xs_research.csv", index=False)
    year = {f"{n}_{c}": df["pnl"].groupby(df.index.year).apply(lambda r: (1 + r).prod() - 1)
            for (n, c), df in results.items() if c == "base"}
    print("\nPer calendar year (base costs):")
    print(pd.DataFrame(year).map(lambda v: f"{v:+.1%}").to_string())


if __name__ == "__main__":
    sys.exit(main())
