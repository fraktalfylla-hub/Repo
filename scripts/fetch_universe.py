"""Download daily candles for ALL Hyperliquid perps (incl. delisted, to avoid survivorship
bias), then funding history for every coin that ever enters the tradable universe.

Writes data/hl_daily.parquet-like CSVs:
  data/hl_candles_1d.csv  (date, coin, open, high, low, close, dollar_volume, trades)
  data/hl_funding/<COIN>.csv
Usage: python -I scripts/fetch_universe.py [--top 20]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from fetch_funding import _get, hyperliquid  # noqa: E402

URL = "https://api.hyperliquid.xyz/info"


def candles(coin: str) -> pd.DataFrame:
    raw = _get(URL, {"type": "candleSnapshot",
                     "req": {"coin": coin, "interval": "1d", "startTime": 0, "endTime": int(time.time() * 1000)}})
    if not raw:
        return pd.DataFrame()
    df = pd.DataFrame(raw)
    out = pd.DataFrame({
        "date": pd.to_datetime(df["t"], unit="ms", utc=True).dt.normalize(),
        "coin": coin,
        "open": df["o"].astype(float), "high": df["h"].astype(float),
        "low": df["l"].astype(float), "close": df["c"].astype(float),
        "trades": df["n"].astype(int),
    })
    out["dollar_volume"] = df["v"].astype(float) * out["close"]
    return out[out["trades"] > 0]          # drop pre-listing backfill (no real trading)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=20)
    args = ap.parse_args()
    meta = _get(URL, {"type": "meta"})
    (ROOT / "data/hl_meta.json").write_text(json.dumps(meta))
    coins = [u["name"] for u in meta["universe"]]

    path = ROOT / "data/hl_candles_1d.csv"
    if path.exists():
        allc = pd.read_csv(path, parse_dates=["date"])
    else:
        frames = []
        for i, c in enumerate(coins):
            frames.append(candles(c))
            time.sleep(0.5)
            if i % 25 == 0:
                print(f"candles {i}/{len(coins)}", flush=True)
        allc = pd.concat(frames, ignore_index=True)
        allc.to_csv(path, index=False)
    print(f"candles: {allc.coin.nunique()} coins, {len(allc)} rows", flush=True)

    # coins that are ever in the top-N by trailing 30d dollar volume
    vol = allc.pivot(index="date", columns="coin", values="dollar_volume").fillna(0)
    adv = vol.rolling(30, min_periods=30).mean()
    ever = set()
    for _, row in adv.dropna(how="all").iterrows():
        ever |= set(row.nlargest(args.top).index[row.nlargest(args.top) > 0])
    print(f"{len(ever)} coins ever in the top {args.top}", flush=True)

    fdir = ROOT / "data/hl_funding"
    fdir.mkdir(exist_ok=True)
    for i, c in enumerate(sorted(ever)):
        f = fdir / f"{c}.csv"
        if f.exists():
            continue
        hyperliquid(c).to_csv(f, index=False)
        print(f"funding {i + 1}/{len(ever)} {c}", flush=True)


if __name__ == "__main__":
    main()
