"""Download daily derivatives data from Coinalyze (free API, key required).

The key is read from the environment variable COINALYZE_API_KEY and sent as the `api_key`
query parameter. It is never written to disk or printed.

Coins (fixed in advance): 19 large perps that existed for the whole period (Nov 2022 ->),
chosen by size at the START of the period to limit survivorship bias.
Per coin, daily:
  price  Binance USDT perp OHLCV
  oi     open interest in USD, summed over Binance + Bybit + OKX USDT perps (close of day)
  liq    long / short liquidations in USD, summed over the same three
  lsr    Binance long/short account ratio
Writes data/coinalyze/<COIN>.csv (buy_volume = taker buy volume).
Also spot closes for the Coinbase premium: Coinbase BTC-USD / ETH-USD, Binance BTCUSDT /
ETHUSDT and Coinbase USDT-USD -> data/coinalyze_spot/spot.csv
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

BASE = "https://api.coinalyze.net/v1"
OUT = Path(__file__).resolve().parents[1] / "data" / "coinalyze"
COINS = "BTC ETH BNB XRP ADA DOGE SOL DOT LTC AVAX TRX LINK ATOM ETC UNI FIL NEAR BCH XLM".split()
VENUES = ("{c}USDT_PERP.A", "{c}USDT.6", "{c}USDT_PERP.3")
FROM = 1640995200          # 2022-01-01; Coinalyze keeps daily data from ~Nov 2022


def get(endpoint: str, symbols: list[str], extra: dict, key: str) -> list:
    q = {"symbols": ",".join(symbols), "interval": "daily", "from": FROM, "to": int(time.time()),
         **extra, "api_key": key}
    url = f"{BASE}/{endpoint}?{urllib.parse.urlencode(q)}"
    for attempt in range(6):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                data = json.load(r)
            time.sleep(1.6 * len(symbols))                  # 40 symbol-calls per minute
            return data
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(int(e.headers.get("Retry-After", "10")) + 1)
                continue
            raise RuntimeError(f"{endpoint}: HTTP {e.code}") from None
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            time.sleep(2 ** attempt)
    raise RuntimeError(f"{endpoint}: giving up")


def frame(rows: list, cols: dict) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    df["date"] = pd.to_datetime(df["t"], unit="s", utc=True)
    return df.set_index("date")[list(cols)].rename(columns=cols)


SPOT = {"BTCUSD.C": "btc_cb", "BTCUSD.A": "btc_bn", "ETHUSD.C": "eth_cb", "ETHUSD.A": "eth_bn",
        "USDTUSD.C": "usdt_usd"}


def spot(key: str) -> None:
    out = OUT.parent / "coinalyze_spot"
    out.mkdir(exist_ok=True)
    data = {d["symbol"]: d["history"] for d in get("ohlcv-history", list(SPOT), {}, key)}
    df = pd.concat([frame(data[s], {"c": n}) for s, n in SPOT.items()], axis=1)
    df.to_csv(out / "spot.csv")
    print(f"spot: {len(df)} days {df.index[0].date()} -> {df.index[-1].date()}", flush=True)


def main():
    key = os.environ.get("COINALYZE_API_KEY")
    if not key:
        sys.exit("Set COINALYZE_API_KEY")
    OUT.mkdir(parents=True, exist_ok=True)
    spot(key)
    for i in range(0, len(COINS), 5):
        batch = COINS[i:i + 5]
        syms = [v.format(c=c) for c in batch for v in VENUES]
        binance = [f"{c}USDT_PERP.A" for c in batch]
        px = {d["symbol"]: d["history"] for d in get("ohlcv-history", binance, {}, key)}
        oi = {d["symbol"]: d["history"] for d in get("open-interest-history", syms, {"convert_to_usd": "true"}, key)}
        lq = {d["symbol"]: d["history"] for d in get("liquidation-history", syms, {"convert_to_usd": "true"}, key)}
        ls = {d["symbol"]: d["history"] for d in get("long-short-ratio-history", binance, {}, key)}
        for c in batch:
            a = f"{c}USDT_PERP.A"
            df = frame(px[a], {"o": "open", "h": "high", "l": "low", "c": "close", "v": "volume", "bv": "buy_volume"})
            oi_sum = sum(frame(oi[v.format(c=c)], {"c": "oi"})["oi"] for v in VENUES if oi.get(v.format(c=c)))
            lq_parts = [frame(lq[v.format(c=c)], {"l": "liq_long", "s": "liq_short"})
                        for v in VENUES if lq.get(v.format(c=c))]
            df = df.join(oi_sum.rename("oi"), how="left")
            df = df.join(sum(p.reindex(df.index).fillna(0) for p in lq_parts), how="left")
            df = df.join(frame(ls[a], {"r": "ls_ratio"}), how="left") if ls.get(a) else df
            df.to_csv(OUT / f"{c}.csv")
            print(f"{c}: {len(df)} days {df.index[0].date()} -> {df.index[-1].date()}, "
                  f"oi from {df['oi'].first_valid_index().date()}", flush=True)


if __name__ == "__main__":
    main()
