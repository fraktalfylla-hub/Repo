"""Download funding-rate history.

Hyperliquid: full history (since 2023), paginated, rate per funding interval.
Kraken Futures: last ~year only (the public endpoint returns no more), hourly.
Writes data/funding_hl_<COIN>.csv and data/funding_kraken_<COIN>.csv (time, rate).
"""
from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
COINS = {"BTC": "PF_XBTUSD", "ETH": "PF_ETHUSD", "SOL": "PF_SOLUSD"}


def _get(url: str, body: dict | None = None, retries: int = 6):
    import urllib.error
    for attempt in range(retries):
        req = urllib.request.Request(url, data=json.dumps(body).encode() if body else None,
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as e:
            if e.code != 429 or attempt == retries - 1:
                raise
            time.sleep(2 ** attempt * 2)
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt * 2)


def hyperliquid(coin: str) -> pd.DataFrame:
    rows, start = [], 0
    while True:
        batch = _get("https://api.hyperliquid.xyz/info",
                     {"type": "fundingHistory", "coin": coin, "startTime": start})
        if not batch:
            break
        rows += batch
        nxt = batch[-1]["time"] + 1
        if nxt <= start or len(batch) < 2:
            break
        start = nxt
        time.sleep(1.0)
    df = pd.DataFrame({"time": pd.to_datetime([r["time"] for r in rows], unit="ms", utc=True),
                       "rate": [float(r["fundingRate"]) for r in rows]})
    return df.drop_duplicates("time").sort_values("time")


def kraken(symbol: str) -> pd.DataFrame:
    rates = _get(f"https://futures.kraken.com/derivatives/api/v4/historicalfundingrates?symbol={symbol}")["rates"]
    return pd.DataFrame({"time": pd.to_datetime([r["timestamp"] for r in rates], utc=True),
                         "rate": [float(r["relativeFundingRate"]) for r in rates]})


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    for coin, ksym in COINS.items():
        for name, df in (("hl", hyperliquid(coin)), ("kraken", kraken(ksym))):
            df.to_csv(DATA / f"funding_{name}_{coin}.csv", index=False)
            print(f"{name:6} {coin}: {len(df)} rows {df.time.iloc[0]} -> {df.time.iloc[-1]}", flush=True)
