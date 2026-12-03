"""Market data: Bybit candles via ccxt (cached to CSV) and a synthetic generator for tests."""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import timeframe_seconds
from .config import Config, ExchangeConfig

COLUMNS = ["open", "high", "low", "close", "volume"]


def make_exchange(cfg: ExchangeConfig, authenticated: bool = False, testnet: bool | None = None):
    import ccxt

    params = {"enableRateLimit": True, "requests_trust_env": True, "options": {"defaultType": "swap"}}
    if authenticated:
        key, secret = os.environ.get("BYBIT_API_KEY"), os.environ.get("BYBIT_API_SECRET")
        if not key or not secret:
            raise RuntimeError("Set BYBIT_API_KEY and BYBIT_API_SECRET in the environment")
        params.update(apiKey=key, secret=secret)
    ex = getattr(ccxt, cfg.id)(params)
    if authenticated and cfg.demo:
        ex.enable_demo_trading(True)          # api-demo.bybit.com: demo account, real prices
    elif cfg.testnet if testnet is None else testnet:
        ex.set_sandbox_mode(True)
    return ex


def make_data_exchange(cfg: ExchangeConfig):
    """Public mainnet exchange used for prices, plus the symbol to use on it."""
    if cfg.data_id and cfg.data_id != cfg.id:
        import ccxt
        return getattr(ccxt, cfg.data_id)({"enableRateLimit": True, "requests_trust_env": True}), cfg.data_symbol or cfg.symbol
    return make_exchange(cfg, testnet=False), cfg.symbol


def _with_retry(fn, tries: int = 6):
    """Retry on rate limits and transient network errors with exponential backoff."""
    import ccxt
    for attempt in range(tries):
        try:
            return fn()
        except (ccxt.RateLimitExceeded, ccxt.NetworkError):
            if attempt == tries - 1:
                raise
            time.sleep(2 ** attempt)


def fetch_ohlcv(ex, symbol: str, timeframe: str, since_ms: int, until_ms: int | None = None,
                limit: int | None = None) -> pd.DataFrame:
    step = timeframe_seconds(timeframe) * 1000
    until_ms = until_ms or ex.milliseconds()
    limit = limit or (300 if ex.id.startswith("coinbase") else 1000)
    out, cursor = [], since_ms
    while cursor < until_ms:
        batch = _with_retry(lambda: ex.fetch_ohlcv(symbol, timeframe, since=cursor, limit=limit))
        if not batch:  # nothing in this window (e.g. before listing): skip ahead
            cursor += step * limit
            continue
        out.extend(batch)
        nxt = batch[-1][0] + step
        if nxt <= cursor:
            break
        cursor = nxt
    df = pd.DataFrame(out, columns=["ts", *COLUMNS]).drop_duplicates("ts")
    df.index = pd.to_datetime(df.pop("ts"), unit="ms", utc=True)
    return df.sort_index()


def drop_unclosed(df: pd.DataFrame, timeframe: str, now: pd.Timestamp | None = None) -> pd.DataFrame:
    now = now or pd.Timestamp.now(tz="UTC")
    return df[df.index + pd.Timedelta(seconds=timeframe_seconds(timeframe)) <= now]


def cache_path(cfg: Config) -> Path:
    ex_id = cfg.exchange.data_id or cfg.exchange.id
    symbol = (cfg.exchange.data_symbol if cfg.exchange.data_id else None) or cfg.exchange.symbol
    sym = symbol.replace("/", "").replace(":", "_")
    return Path(cfg.data_dir) / f"{ex_id}_{sym}_{cfg.exchange.timeframe}.csv"


def load_history(cfg: Config, days: int, refresh: bool = True) -> pd.DataFrame:
    """Historical candles always come from MAINNET (testnet prices are not real markets)."""
    path = cache_path(cfg)
    cached = load_csv(path) if path.exists() else None
    if refresh:
        ex, symbol = make_data_exchange(cfg.exchange)
        since = int((time.time() - days * 86400) * 1000)
        if cached is not None and len(cached) and cached.index[0].value // 10**6 <= since:
            since = int(cached.index[-1].value // 10**6)
        fresh = fetch_ohlcv(ex, symbol, cfg.exchange.timeframe, since)
        cached = fresh if cached is None else pd.concat([cached, fresh])
        cached = drop_unclosed(cached[~cached.index.duplicated(keep="last")].sort_index(),
                               cfg.exchange.timeframe)
        path.parent.mkdir(parents=True, exist_ok=True)
        cached.to_csv(path, index_label="ts")
    if cached is None:
        raise FileNotFoundError(f"No cached data at {path}; run `fetch` first")
    cutoff = cached.index[-1] - pd.Timedelta(days=days)
    return cached[cached.index >= cutoff]


def load_csv(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col="ts")
    df.index = pd.to_datetime(df.index, utc=True)
    return df[COLUMNS].astype(float)


def synthetic_ohlcv(n: int = 20_000, timeframe: str = "1h", seed: int = 0, start="2022-01-01") -> pd.DataFrame:
    """Regime-switching random walk: trending stretches, chop, and occasional vol spikes.
    Useful for testing the plumbing. Results on it say NOTHING about real markets."""
    rng = np.random.default_rng(seed)
    drift = np.zeros(n)
    vol = np.full(n, 0.006)
    i = 0
    while i < n:
        length = int(rng.integers(200, 1500))
        drift[i:i + length] = rng.choice([-0.0004, 0.0, 0.0, 0.0004])
        vol[i:i + length] = rng.choice([0.004, 0.006, 0.009, 0.02], p=[0.3, 0.4, 0.25, 0.05])
        i += length
    rets = drift + vol * rng.standard_t(4, n) / np.sqrt(2)
    close = 30_000 * np.exp(np.cumsum(rets))
    open_ = np.concatenate([[close[0]], close[:-1]])
    wick = np.abs(rng.normal(0, vol * 0.6, (2, n)))
    high = np.maximum(open_, close) * (1 + wick[0])
    low = np.minimum(open_, close) * (1 - wick[1])
    idx = pd.date_range(start, periods=n, freq=pd.Timedelta(seconds=timeframe_seconds(timeframe)), tz="UTC")
    return pd.DataFrame({"open": open_, "high": high, "low": low, "close": close,
                         "volume": rng.uniform(100, 1000, n)}, index=idx)


def resample_ohlcv(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Aggregate candles to a coarser timeframe (UTC-aligned). Drops incomplete buckets."""
    rule = {"m": "min", "h": "h", "d": "D", "w": "W"}[timeframe[-1]]
    freq = f"{timeframe[:-1]}{rule}"
    agg = df.resample(freq, label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
    counts = df["close"].resample(freq, label="left", closed="left").count()
    full = counts == counts.max()
    return agg[full].dropna()
