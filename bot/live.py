"""Live loop: paper trading or Bybit (testnet / real account, e.g. a prop sub-account).

Every poll (default 20 s):
  * mark equity at the latest price and run the risk checks -> flatten immediately if a
    limit is hit (protects prop daily-loss / drawdown rules between candle closes)
On every newly CLOSED candle:
  * compute features, trail the stop, and act on the strategy decision.
Every entry carries an exchange-side stop-loss, so a crash of this process never leaves
a position unprotected.
"""
from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .backtest import timeframe_seconds
from .config import Config
from .data import drop_unclosed, fetch_ohlcv, make_data_exchange, make_exchange
from .features import add_features
from .risk import RiskEngine
from .strategy import ENTER_LONG, ENTER_SHORT, EXIT, decide, trail_stop

log = logging.getLogger("bot")


# ---------------------------------------------------------------------------- brokers
class PaperBroker:
    def __init__(self, cfg: Config):
        self.fee, self.slip = cfg.costs.taker_fee, cfg.costs.slippage
        self.cash, self.pos, self.entry, self.stop = cfg.initial_equity, 0.0, 0.0, 0.0

    def equity(self, price: float) -> float:
        return self.cash + self.pos * (price - self.entry)

    def position(self) -> float:
        return self.pos

    def open(self, direction: int, qty: float, price: float, stop: float) -> None:
        px = price * (1 + self.slip * direction)
        self.cash -= qty * px * self.fee
        self.pos, self.entry, self.stop = direction * qty, px, stop

    def close(self, price: float) -> float:
        px = price * (1 - self.slip * np.sign(self.pos))
        pnl = self.pos * (px - self.entry) - abs(self.pos) * px * self.fee
        self.cash += pnl
        self.pos = 0.0
        return pnl

    def set_stop(self, stop: float) -> None:
        self.stop = stop

    def stop_hit(self, price: float) -> bool:
        return (self.pos > 0 and price <= self.stop) or (self.pos < 0 and price >= self.stop)

    def state(self) -> dict:
        return {"cash": self.cash, "pos": self.pos, "entry": self.entry, "stop": self.stop}

    def load(self, d: dict) -> None:
        self.cash, self.pos, self.entry, self.stop = d["cash"], d["pos"], d["entry"], d["stop"]


class BybitBroker:
    """Thin ccxt wrapper. VERIFY ON TESTNET before pointing it at a funded account."""

    def __init__(self, cfg: Config):
        self.symbol = cfg.exchange.symbol
        self.ex = make_exchange(cfg.exchange, authenticated=True)
        self.ex.load_markets()
        self.market = self.ex.market(self.symbol)
        self.stop = 0.0

    def _positions(self):
        return [p for p in self.ex.fetch_positions([self.symbol]) if float(p.get("contracts") or 0) > 0]

    def position(self) -> float:
        total = 0.0
        for p in self._positions():
            total += float(p["contracts"]) * (1 if p["side"] == "long" else -1)
        return total

    def equity(self, price: float) -> float:
        bal = self.ex.fetch_balance()
        wallet = float(bal["total"].get("USDT") or 0.0)
        upnl = sum(float(p.get("unrealizedPnl") or 0.0) for p in self._positions())
        return wallet + upnl

    def open(self, direction: int, qty: float, price: float, stop: float) -> None:
        amount = float(self.ex.amount_to_precision(self.symbol, qty))
        min_amt = (self.market.get("limits", {}).get("amount", {}) or {}).get("min") or 0
        if amount <= 0 or amount < min_amt:
            log.warning("size %.8f below exchange minimum %s, skipping entry", qty, min_amt)
            return
        side = "buy" if direction > 0 else "sell"
        stop_px = float(self.ex.price_to_precision(self.symbol, stop))
        self.ex.create_order(self.symbol, "market", side, amount, None,
                             {"stopLoss": {"triggerPrice": stop_px}})
        self.stop = stop_px

    def close(self, price: float) -> float:
        pos = self.position()
        if pos != 0:
            side = "sell" if pos > 0 else "buy"
            self.ex.create_order(self.symbol, "market", side, abs(pos), None, {"reduceOnly": True})
        return float("nan")

    def set_stop(self, stop: float) -> None:
        stop_px = float(self.ex.price_to_precision(self.symbol, stop))
        if stop_px == self.stop:
            return
        self.ex.privatePostV5PositionTradingStop({
            "category": "linear", "symbol": self.market["id"], "positionIdx": 0,
            "tpslMode": "Full", "stopLoss": str(stop_px),
        })
        self.stop = stop_px

    def stop_hit(self, price: float) -> bool:
        return False  # the exchange executes the stop

    def state(self) -> dict:
        return {"stop": self.stop}

    def load(self, d: dict) -> None:
        self.stop = d.get("stop", 0.0)


# ---------------------------------------------------------------------------- runner
class Runner:
    def __init__(self, cfg: Config, mode: str, base_dir: str | Path = "."):
        self.cfg, self.mode = cfg, mode
        self.base = Path(base_dir)
        self.log_dir = self.base / cfg.log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.log_dir / f"state_{mode}.json"
        self.events_path = self.log_dir / f"events_{mode}.jsonl"
        self.data_ex, self.data_symbol = make_data_exchange(cfg.exchange)  # real prices for signals
        self.broker = PaperBroker(cfg) if mode == "paper" else BybitBroker(cfg)
        self.risk = RiskEngine(cfg.risk, cfg.initial_equity, base_dir=self.base)
        self.last_bar = None
        self.bars_held = 0
        self._load_state()
        if mode == "exchange" and self.last_bar is None:
            # anchor the risk engine to the account's real starting equity
            eq = self.broker.equity(0.0)
            self.risk = RiskEngine(cfg.risk, eq, base_dir=self.base)
            self.event("init", equity=eq)

    # -- persistence / logging
    def _load_state(self):
        if self.state_path.exists():
            s = json.loads(self.state_path.read_text())
            self.risk.load_dict(s["risk"])
            self.broker.load(s["broker"])
            self.last_bar = pd.Timestamp(s["last_bar"]) if s.get("last_bar") else None
            self.bars_held = s.get("bars_held", 0)

    def _save_state(self):
        s = {"risk": self.risk.to_dict(), "broker": self.broker.state(),
             "last_bar": self.last_bar.isoformat() if self.last_bar is not None else None,
             "bars_held": self.bars_held}
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(s, indent=2))
        tmp.replace(self.state_path)

    def event(self, kind: str, **fields):
        rec = {"time": pd.Timestamp.now(tz="UTC").isoformat(), "event": kind, **fields}
        with open(self.events_path, "a") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")
        log.info("%s %s", kind, fields)

    # -- one poll
    def poll(self):
        now = pd.Timestamp.now(tz="UTC")
        price = float(self.data_ex.fetch_ticker(self.data_symbol)["last"])
        pos = self.broker.position()

        if pos != 0 and self.broker.stop_hit(price):
            pnl = self.broker.close(price)  # price is already past the stop
            self.event("stop", price=price, pnl=pnl)
            pos = 0.0

        equity = self.broker.equity(price)
        self.risk.update(equity, now)
        reason = self.risk.flatten_reason(equity)
        if reason and pos != 0:
            pnl = self.broker.close(price)
            self.event("risk_flatten", reason=reason, price=price, equity=equity, pnl=pnl)
            pos = 0.0

        self._on_new_bar(now, pos, equity, reason)
        self._save_state()

    def _on_new_bar(self, now, pos, equity, risk_reason):
        tf = self.cfg.exchange.timeframe
        need = self.cfg.strategy.vol_baseline + self.cfg.strategy.vol_window + 50
        since = int((now - pd.Timedelta(seconds=timeframe_seconds(tf) * need)).value // 10**6)
        bars = drop_unclosed(fetch_ohlcv(self.data_ex, self.data_symbol, tf, since), tf, now)
        if bars.empty or (self.last_bar is not None and bars.index[-1] <= self.last_bar):
            return
        self.last_bar = bars.index[-1]
        row = add_features(bars, self.cfg.strategy).iloc[-1].to_dict()
        direction = int(np.sign(pos))

        self.bars_held = self.bars_held + 1 if direction != 0 else 0
        if direction != 0:
            new_stop = trail_stop(row, direction, self.broker.stop, self.cfg.strategy)
            if new_stop != self.broker.stop:
                self.broker.set_stop(new_stop)
                self.event("trail", stop=new_stop)

        if risk_reason:
            self.event("bar", close=row["close"], equity=equity, blocked=risk_reason)
            return
        dec = decide(row, direction, self.cfg.strategy, self.bars_held)
        self.event("bar", close=row["close"], regime=row["regime"], equity=equity,
                   position=pos, decision=dec.action, reason=dec.reason)
        if dec.action == EXIT:
            pnl = self.broker.close(row["close"])
            self.event("exit", reason=dec.reason, price=row["close"], pnl=pnl)
        elif dec.action in (ENTER_LONG, ENTER_SHORT) and self.risk.can_open(equity):
            d = 1 if dec.action == ENTER_LONG else -1
            qty = self.risk.position_size(equity, row["close"], dec.stop)
            self.broker.open(d, qty, row["close"], dec.stop)
            self.bars_held = 0
            self.event("enter", direction=d, qty=qty, price=row["close"], stop=dec.stop)

    def run(self, poll_seconds: int = 20):
        self.event("start", mode=self.mode, symbol=self.cfg.exchange.symbol,
                   testnet=self.cfg.exchange.testnet)
        while True:
            try:
                self.poll()
                if self.risk.halted and self.broker.position() == 0:
                    self.event("halted", reason=self.risk.halt_reason)
                    return
            except KeyboardInterrupt:
                raise
            except Exception as exc:  # network hiccups etc.: log and keep going
                log.exception("poll failed")
                self.event("error", error=repr(exc))
            time.sleep(poll_seconds)


def check_real_money_guard(cfg: Config, mode: str) -> None:
    if (mode == "exchange" and not cfg.exchange.testnet and not cfg.exchange.demo
            and os.environ.get("ALLOW_REAL_MONEY") != "yes"):
        raise SystemExit("Refusing to trade a real account. Set ALLOW_REAL_MONEY=yes once you have "
                         "run it on testnet and read the prop firm's rules on automated trading.")
