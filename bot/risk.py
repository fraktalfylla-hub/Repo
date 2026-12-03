"""Hard, deterministic risk layer. Nothing else in the bot can override it.

- Drawdown limit: flatten and halt permanently (latched until a human resets state).
- Daily loss limit: flatten and block new trades until the next trading day.
- Profit target (challenge mode): flatten and stop once reached.
- Kill-switch file: flatten and halt while the file exists.
- Position size: fixed fraction of equity at risk to the stop, capped by max leverage.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

from .config import RiskConfig


class RiskEngine:
    def __init__(self, cfg: RiskConfig, initial_equity: float, base_dir: str | Path = "."):
        self.cfg = cfg
        self.initial = initial_equity
        self.peak = initial_equity
        self.day_key = None
        self.day_start = initial_equity
        self.halted = False
        self.halt_reason = ""
        self.base_dir = Path(base_dir)

    # ---- state -----------------------------------------------------------------
    def update(self, equity: float, ts: datetime) -> None:
        key = (ts - timedelta(hours=self.cfg.day_reset_hour_utc)).date()
        if key != self.day_key:
            self.day_key = key
            self.day_start = equity
        self.peak = max(self.peak, equity)

        if self.halted:
            return
        ref = self.peak if self.cfg.trailing_drawdown else self.initial
        if equity <= ref * (1 - self.cfg.max_drawdown):
            self._halt(f"max drawdown {self.cfg.max_drawdown:.1%} hit (equity {equity:.2f})")
        elif self.cfg.profit_target is not None and equity >= self.initial * (1 + self.cfg.profit_target):
            self._halt(f"profit target {self.cfg.profit_target:.1%} reached")

    def _halt(self, reason: str) -> None:
        self.halted, self.halt_reason = True, reason

    # ---- checks ----------------------------------------------------------------
    def daily_loss_hit(self, equity: float) -> bool:
        return equity <= self.day_start * (1 - self.cfg.max_daily_loss)

    def kill_file_present(self) -> bool:
        return bool(self.cfg.kill_switch_file) and (self.base_dir / self.cfg.kill_switch_file).exists()

    def flatten_reason(self, equity: float) -> str | None:
        """Reason to close everything now, or None."""
        if self.halted:
            return self.halt_reason
        if self.kill_file_present():
            return "kill-switch file present"
        if self.daily_loss_hit(equity):
            return f"daily loss {self.cfg.max_daily_loss:.1%} hit"
        return None

    def can_open(self, equity: float) -> bool:
        return self.flatten_reason(equity) is None

    def position_size(self, equity: float, entry: float, stop: float) -> float:
        dist = abs(entry - stop)
        if dist <= 0 or entry <= 0 or equity <= 0:
            return 0.0
        qty_by_risk = equity * self.cfg.risk_per_trade / dist
        qty_by_leverage = equity * self.cfg.max_position_frac / entry
        return min(qty_by_risk, qty_by_leverage)

    # ---- persistence (live loop) -----------------------------------------------
    def to_dict(self) -> dict:
        return {
            "initial": self.initial, "peak": self.peak, "day_start": self.day_start,
            "day_key": self.day_key.isoformat() if self.day_key else None,
            "halted": self.halted, "halt_reason": self.halt_reason,
        }

    def load_dict(self, d: dict) -> None:
        from datetime import date
        self.initial, self.peak, self.day_start = d["initial"], d["peak"], d["day_start"]
        self.day_key = date.fromisoformat(d["day_key"]) if d.get("day_key") else None
        self.halted, self.halt_reason = d["halted"], d["halt_reason"]
