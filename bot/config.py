"""Configuration: plain dataclasses loaded from YAML. All risk numbers live here."""
from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path

import yaml


@dataclass
class ExchangeConfig:
    id: str = "bybit"
    symbol: str = "BTC/USDT:USDT"   # USDT-margined perpetual
    timeframe: str = "1h"
    testnet: bool = True            # trading account on testnet (data always from mainnet)
    demo: bool = False              # Bybit "Demo Trading" account (used by e.g. HyroTrader challenges)
    data_id: str | None = None      # optional other exchange for price data (e.g. coinbaseexchange)
    data_symbol: str | None = None  # symbol on that exchange (e.g. BTC/USD)


@dataclass
class StrategyConfig:
    name: str = "breakout"          # breakout | meanrev | tsmom
    ema_fast: int = 50
    ema_slow: int = 200
    entry_lookback: int = 55        # Donchian breakout window
    exit_lookback: int = 20         # Donchian exit window
    atr_period: int = 14
    atr_stop_mult: float = 3.0      # initial + trailing stop distance in ATRs
    allow_short: bool = True
    vol_window: int = 48            # realized-vol window (bars)
    vol_baseline: int = 1000        # bars used for the "normal" vol median
    crisis_vol_mult: float = 2.5    # rvol > mult * baseline -> crisis, no new entries
    mr_lookback: int = 20           # meanrev: moving average / std window
    mr_entry_z: float = 2.0         # meanrev: enter beyond this z-score
    mr_exit_z: float = 0.0          # meanrev: exit when z crosses back to this
    mr_max_hold: int = 30           # meanrev: max bars in a trade
    mom_lookback: int = 720         # tsmom: return lookback in bars


@dataclass
class RiskConfig:
    """The bot's own limits. These must be stricter than the prop firm's limits."""
    risk_per_trade: float = 0.005       # fraction of equity lost if the stop is hit
    max_position_frac: float = 2.0      # max notional / equity (i.e. max effective leverage)
    max_daily_loss: float = 0.02        # stop opening trades for the day at this loss
    max_drawdown: float = 0.06          # flatten + halt permanently at this drawdown
    trailing_drawdown: bool = False     # drawdown from peak equity (True) or from start (False)
    profit_target: float | None = None  # stop trading once reached (prop challenge mode)
    kill_switch_file: str = "STOP"      # create this file to flatten and halt
    day_reset_hour_utc: int = 0         # when the "trading day" starts; match your prop firm


@dataclass
class PropRulesConfig:
    """The prop firm's hard rules, copied from their CURRENT terms. Used to judge
    pass/fail in the challenge simulator and as a sanity check against RiskConfig."""
    enabled: bool = True
    daily_loss_limit: float = 0.05
    max_drawdown: float = 0.10
    trailing_drawdown: bool = False
    profit_target: float = 0.10
    max_days: int | None = 30           # None = unlimited time
    min_trading_days: int = 0
    max_risk_per_trade: float | None = 0.03
    daily_loss_base: str = "day_start"  # "day_start" or "initial" (limit is a % of the starting balance)
    max_day_profit_share: float | None = None  # e.g. 0.4: no day may exceed 40 % of the target


@dataclass
class CostConfig:
    taker_fee: float = 0.00055
    slippage: float = 0.0005            # fraction of price, applied against us on every fill


@dataclass
class Config:
    exchange: ExchangeConfig = field(default_factory=ExchangeConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    prop: PropRulesConfig = field(default_factory=PropRulesConfig)
    costs: CostConfig = field(default_factory=CostConfig)
    initial_equity: float = 10_000.0
    data_dir: str = "data"
    log_dir: str = "logs"


def _merge(obj, data: dict):
    names = {f.name: f for f in fields(obj)}
    for key, value in (data or {}).items():
        if key not in names:
            raise ValueError(f"Unknown config key: {key}")
        current = getattr(obj, key)
        if is_dataclass(current) and isinstance(value, dict):
            _merge(current, value)
        else:
            setattr(obj, key, value)
    return obj


def load_config(path: str | Path | None) -> Config:
    cfg = Config()
    if path:
        with open(path) as fh:
            _merge(cfg, yaml.safe_load(fh) or {})
    validate(cfg)
    return cfg


def validate(cfg: Config) -> list[str]:
    """Raise on impossible settings; return warnings for risky ones."""
    r, p = cfg.risk, cfg.prop
    for name in ("risk_per_trade", "max_daily_loss", "max_drawdown"):
        v = getattr(r, name)
        if not 0 < v < 1:
            raise ValueError(f"risk.{name} must be between 0 and 1, got {v}")
    warnings = []
    if p.enabled:
        if r.max_daily_loss >= p.daily_loss_limit:
            raise ValueError("risk.max_daily_loss must be below prop.daily_loss_limit")
        if r.max_drawdown >= p.max_drawdown:
            raise ValueError("risk.max_drawdown must be below prop.max_drawdown")
        if p.max_risk_per_trade is not None and r.risk_per_trade > p.max_risk_per_trade:
            raise ValueError("risk.risk_per_trade exceeds prop.max_risk_per_trade")
        if p.trailing_drawdown and not r.trailing_drawdown:
            raise ValueError("prop firm uses trailing drawdown; set risk.trailing_drawdown: true")
        if r.max_daily_loss > 0.7 * p.daily_loss_limit:
            warnings.append("risk.max_daily_loss is above 70% of the firm's limit; gaps can breach it")
        if r.max_drawdown > 0.7 * p.max_drawdown:
            warnings.append("risk.max_drawdown is above 70% of the firm's limit; gaps can breach it")
    return warnings
