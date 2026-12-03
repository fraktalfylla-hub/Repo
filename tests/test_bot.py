import copy
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from bot.backtest import run_backtest
from bot.config import Config, RiskConfig, load_config, validate
from bot.data import synthetic_ohlcv
from bot.features import add_features
from bot.live import PaperBroker
from bot.prop import judge, simulate_challenges
from bot.risk import RiskEngine


def ts(day, hour=12):
    return datetime(2024, 1, day, hour, tzinfo=timezone.utc)


@pytest.fixture(scope="module")
def df():
    return synthetic_ohlcv(n=6000, seed=1)


# ---------------------------------------------------------------- risk engine
def test_position_size_risks_fixed_fraction():
    r = RiskEngine(RiskConfig(risk_per_trade=0.01, max_position_frac=100), 10_000)
    qty = r.position_size(10_000, entry=100, stop=95)
    assert qty * 5 == pytest.approx(100)  # 1% of equity lost at the stop


def test_position_size_capped_by_leverage():
    r = RiskEngine(RiskConfig(risk_per_trade=0.01, max_position_frac=1.0), 10_000)
    assert r.position_size(10_000, entry=100, stop=99.99) * 100 == pytest.approx(10_000)


def test_drawdown_halt_is_latched():
    r = RiskEngine(RiskConfig(max_drawdown=0.05), 10_000)
    r.update(9_400, ts(1))
    assert r.halted
    r.update(20_000, ts(5))
    assert r.halted and not r.can_open(20_000)


def test_trailing_drawdown_uses_peak():
    r = RiskEngine(RiskConfig(max_drawdown=0.05, trailing_drawdown=True), 10_000)
    r.update(12_000, ts(1))
    r.update(11_500, ts(1, 13))     # 4.2% below the 12k peak -> still fine
    assert not r.halted
    r.update(11_390, ts(1, 14))     # below 12_000 * 0.95
    assert r.halted


def test_daily_loss_blocks_then_resets():
    r = RiskEngine(RiskConfig(max_daily_loss=0.02, max_drawdown=0.5), 10_000)
    r.update(10_000, ts(1, 1))
    r.update(9_790, ts(1, 5))
    assert r.flatten_reason(9_790) is not None
    r.update(9_790, ts(2, 1))  # new day: new day-start equity
    assert r.can_open(9_790)


def test_day_reset_hour():
    r = RiskEngine(RiskConfig(max_daily_loss=0.02, max_drawdown=0.5, day_reset_hour_utc=22), 10_000)
    r.update(10_000, ts(1, 21))
    r.update(9_700, ts(1, 23))      # after 22:00 -> new trading day starts here
    assert r.can_open(9_700)


def test_profit_target_halts():
    r = RiskEngine(RiskConfig(profit_target=0.1), 10_000)
    r.update(11_001, ts(1))
    assert r.halted and "target" in r.halt_reason


def test_kill_file(tmp_path):
    r = RiskEngine(RiskConfig(), 10_000, base_dir=tmp_path)
    assert r.can_open(10_000)
    (tmp_path / "STOP").touch()
    assert r.flatten_reason(10_000) == "kill-switch file present"


def test_risk_state_roundtrip():
    r = RiskEngine(RiskConfig(), 10_000)
    r.update(10_500, ts(3))
    r2 = RiskEngine(RiskConfig(), 1)
    r2.load_dict(r.to_dict())
    assert r2.to_dict() == r.to_dict()


# ---------------------------------------------------------------- config
def test_config_rejects_limits_looser_than_prop():
    cfg = Config()
    cfg.risk.max_daily_loss = 0.06
    with pytest.raises(ValueError):
        validate(cfg)


def test_config_requires_trailing_when_firm_trails():
    cfg = Config()
    cfg.prop.trailing_drawdown = True
    with pytest.raises(ValueError):
        validate(cfg)


def test_example_config_loads():
    load_config("config.example.yaml")


# ---------------------------------------------------------------- backtest
def test_no_lookahead(df):
    """Changing the future must not change anything before it."""
    cfg = Config()
    cut = 4000
    base = run_backtest(df, cfg)
    tampered = df.copy()
    tampered.iloc[cut:, :4] *= 1.5
    tampered.loc[tampered.index[cut:], "high"] *= 1.1
    alt = run_backtest(tampered, cfg)
    pd.testing.assert_series_equal(base.equity.iloc[:cut], alt.equity.iloc[:cut])


def test_features_no_lookahead(df):
    cfg = Config().strategy
    full = add_features(df, cfg)
    part = add_features(df.iloc[:3000], cfg)
    cols = ["ema_fast", "ema_slow", "atr", "entry_high", "exit_low", "rvol"]
    pd.testing.assert_frame_equal(full[cols].iloc[:3000], part[cols])


def test_costs_reduce_returns(df):
    cfg = Config()
    free = copy.deepcopy(cfg)
    free.costs.taker_fee = free.costs.slippage = 0.0
    assert run_backtest(df, free).metrics["total_return"] > run_backtest(df, cfg).metrics["total_return"]


def test_stop_gap_fills_at_open():
    """A long whose next bar gaps below the stop must fill at the open, not the stop."""
    n = 400
    idx = pd.date_range("2024-01-01", periods=n, freq="h", tz="UTC")
    close = np.linspace(100, 200, n)          # steady uptrend -> long entry
    df = pd.DataFrame({"open": close, "high": close * 1.001, "low": close * 0.999,
                       "close": close, "volume": 1.0}, index=idx)
    df.iloc[-5:, :4] = 50.0                   # crash far through any stop
    cfg = Config()
    cfg.strategy.vol_baseline = 50
    cfg.strategy.vol_window = 10
    cfg.strategy.ema_slow = 100
    cfg.strategy.ema_fast = 20
    cfg.costs.slippage = 0.0
    res = run_backtest(df, cfg)
    stops = [t for t in res.trades if t.reason == "stop"]
    assert stops and stops[-1].exit == pytest.approx(50.0)


def test_equity_never_below_zero_and_halt_flattens(df):
    cfg = Config()
    cfg.risk.max_drawdown = 0.02
    res = run_backtest(df, cfg)
    assert (res.equity > 0).all()
    if res.halt_reason:
        assert res.position.iloc[-1] == 0


# ---------------------------------------------------------------- prop judge
def _fake_result(equity, worst=None):
    from bot.backtest import BacktestResult
    idx = pd.date_range("2024-01-01", periods=len(equity), freq="6h", tz="UTC")
    eq = pd.Series(equity, index=idx, dtype=float)
    w = pd.Series(worst if worst is not None else equity, index=idx, dtype=float)
    return BacktestResult(eq, w, pd.Series(0.0, index=idx), [], "")


def test_judge_daily_breach_uses_intrabar_worst():
    cfg = Config()
    res = _fake_result([10_000, 10_000, 10_000, 10_000, 10_100],
                       worst=[10_000, 9_400, 10_000, 10_000, 10_100])
    assert judge(res, cfg)[0] == "fail_daily"


def test_judge_pass_and_timeout():
    cfg = Config()
    assert judge(_fake_result([10_000, 10_500, 11_000]), cfg)[0] == "pass"
    assert judge(_fake_result([10_000, 10_200, 10_300]), cfg)[0] == "timeout"


def test_judge_drawdown():
    cfg = Config()
    res = _fake_result([10_000, 9_600, 9_600, 9_600, 9_600, 9_200, 9_200, 9_200, 9_200, 8_950])
    assert judge(res, cfg)[0] == "fail_drawdown"


def test_challenge_simulation_runs(df):
    out = simulate_challenges(df, Config(), n_starts=10)
    total = out["pass_rate"] + out["fail_daily_rate"] + out["fail_drawdown_rate"] + out["timeout_rate"]
    assert total == pytest.approx(1.0)


# ---------------------------------------------------------------- paper broker
def test_paper_broker_round_trip_costs():
    cfg = Config()
    b = PaperBroker(cfg)
    b.open(1, 1.0, 100.0, 90.0)
    pnl = b.close(100.0)
    assert pnl < 0 and b.position() == 0
    assert b.equity(100.0) == pytest.approx(cfg.initial_equity + pnl - 100 * (1 + cfg.costs.slippage) * cfg.costs.taker_fee)


# ---------------------------------------------------------------- live loop (fake exchange)
class FakeExchange:
    """Replays synthetic candles; `now` advances one bar per poll."""
    def __init__(self, df):
        self.df, self.i = df, 1300

    def now(self):
        return self.df.index[self.i] + pd.Timedelta(hours=1, seconds=5)

    def fetch_ticker(self, symbol):
        return {"last": float(self.df["close"].iloc[self.i])}

    def fetch_ohlcv(self, symbol, tf, since=None, limit=1000):
        sub = self.df.iloc[: self.i + 1]
        ms = [int(t.timestamp() * 1000) for t in sub.index]
        rows = [[m, *r] for m, r in zip(ms, sub.to_numpy().tolist()) if m >= since]
        return rows[:limit]

    id = "fake"

    def milliseconds(self):
        return int(self.now().value // 10**6)


def test_paper_runner(tmp_path, monkeypatch, df):
    import bot.live as live
    fake = FakeExchange(df)
    monkeypatch.setattr(live, "make_data_exchange", lambda *a, **k: (fake, "BTC/USDT:USDT"))
    monkeypatch.setattr(live.pd.Timestamp, "now", classmethod(lambda cls, tz=None: fake.now()))
    cfg = Config()
    runner = live.Runner(cfg, "paper", base_dir=tmp_path)
    for _ in range(600):
        runner.poll()
        fake.i += 1
    events = (tmp_path / "logs" / "events_paper.jsonl").read_text().splitlines()
    kinds = {__import__("json").loads(e)["event"] for e in events}
    assert "bar" in kinds and "enter" in kinds
    # state survives a restart
    again = live.Runner(cfg, "paper", base_dir=tmp_path)
    assert again.broker.state() == runner.broker.state()
    assert again.last_bar == runner.last_bar


# ---------------------------------------------------------------- strategies / resampling
@pytest.mark.parametrize("name", ["breakout", "meanrev", "tsmom"])
def test_no_lookahead_all_strategies(df, name):
    cfg = Config()
    cfg.strategy.name = name
    cfg.strategy.mom_lookback = 200
    cut = 4000
    tampered = df.copy()
    tampered.iloc[cut:, :4] *= 0.6
    a, b = run_backtest(df, cfg), run_backtest(tampered, cfg)
    pd.testing.assert_series_equal(a.equity.iloc[:cut], b.equity.iloc[:cut])
    assert len(a.trades) > 0


def test_meanrev_max_hold_exit():
    from bot.strategy import EXIT, decide
    from bot.config import StrategyConfig
    cfg = StrategyConfig(name="meanrev", mr_max_hold=5)
    row = {"close": 100.0, "ema_slow": 90.0, "atr": 1.0, "z": -1.0, "regime": "trend_up"}
    assert decide(row, 1, cfg, bars_held=4).action != EXIT
    assert decide(row, 1, cfg, bars_held=5).action == EXIT
    assert decide({**row, "z": 0.1}, 1, cfg, bars_held=1).action == EXIT


def test_unknown_strategy_rejected():
    from bot.strategy import decide
    from bot.config import StrategyConfig
    with pytest.raises(ValueError):
        decide({"regime": "trend_up"}, 0, StrategyConfig(name="nope"))


def test_resample_4h():
    from bot.data import resample_ohlcv
    d = synthetic_ohlcv(n=49, seed=2)            # 12 full 4h buckets + 1 partial
    r = resample_ohlcv(d, "4h")
    assert len(r) == 12
    first = d.iloc[:4]
    assert r.iloc[0]["open"] == first["open"].iloc[0]
    assert r.iloc[0]["high"] == first["high"].max()
    assert r.iloc[0]["low"] == first["low"].min()
    assert r.iloc[0]["close"] == first["close"].iloc[-1]


def test_bybit_broker_constructs_with_fake_exchange(monkeypatch):
    """Catches wiring errors (e.g. missing imports) in the live exchange path."""
    import bot.live as live

    class FakeCcxt:
        def load_markets(self):
            pass

        def market(self, symbol):
            return {"id": "BTCUSDT", "limits": {"amount": {"min": 0.001}}}

    calls = {}

    def fake_make_exchange(cfg, authenticated=False, testnet=None):
        calls["auth"] = authenticated
        return FakeCcxt()

    monkeypatch.setattr(live, "make_exchange", fake_make_exchange)
    b = live.BybitBroker(Config())
    assert calls["auth"] is True and b.market["id"] == "BTCUSDT"


def test_make_exchange_demo_routes_private_calls_to_demo(monkeypatch):
    from bot.data import make_exchange
    monkeypatch.setenv("BYBIT_API_KEY", "k")
    monkeypatch.setenv("BYBIT_API_SECRET", "s")
    cfg = load_config("config.hyro.example.yaml")
    assert "api-demo" in make_exchange(cfg.exchange, authenticated=True).urls["api"]["private"]
    assert "api-demo" not in make_exchange(cfg.exchange, testnet=False).urls["api"]["public"]


def test_judge_consistency_rule_blocks_one_big_day():
    cfg = Config()
    cfg.prop.profit_target, cfg.prop.max_day_profit_share = 0.05, 0.4
    # +5 % in one day (6h bars, 4 per day) -> target hit but one day = 100 % of profit
    res = _fake_result([10_000, 10_200, 10_400, 10_500, 10_500, 10_500])
    assert judge(res, cfg)[0] == "timeout"
    cfg.prop.max_day_profit_share = None
    assert judge(res, cfg)[0] == "pass"


def test_judge_daily_limit_on_initial_balance():
    cfg = Config()
    cfg.prop.daily_loss_base = "initial"
    cfg.prop.profit_target = 0.5
    # day 1 ends at 12_000; day 2 drops 550 (4.6 % of day start but 5.5 % of initial) -> fail
    res = _fake_result([11_000, 11_500, 12_000, 12_000, 12_000, 11_450, 11_450, 11_450])
    assert judge(res, cfg)[0] == "fail_daily"
