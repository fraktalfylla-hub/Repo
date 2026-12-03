"""Walk-forward test: pick parameters on a training window, measure on the next unseen
window, roll forward. The gap between in-sample and out-of-sample results is the most
honest overfitting check you have."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from .backtest import bars_per_year, run_backtest, with_strategy_params
from .config import Config
from .features import add_features

DEFAULT_GRID = {
    "entry_lookback": [20, 55, 100],
    "atr_stop_mult": [2.0, 3.0, 4.0],
}


def walk_forward(df: pd.DataFrame, cfg: Config, train_bars: int, test_bars: int,
                 grid: dict | None = None, min_trades: int = 5) -> dict:
    grid = grid or DEFAULT_GRID
    keys = list(grid)
    combos = [dict(zip(keys, vals)) for vals in itertools.product(*grid.values())]
    # Cfg risk profit_target must not cut runs short here
    feats_cache = {}

    def feats_for(params):
        key = tuple(sorted(params.items()))
        if key not in feats_cache:
            feats_cache[key] = add_features(df, with_strategy_params(cfg, **params).strategy)
        return feats_cache[key]

    from .strategy import REQUIRED
    need = [*REQUIRED[cfg.strategy.name], "rvol_base"]
    warm = max(int(np.argmax(feats_for(p)[need].notna().all(axis=1).to_numpy())) for p in combos)
    folds, oos_returns = [], []
    s = warm
    while s + train_bars + test_bars <= len(df):
        tr0, tr1, te1 = s, s + train_bars, s + train_bars + test_bars
        best, best_score, is_sharpe = None, -np.inf, np.nan
        for params in combos:
            c = with_strategy_params(cfg, **params)
            m = run_backtest(df, c, start=tr0, end=tr1, features=feats_for(params)).metrics
            score = m["sharpe"] if m["trades"] >= min_trades else -np.inf
            if score > best_score:
                best, best_score, is_sharpe = params, score, m["sharpe"]
        if best is None:
            best = combos[0]
        c = with_strategy_params(cfg, **best)
        oos = run_backtest(df, c, start=tr1, end=te1, features=feats_for(best))
        oos_returns.append(oos.equity.pct_change().fillna(oos.equity.iloc[0] / cfg.initial_equity - 1))
        folds.append({
            "test_start": str(df.index[tr1]), "test_end": str(df.index[te1 - 1]),
            "params": best, "in_sample_sharpe": is_sharpe,
            "oos_sharpe": oos.metrics["sharpe"], "oos_return": oos.metrics["total_return"],
            "oos_max_dd": oos.metrics["max_drawdown"], "oos_trades": oos.metrics["trades"],
        })
        s += test_bars

    if not folds:
        raise ValueError("Not enough data for one train+test fold")
    r = pd.concat(oos_returns)
    r = r[~r.index.duplicated()]
    ppy = bars_per_year(cfg.exchange.timeframe)
    curve = (1 + r).cumprod()
    return {
        "folds": folds,
        "oos_total_return": float(curve.iloc[-1] - 1),
        "oos_sharpe": float(r.mean() / r.std() * np.sqrt(ppy)) if r.std() > 0 else 0.0,
        "oos_max_drawdown": float((1 - curve / curve.cummax()).max()),
        "mean_in_sample_sharpe": float(np.nanmean([f["in_sample_sharpe"] for f in folds])),
        "oos_returns": r,
    }
