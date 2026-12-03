"""Kraken prop (Breakout) $5K plans as a 'lottery' WITHOUT any edge, on real BTC 1h prices.

Each trade: random direction at a random hour (zero edge by construction), stop STOP_DIST
from entry, risk r = min(RISK, room left to the max-loss floor), target at REWARD x r (capped
at the profit target). One trade at a time, held until stop or target. Gaps fill at the open.
Costs per side: taker 0.055 % + slippage 0.02 % on the position value.
Rules: static max loss from the start balance; daily loss 3 % of the day's starting balance.
Evaluation: reach the profit target before the floor -> pass.
Funded: 80 % split; withdraw each time profit reaches PAYOUT_AT, balance reset to start,
floor unchanged; until the floor is hit (capped at 30 payouts).
Value per attempt = P(pass) x E[payouts] - fee.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bot.data import load_csv  # noqa: E402

COST = 0.00055 + 0.0002
PLANS = {"Nybörjare": (0.10, 0.06, 45), "Mellan": (0.12, 0.05, 33), "Avancerad": (0.09, 0.03, 20)}
SIZE, SPLIT, DAILY = 5000.0, 0.80, 0.03
N = 4000


def one_trade(o, h, l, c, rng, risk, reward_mult, stop_dist):
    """Returns (pnl as fraction of start balance, daily breach)."""
    i = rng.integers(0, len(c) - 2000)
    d = rng.choice((-1, 1))
    entry = c[i]
    notional = risk / stop_dist
    stop = entry * (1 - d * stop_dist)
    tgt = entry * (1 + d * stop_dist * reward_mult)
    fee_in = notional * COST
    for j in range(i + 1, len(c)):
        if (d > 0 and l[j] <= stop) or (d < 0 and h[j] >= stop):
            px = min(o[j], stop) if d > 0 else max(o[j], stop)
            pnl = notional * d * (px / entry - 1) - fee_in - notional * COST
            return pnl, pnl <= -DAILY
        if (d > 0 and h[j] >= tgt) or (d < 0 and l[j] <= tgt):
            return notional * d * (tgt / entry - 1) - fee_in - notional * COST, False
    return 0.0, False


def run_to(o, h, l, c, rng, eq, up, floor, risk_cap, reward, stop_dist):
    """Trade from eq until eq >= up (True) or eq <= floor / daily breach (False)."""
    while True:
        risk = min(risk_cap, eq - floor - 0.002)
        if risk <= 0.001:
            return False, eq
        mult = min(reward, (up - eq) / risk + 2.2 * COST / stop_dist)   # net of fees
        pnl, breach = one_trade(o, h, l, c, rng, risk, mult, stop_dist)
        eq += pnl
        if breach or eq <= floor:
            return False, eq
        if eq >= up - 1e-9:
            return True, eq


def main():
    df = load_csv(ROOT / "data/coinbaseexchange_BTCUSD_1h.csv")
    o, h, l, c = (df[k].to_numpy() for k in ("open", "high", "low", "close"))
    rng = np.random.default_rng(1)
    print("Zero-edge simulation on real BTC 1h prices, $5K, 80 % split, static max loss.\n")
    print(f"{'plan':10} {'risk':>5} {'R:R':>4} {'stop':>5} {'payout at':>9} | {'P(pass)':>7} "
          f"{'theory':>6} | {'E[payouts]':>10} | {'value/attempt':>13}")
    for name, (target, maxloss, fee) in PLANS.items():
        for risk, reward, stop_dist, payout_at in ((0.025, 2.0, 0.02, 0.05), (0.025, 3.0, 0.03, 0.05),
                                                   (0.015, 2.0, 0.02, 0.03)):
            risk_eff = min(risk, maxloss - 0.003)
            passed = sum(run_to(o, h, l, c, rng, 0.0, target, -maxloss, risk_eff, reward, stop_dist)[0]
                         for _ in range(N))
            p = passed / N
            pays = []
            for _ in range(N // 2):
                total = 0.0
                for _ in range(30):
                    ok, _ = run_to(o, h, l, c, rng, 0.0, payout_at, -maxloss, risk_eff, reward, stop_dist)
                    if not ok:
                        break
                    total += payout_at
                pays.append(total * SPLIT * SIZE)
            ep = float(np.mean(pays))
            print(f"{name:10} {risk_eff:5.1%} {reward:4.0f} {stop_dist:5.0%} {payout_at:9.0%} | {p:7.1%} "
                  f"{maxloss / (target + maxloss):6.1%} | {ep:9.0f}$ | {p * ep - fee:+12.1f}$")
    print(f"\nUpper bound for E[payouts] without edge: split x max loss x size "
          f"(Nybörjare {SPLIT * 0.06 * SIZE:.0f}$, Mellan {SPLIT * 0.05 * SIZE:.0f}$, Avancerad {SPLIT * 0.03 * SIZE:.0f}$)")


if __name__ == "__main__":
    main()
