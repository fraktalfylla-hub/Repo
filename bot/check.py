"""`python -m bot check`: verify the exchange connection before letting the bot trade.

Read-only by default. With --test-trade it opens the exchange's MINIMUM size, checks that
the exchange-side stop-loss is attached, moves the stop, and closes the position again.
"""
from __future__ import annotations

import time

from .config import Config
from .live import BybitBroker


def _line(ok: bool, text: str) -> None:
    print(("  OK   " if ok else "  FEL  ") + text)


def _stop_of(broker: BybitBroker) -> float | None:
    for p in broker._positions():
        v = p.get("stopLossPrice") or (p.get("info") or {}).get("stopLoss")
        if v not in (None, "", "0"):
            return float(v)
    return None


def run_check(cfg: Config, test_trade: bool) -> None:
    sym = cfg.exchange.symbol
    env = "DEMO" if cfg.exchange.demo else "TESTNET" if cfg.exchange.testnet else "RIKTIGT KONTO"
    print(f"Börs: {cfg.exchange.id}  symbol: {sym}  miljö: {env}\n")

    broker = BybitBroker(cfg)
    _line(True, "API-nyckeln accepterades och marknaderna laddades")

    m = broker.market
    min_amt = (m.get("limits", {}).get("amount", {}) or {}).get("min")
    price = float(broker.ex.fetch_ticker(sym)["last"])
    _line(True, f"pris {price:,.2f}, minsta orderstorlek {min_amt} (≈ {float(min_amt or 0) * price:,.2f} USDT)")

    bal = broker.ex.fetch_balance()
    wallet = bal["total"].get("USDT")
    _line(wallet is not None, f"USDT-saldo: {wallet}")
    pos = broker.position()
    _line(True, f"öppen position i {sym}: {pos}")
    eq = broker.equity(price)
    print(f"\n  Boten räknar kontots värde till {eq:,.2f} USDT.")
    print("  JÄMFÖR med saldot i Hyro/Bybit. Stämmer det inte: kör inte boten, säg till.\n")

    risk_amt = eq * cfg.risk.risk_per_trade
    print(f"  Med risk {cfg.risk.risk_per_trade:.2%} per affär riskerar boten ≈ {risk_amt:,.2f} USDT per affär.")
    if min_amt and float(min_amt) * price * 0.01 > risk_amt:
        print("  OBS: minsta orderstorlek är stor jämfört med risken; stoppar nära 1 % kan bli för stora.")

    if not test_trade:
        print("\nInga ordrar lades. Kör med --test-trade för att även testa order och stop-loss.")
        return

    if pos != 0:
        print("\nAvbryter testköpet: det finns redan en öppen position.")
        return
    print(f"\nTESTKÖP: köper {min_amt} {sym} till marknadspris med stop 3 % under, flyttar stoppen,")
    print("och stänger direkt. Kostar bara avgiften (några cent).")
    if input("Skriv 'ja' för att fortsätta: ").strip().lower() != "ja":
        print("Avbrutet.")
        return

    try:
        broker.open(1, float(min_amt), price, price * 0.97)
        time.sleep(3)
        pos = broker.position()
        _line(pos > 0, f"position öppnad: {pos}")
        s1 = _stop_of(broker)
        _line(s1 is not None and abs(s1 - price * 0.97) / price < 0.005, f"stop-loss på börsen: {s1}")
        broker.set_stop(price * 0.98)
        time.sleep(2)
        s2 = _stop_of(broker)
        _line(s2 is not None and abs(s2 - price * 0.98) / price < 0.005, f"stop-loss flyttad till: {s2}")
    finally:
        broker.close(price)
        time.sleep(3)
        left = broker.position()
        _line(left == 0, f"position stängd, kvar: {left}")
        if left != 0:
            print("  !! STÄNG POSITIONEN MANUELLT i Bybit/Hyro.")
