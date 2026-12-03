# Strategiforskning – resultat (körd 2026-12-03)

Data: Coinbase BTC/ETH/SOL-USD, timdata dec 2020 – dec 2026 (SOL från jun 2021).
Metod: se `scripts/research.py`. Urvalskriterier bestämda innan körningen.
Holdout-år: 2025-12-03 – 2026-12-03, orört tills urvalet var gjort.

## Utfall
- 4 av 27 kandidater klarade urvalet på utvecklingsperioden:
  breakout BTC 4h, tsmom ETH 4h, tsmom BTC 4h, tsmom BTC 1d.
- **Alla fyra var negativa på holdout-året med vanliga avgifter** (Sharpe −0,26 till −0,61,
  avkastning −0,9 % till −1,5 % vid 0,5 % risk per affär).
- De tappade lite medan marknaden föll 35–48 %, men tjänade inte på fallet trots att de
  får blanka.
- Med låga maker-avgifter var en av fyra positiv (tsmom ETH 4h, Sharpe 0,65). Det räcker
  inte som bevis.
- Mean reversion var negativ eller noll i alla 9 varianter.

## Slutsats
Ingen kandidat har visat en edge som håller på ny data. När man testar 27 varianter
förväntas några klara urvalet av ren slump, och holdout-året är förenligt med att
det var just det som hände. **Kör inte någon av dem med riktiga pengar.**

`research_output.txt` är den fullständiga körningen, `research.json` innehåller alla siffror.
