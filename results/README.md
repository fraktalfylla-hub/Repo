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

---

# Funding-rate-forskning (körd 2026-12-03)

Data: Hyperliquid funding maj 2023 – dec 2026 (BTC, ETH, SOL), Coinbase spot dagligen.
Kontroll: Kraken Futures funding sista året. Den följer Hyperliquid (korrelation ~0,5)
men ligger lägre (BTC 3,7 % mot 5,7 % per år).
Metod och kriterier: `scripts/funding_research.py`, fullständig körning i
`funding_research_output.txt`.

## B) Funding som kontrarian signal: fungerar inte
Negativ Sharpe på holdout-året för alla tre coins, och IC nära noll (|t| < 1).
Extrem funding förutsade inte nästa 3 dagars prisrörelse.

## A) Carry (köp spot + blanka perp): fungerar, men betalar lite nu
| | Utveckling (maj 2023 – nov 2025) | Holdout (dec 2025 – dec 2026) |
|---|---|---|
| BTC | 17,4 % / år | 3,0 % / år |
| ETH | 15,4 % / år | 3,0 % / år |
| SOL | 17,9 % / år | 0,7 % / år |

Avkastningen är per enhet nominellt belopp. På insatt kapital (1,2–2x) blir den lägre.
**Sharpe-värdena (1–14) är kraftigt överskattade.** Modellen ignorerar:
- skillnaden i pris mellan spot och perp (basis)
- risken att perp-benet likvideras vid en snabb uppgång
- att börsen kan gå omkull (FTX)
- att funding kan bli negativ under långa perioder

Funding har sjunkit från ~24 % (2024) till 1–6 % (2026). På dagens nivå ger carry
ungefär lika mycket som eller mindre än ett sparkonto, men med börsrisk ovanpå.
Strategin kräver två ben (spot + perp) och kan inte köras på ett propkonto.
