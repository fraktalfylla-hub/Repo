# cryptobot – regelbaserad tradingbot för Bybit / propkonton

En trendföljande bot för USDT-perpetuals på Bybit med en hård, deterministisk riskmotor
byggd kring propfirmors regler (daglig förlustgräns, max drawdown, vinstmål).

> **Ingen garanti för vinst.** Koden är testad mot syntetisk data och en fejkad börs.
> `BybitBroker` (riktiga ordrar) är **inte** körd mot Bybits API ännu – kör den på
> testnet först och kontrollera saldo, position och stop-loss i Bybits gränssnitt.

## Innan du kopplar den till ett propkonto
1. **Läs firmans regler om automatisk handel.** Många förbjuder eller begränsar bots/EA:s,
   HFT eller copy-trading. Bryter du mot det kan kontot ogiltigförklaras även om du är i vinst.
2. Skriv in firmans **aktuella** regler under `prop:` i `config.yaml`. Standardvärdena är
   platshållare, inte någon specifik firmas siffror.
3. Kör `challenge` på riktig historik och se hur ofta strategin hade klarat utmaningen.

## Kom igång
```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
cp config.example.yaml config.yaml

.venv/bin/python -m bot fetch --days 1100        # hämta BTC-timdata från Bybit
.venv/bin/python -m bot backtest --trades 10     # backtest med avgifter + slippage
.venv/bin/python -m bot walkforward              # out-of-sample-test av parametrar
.venv/bin/python -m bot challenge --runs 300     # simulera propfirm-utmaningar
.venv/bin/python -m bot run --mode paper         # papperstrading på riktiga priser
```
Testa utan nätverk: lägg till `--synthetic` (påhittad data – säger inget om verkliga marknader).

### Testnet och riktigt konto
```bash
export BYBIT_API_KEY=...  BYBIT_API_SECRET=...   # API-nyckel UTAN uttagsrätt
.venv/bin/python -m bot run --mode exchange       # testnet: true i config.yaml
```
För ett riktigt konto (t.ex. en prop-underkonto): sätt `testnet: false` och
`ALLOW_REAL_MONEY=yes`. Utan båda vägrar boten starta.

## Hur den fungerar
| Del | Fil | Vad |
|---|---|---|
| Features | `bot/features.py` | EMA, ATR, Donchian-kanaler, realiserad volatilitet, regim (trend upp/ner, kris). Bara data fram till och med aktuellt ljus. |
| Strategier | `bot/strategy.py` | Välj med `strategy.name`. **breakout**: köp/blanka när priset bryter N-ljuskanalen i EMA-trendens riktning, ut på kortare kanal eller ATR-trailing stop. **meanrev**: köp dippar i upptrend (z-score under −2), ut vid medelvärdet, efter max hålltid eller på fast stop. **tsmom**: lång när avkastningen över X dagar är positiv, kort när negativ. Ingen strategi tar nya affärer i kris-regim. |
| Forskning | `scripts/research.py` | Förregistrerad sökning: 3 strategier × 3 coins × 3 tidsramar med walk-forward och ett orört holdout-år. Se `results/`. |
| Risk | `bot/risk.py` | Positionsstorlek = 0,5 % av kapitalet i risk till stoppen. Daglig förlustgräns → stänger allt resten av dagen. Max drawdown → stänger allt och stannar för gott. Vinstmål → stannar. Filen `STOP` → stänger allt direkt. |
| Backtest | `bot/backtest.py` | Beslut på stängning, utförande på nästa öppning, stopp inom ljuset, gap fylls på öppningen, avgift + slippage på varje fill. Mäter även **sämsta equity inne i varje ljus**. |
| Walk-forward | `bot/walkforward.py` | Väljer parametrar på 180 dagar, testar på nästa 60, rullar framåt. Stor skillnad mellan in-sample och out-of-sample = överanpassning. |
| Prop-simulator | `bot/prop.py` | Startar en utmaning på många ställen i historiken och dömer mot firmans regler på sämsta intrabar-equity. |
| Live | `bot/live.py` | Var 20:e sekund: kollar riskgränser mot aktuellt pris (stänger direkt vid brott). Varje nytt stängt ljus: strategibeslut. Varje order har en stop-loss **på börsen**, så den skyddar även om boten kraschar. Allt loggas i `logs/events_*.jsonl`, tillståndet sparas i `logs/state_*.json`. |

## Riskgränser: två nivåer
`risk:` är botens egna gränser, `prop:` är firmans. Boten vägrar starta om dess gränser inte
är strängare än firmans. Behåll gärna ~40 % marginal: priset kan gapa förbi en stop, och
firmor mäter ofta equity i realtid inklusive orealiserad förlust.

## Vad syntetiska testkörningen visade (bara för att förstå avvägningarna)
Med 0,5 % risk per affär klarade strategin nästan aldrig ett mål på 10 % på 30 dagar. Den
slog sällan i förlustgränserna, men nådde inte heller målet i tid. Det är den grundläggande
avvägningen med propkonton: för att nå målet snabbt krävs högre risk, och högre risk ökar
chansen att bryta gränserna. Använd `challenge` på riktig data och prova `risk_per_trade`
0,005–0,015 för att se var balansen ligger.

## Tester
```bash
.venv/bin/python -m pytest -q
```
Bland annat: ingen look-ahead (att ändra framtida data ändrar inte tidigare resultat),
gap genom stop fylls på öppningen, spärrar låser sig, regler bedöms på intrabar-equity,
och live-loopen klarar omstart.
