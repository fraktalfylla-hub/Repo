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

---

# Daytrading-forskning (körd 2026-12-03)

15-minutersdata BTC/ETH dec 2020 – dec 2026 (Coinbase). Parametrarna låstes innan körningen,
ingenting optimerades. Allt stängs samma dag. Long och short. Fullständig körning:
`daytrade_research_output.txt`, metod: `scripts/daytrade_research.py`.

| Strategi | BTC utveckling → holdout | ETH utveckling → holdout |
|---|---|---|
| Opening range breakout (USA-öppning) | +0,03 R → **−0,15 R** | +0,07 R → **−0,08 R** |
| Asien-intervall vid London-öppning | −0,10 R → −0,04 R | −0,03 R → +0,02 R |
| VWAP-reversion | −0,36 R → −0,48 R | −0,33 R → −0,51 R |

- **Ingen strategi klarade kraven** (utveckling > 0 med t ≥ 2 och holdout > 0).
- **Avgifterna avgör.** Opening range breakout hade +0,13–0,15 R per affär *före* avgifter
  under utvecklingsperioden, men avgifterna tog 0,08–0,10 R, och på holdout-året försvann
  även bruttoedgen.
- VWAP-reversion var negativ redan före avgifter: priset fortsatte oftare än det vände.
- HyroTrader-provperioden: 0–3 % klarade, oavsett strategi och risk. Högre risk gav bara fler
  underkända.

---

# Nivåer: studsar eller bryter priset? (körd 2026-12-03)

15-minutersdata BTC/ETH 2020–2026. Nivåer: gårdagens högsta/lägsta, förra veckans
högsta/lägsta och runda tal (BTC per 5 000, ETH per 250). Vid första beröringen mäts två
motsatta 1:1-affärer: studs (limit vid nivån, mot rörelsen) och utbrott (med rörelsen).
Fullständig körning: `level_research_output.txt`, metod: `scripts/level_research.py`.

Den första körningen hade ett mätfel: på beröringsljuset räknades priser som kan ha hänt
*före* beröringen. Det är rättat, och inga handelsregler ändrades.

- **Studs fungerar inte:** 29–47 % träff mot ~50 % för slumpen. Priset går oftare igenom
  nivån än vänder där, och det gäller trots den låga maker-avgiften.
- **Utbrott har en liten övervikt:** 50–60 % träff, men avgifterna (0,1–0,3 R per affär)
  äter upp den. Ingen variant klarade kraven.
- Bästa kandidat: ETH förra veckans högsta/lägsta, utbrott, 1 %: +0,05 R (t 0,7) och
  +0,15 R på holdout, men bara 45 affärer det året. Inte signifikant, men värd att bevaka.

---

# Schemalagda makrohändelser: Fed-räntebesked, FOMC (körd 2026-12-03)

Räntebesked kl. 14:00 New York-tid, datum hämtade från Feds egen kalender (56 möten
2021–2026, 47 med kursdata). 15-minutersdata BTC/ETH. Tester bestämda i förväg:
följ första 15-minutersrörelsen efter beskedet (stopp på andra sidan ljuset, ut efter 4 h),
gå emot den (samma regler) och drift (long 24 h före beskedet). Fullständig körning:
`event_research_output.txt`, metod: `scripts/event_research.py`.

| | BTC utveckling (39) → holdout (8) | ETH utveckling (39) → holdout (8) |
|---|---|---|
| Rörelse första timmen jämfört med vanliga dagar | 2,3x → **0,9x** | 2,4x → **0,8x** |
| Följ första rörelsen | +0,31 R (t 1,2) → **−0,52 R** | +0,20 R (t 1,0) → **−0,34 R** |
| Gå emot första rörelsen | −0,54 R (t −3,8) → +0,30 R | −0,37 R (t −2,3) → 0,00 R |
| Drift 24 h före | +0,18 % → −0,71 % | +0,48 % → −1,00 % |

- **Ingenting klarade kraven.** Det som såg bäst ut 2021–2025 (följ rörelsen) vände på det
  senaste året.
- **Räntebeskeden har slutat röra kryptomarknaden.** 2021–2025 var första timmen efter
  beskedet 2,3 gånger så rörlig som en vanlig dag vid samma klockslag. Det senaste året var den
  inte rörligare alls.
- Urvalet är litet (8 möten per år), så bara en stor effekt hade kunnat synas.
- KPI och jobbrapporten (USA) är inte testade: BLS spärrar automatiska nedladdningar.

---

# Kraken prop (Breakout) $5K som lotteri, utan fördel (körd 2026-12-03)

Slumpmässig riktning (ingen fördel), verkliga BTC-timpriser, avgifter, fast maxförlust, 3 %
daglig gräns räknad på dagens startsaldo, 80 % vinstdelning, uttag vid +5 %.
Metod: `scripts/prop_lottery.py`, körning: `prop_lottery_output.txt`.

| Plan (avgift) | Chans att klara | Snitt ut per finansierat konto | Snitt per köpt försök |
|---|---|---|---|
| Nybörjare (45 $) | 32 % | 220 $ | **+27 $** |
| Mellan (33 $) | 25 % | 178 $ | +11 $ |
| Avancerad (20 $) | 21 % | 105 $ | +2 $ |

Bäst: 2,5 % risk, stopp 3 % från ingången, 1:3. Litet plus i snitt, men stor spridning (två
av tre försök förlorar avgiften). Beror på att firman betalar ut utan extra villkor.

---

# Mynt mot mynt på Hyperliquid, topp 20 efter volym (körd 2026-12-03)

Varje vecka: köp de starkaste och blanka de svagaste mynten (eller tvärtom efter funding).
94 olika mynt över tiden, inga överlevnadsfel. Körning: `xs_research_output.txt`.

| Signal | Utveckling 2023–2025 | Holdout-året |
|---|---|---|
| Momentum 7 dagar | −23 %/år | +7 % |
| Momentum 28 dagar | +14 %/år (Sharpe 0,53) | **−15 %** |
| Funding 7 dagar (inkassera funding) | −26 %/år | −25 % |

- **Ingenting klarade kraven.** 28-dagarsmomentum klarade utvecklingsperioden precis, men
  förlorade på holdout-året.
- Fundingstrategin tjänade 10–15 % per år i funding men förlorade 28–31 % på priset: mynten
  med hög funding fortsatte uppåt.

---

# Nya vinklar: CME-gap, extremdagar, volatilitetskompression, parhandel (körd 2026-12-12)

Timdata BTC/ETH/SOL, regler bestämda i förväg, samma holdout-år som tidigare.
Metod: `scripts/structural_research.py`, körning: `structural_research_output.txt`.

| Idé | Resultat |
|---|---|
| **CME-gap fylls** (handla tillbaka mot fredagens pris) | Fungerar inte. BTC −0,27 R (t −3,2). Gapet fylls *mer sällan* än slumpen: 39 % mot ~50 %. |
| **Extremdag** (köp efter krasch, blanka efter rusning, 2,5 σ) | Fungerar inte. SOL köp efter krasch −0,70 R (t −5,1): kraschen fortsatte. |
| **Volatilitetskompression** (utbrott efter lugn period) | Klarade inte kraven, men positiv på 2 av 3 mynt i båda perioderna. |
| **Parhandel** (ETH/BTC, SOL/BTC, SOL/ETH tillbaka mot snittet) | Fungerar inte. Förhållandena trendar i stället för att vända. |

## Kompressionen testad på nya mynt (`scripts/squeeze_oos.py`)
Samma regler, oförändrade, på 12 likvida Hyperliquid-mynt som inte ingick (dagsdata):
+0,24 R per affär och positiv på 10 av 12 mynt, **men** t 0,96 (månadssnitt) och ±0 det
senaste året (2024 +0,90 R, 2025 +0,42 R, 2026 −0,03 R). **Klarar inte kraven.** Antingen
slump, eller en effekt som har försvunnit.

---

# Positionering: likvidationer, öppna positioner, long/short-kvot (körd 2026-12-12)

Data: Coinalyze, dagligen nov 2022 – dec 2026, 19 stora mynt, öppna positioner och
likvidationer summerade över Binance, Bybit och OKX. Regler bestämda i förväg.
Metod: `scripts/positioning_research.py` (hämtning: `scripts/fetch_coinalyze.py`),
körning: `positioning_research_output.txt`.

| Variant | Utveckling (R per affär) | Holdout-året | Mynt med plus |
|---|---|---|---|
| Köp efter våg av likviderade långa | +0,16 (t 1,7), 756 affärer | **−0,10** | 14/19 |
| Blanka efter våg av likviderade korta | −0,12 | +0,05 | 6/19 |
| Köp när de flesta är korta och fler tillkommer | +0,16 (t 1,1) | −0,03 | 11/19 |
| **Blanka när de flesta är långa och fler tillkommer** | +0,11 (t 0,8) | **+0,32**, 84 affärer, 62 % vinst | 13/19 |
| Mynt mot mynt: köp där positioner stängs, blanka där de ökar | −29 %/år | +2 %/år | |

- **Ingenting klarade kraven** (t ≥ 2 på utvecklingsperioden och plus på holdout).
- "Köp efter likvidationsvåg" var nära på utvecklingsperioden men förlorade på holdout-året.
- **"Blanka trängda långa" är den enda som var positiv i båda perioderna** och på 13 av 19
  mynt. Utvecklingsresultatet är för svagt för att räknas som bevisat. Den kan testas framåt på
  papper med ny data, men det kräver ett halvår för ett användbart antal affärer
  (~100 affärer per år över alla mynt).

---

# Nya listningar, Coinbase-premien, köp/säljtryck (körd 2026-12-13)

Metod: `scripts/flow_research.py`, körning: `flow_research_output.txt`. Regler bestämda i förväg.

| Test | Utveckling | Holdout | Klarar |
|---|---|---|---|
| Blanka nya Hyperliquid-listningar dag 2–15 (BTC-hedgat) | −0,7 % per affär (2023–24) | +8,2 % (2025–26), men −3 % 2026 | Nej |
| **Coinbase-premien BTC**, veckovis long/short | **+39 %/år, t 1,69** | **+151 %/år** | Nej (t < 2) |
| Coinbase-premien BTC, bara starka signaler | +18 %/år, t 1,35 | +20 %/år | Nej |
| Coinbase-premien ETH | −6 % till +7 %/år | +14 till +64 %/år | Nej |
| Köp mynt med mest aggressiva köp, blanka minst | −1 %/år | −29 %/år | Nej |

## Coinbase-premien BTC: den starkaste kandidaten hittills
Klarade inte kravet (t 1,69 mot 2), men kontroller i efterhand (utforskande, inte förregistrerat):
- Positiv varje kalenderår 2022–2026, träff 50–61 % av veckorna.
- Låg samvariation med vanlig trendföljning (0,22); en 4-veckors trendstrategi gav +33 %/år
  respektive +35 % på samma perioder.
- Premien förutsäger nästa dag, dagen därpå och dag 3–7 även när man tar hänsyn till senaste
  veckans prisrörelse: t ≈ +3 på utvecklingsperioden, t ≈ +1,5 på holdout-året (samma tecken).
- Känslig för exakt vilken dag signalen läses: en dag gammal signal gav bara +5 %/år på
  utvecklingsperioden, medan en dags senare ingång gav +46 %/år.
Bedömning: troligen ett verkligt men svagt samband. Behöver ett framåttest på ny data innan
pengar används.
