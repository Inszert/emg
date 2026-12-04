# GRU: čisté, V1, V2, V3, V4, V4W – teoretický prehľad

> **TENTO DOKUMENT NIE JE SÚČASŤOU ČLÁNKU. JE TO MIMO ČLÁNKU.**

Plná verzia s obrázkami: `ROBOT_CONTROL_GRU_VERSIONS_REPORT.html`. Neobsahuje nové merania. Architektúra GRU (jedna vrstva s pozornosťou, ~4 585 parametrov) sa medzi verziami **nemenila**; menili sa dáta, kalibrácia, okno a dekodér.

| verzia | čo sa zmenilo | prečo | stav dôkazu |
|---|---|---|---|
| čisté GRU (zoo) | 6 gest, 5 ľudí, okno 0,7 s | východisko | 67,7 % na okno pri neznámom človeku (2 semená, ±15) |
| V1 | + POINT a FINGERS_IN_HLAFWAY (len Dano), 4 ľudia | robot potrebuje posun hore/dole | bez CV, bez skóre |
| V2 | UP/DOWN, Dano pod 16 sweepmi, alert orientácie pásky | sieť číta kalibrované úrovne a pokazí sa pri inej škále | experiment na 3 vyčlenených sweepoch (len Dano) |
| V3 | prechodové okná, HMM, brána 0,5/2/0,15 | pomalá odpoveď a fantómy | simulácia: latencia 1,58→0,89 s, fantóm 0,26→0,01 s, zásah 83→94 % (offline) |
| V4 | + 70 rezaných klipov, kalibrácia V2 | zámeny WAVE_RIGHT↔UP, OPEN↔DOWN, nevyvážené dáta | nezmerané (čaká na živý test); kalibrácia V2 75,9→83,4 % v benchmarku |
| V4W | okno 0,7 s v tréningu NN | V3 a V4 NN sa trénovali na 1,0 s, živo dostávajú 0,7 s | nezmerané; nie je čistý test okna (iná sada sweepov) |

**Chyba V3/V4 NN:** chýbal `--window 0.7`, sieť videla okná 60 vzoriek, živo dostáva 0,7 s natiahnuté na 60.

**HMM („sticky“):** drží presvedčenie o aktuálnom geste a aktualizuje ho s každým oknom; pokračovanie gesta 0,95, gesto→REST 0,25, gesto→iné gesto 0,01, pokračovanie REST 0,93.
**Brána:** istota ≥ 0,5, to isté gesto 2× po sebe a ≥ 0,15 s.

**Nevieme:** V1–V4W nemajú skóre na neznámom človeku a nie sú porovnateľné s čistým GRU; nič nebolo overené živým testom na hardvéri.
