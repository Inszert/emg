# GRU verzie: bez V, s V, V1, V2, V3, V4, V4W – férové porovnanie

> **TENTO DOKUMENT NIE JE SÚČASŤOU ČLÁNKU. JE TO MIMO ČLÁNKU – INTERNÁ DOKUMENTÁCIA ROBOT CONTROL (POROVNANIE VERZIÍ GRU).**

Vizuálna verzia s animáciami: `doc/ROBOT_CONTROL_GRU_VERSIONS_REPORT.html`. Generuje `src/tools/make_gru_versions_report.py` z `src/results/gru_versions/eval.json`. Slovníček HMM / sticky / brána: `doc/ROBOT_CONTROL_V4_REPORT.html` (sekcia „Slovníček“). Kalibrácia V1 vs V2: `doc/ROBOT_CONTROL_V4.md` a V4 report, sekcia 4.

## 1. Čo sa porovnáva a ako

Sedem verzií tej istej siete (jednovrstvová GRU s pozornosťou, 4 455 parametrov pri 6 triedach, 4 585 pri 8), ktoré sa líšia receptom: dáta, gestá, prechody REST↔gesto, počet kalibrácií, okno.

**Prečo sa uložené modely nepoužili.** `ROB_CONTROL_V1…V4W` sú natrénované na všetkom (`--no-cv`), takže na vlastných nahrávkach by dali zavádzajúco vysoké skóre. Každá verzia sa preto natrénovala znova svojím receptom na jednom spoločnom tréningovom podsete a vyhodnotila na nahrávkach, ktoré nevidela.

- Vyčlenené: pre Dana, Betku, Bruna a Misa 2 najnovšie pôvodné nahrávky na gesto (UP, DOWN: 8, REST: 1) = 60 nahrávok. Automaticky rezané klipy sa nevyčleňovali; konflikt s tou istou voľnou nahrávkou nenastal.
- Prúdy: REST medzera + klip + REST medzera, 3 poradia. **S6**: 4 ľudia, 6 gest (120 udalostí); **S8**: Dano, 8 gest vrátane UP/DOWN (78 udalostí). Každý klip sa v 3 poradiach opakuje, takže udalosti nie sú nezávislé.
- Živá cesta: posledných 0,7 s → preškálovanie na počet vzoriek modelu (42 alebo 60) → kalibrácia → GRU → dekodér (HMM, alebo kĺzavý priemer 5) → skutočná `engine.Gate` → `tools/live_sim.score_stream`.
- Tréning všetkých verzií: 60 epoch, 6 reálnych kalibrácií Dana (2 najnovšie nevidia), 2 zlepenia streamov, semená 0. ± = smerodajná odchýlka medzi semenami. Pôvodne to bolo 150 epoch a 12–16 kalibrácií; **nie sú to presne tie isté modely ako v robote**.
- Rozdiely do ~2 percentuálnych bodov (a ~0,05 s) sa neradia.

**Ako som interpretoval „s V“.** „Bez V“ = recept zoo `nn-gru` (5 ľudí vrátane Barbory, 6 gest bez UP/DOWN, obyčajné okná 0,7 s, jedna odvodená kalibrácia). „S V“ = tá istá sieť na dátach robotovej verzie (4 ľudia, 8 gest vrátane UP/DOWN), obyčajné okná, jedna odvodená kalibrácia, bez ďalších vylepšení (teda „V“ bez čísla, základ pre V1…V4W).

## 2. Recepty

|  | bez V | s V | V1 | V2 | V3 | V4 |
|---|---|---|---|---|---|---|
| Dáta (ľudia) | 5 (Barbora, Betka, Bruno, Dano, Miso) | 4 (Dano, Betka, Bruno, Miso) | 4 (Dano, Betka, Bruno, Miso) | 4 (Dano, Betka, Bruno, Miso) | 4 (Dano, Betka, Bruno, Miso) | 4 (Dano, Betka, Bruno, Miso) |
| Gestá | 6 | 8 | 6 + POINT, FINGERS | 8 | 8 | 8 |
| UP / DOWN | ✗ | ✓ | ✗ | ✓ | ✓ | ✓ |
| Dano POINT / FINGERS | – | – | ✓ | – | – | – |
| Kalibrácie pri tréningu | 1 odvodená | 1 odvodená | 6 reálnych (orig. 16) | 6 reálnych (orig. 16) | 6 reálnych (orig. 12) | 6 reálnych (orig. 12) |
| Prechody REST↔gesto | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ |
| Voľné klipy | ✗ | ✗ | ✗ | ✗ | ✗ | ✓ (70) |
| Okno NN: tréning → živo | 0,7 s → 0,7 s (42 vz.) | 0,7 s → 0,7 s (42 vz.) | 0,7 s → 0,7 s (42 vz.) | 0,7 s → 0,7 s (42 vz.) | 1,0 s → 0,7 s natiahnuté (60 vz.) ⚠ | 1,0 s → 0,7 s natiahnuté (60 vz.) ⚠ |
| Pôvodne: okien / kalibrácií / epoch | 2 873 / 1 / 150 (zoo, LOPO 67,7 %) | nebola nasadená | 26 027 / 16 / 150 | 28 305 / 16 / 150 | 100 214 / 12 / 150 | 151 514 / 12 / 150 |
| Toto porovnanie: okien (semeno 0) | – | – | – | – | – | – |
| Parametre | 4 455 | 4 585 | 4 585 | 4 585 | 4 585 | 4 585 |

Príkaz V3 NN sa nezachoval; prechody, okno 1,0 s (60 vzoriek) a 12 kalibrácií vyplývajú z logu a `model.json`, `--stream-repeats 2` je prevzaté z V4. V1 používal staré dáta POINT / FINGERS_IN_HLAFWAY (Dano), ktoré 2026-12-04 nahradili znovu nahrané UP / DOWN; staré súbory sú v `_deleted/`.

## 3. Hlavné výsledky (HMM + vyvážená brána 0,5 / 2 / 0,15 s)

### S6 – 4 ľudia, 6 gest

| Verzia | udalostí | zásah % | správne % | latencia med s | latencia p90 s | návrat REST s | fantóm s/ud. | zlé výstrely/ud. | výstrely v pokoji/ud. | presnosť okien % |
|---|---|---|---|---|---|---|---|---|---|---|
| bez V | 120 | 100 | 100 | 0,92 | 1,15 | 0,88 | 0,00 | 0,01 | 0,00 | 97 |
| s V | 120 | 100 | 100 | 0,94 | 1,15 | 0,87 | 0,02 | 0,00 | 0,00 | 99 |
| V1 | 120 | 100 | 100 | 0,98 | 1,18 | 0,86 | 0,05 | 0,06 | 0,00 | 98 |
| V2 | 120 | 100 | 100 | 0,94 | 1,15 | 0,87 | 0,02 | 0,00 | 0,00 | 99 |
| V3 | 120 | 100 | 100 | 0,81 | 1,08 | 0,74 | 0,03 | 0,04 | 0,00 | 99 |
| V4 | 120 | 100 | 100 | 0,83 | 1,05 | 0,78 | 0,04 | 0,07 | 0,00 | 98 |

### S8 – Dano, 8 gest vrátane UP/DOWN

| Verzia | udalostí | zásah % | správne % | latencia med s | latencia p90 s | návrat REST s | fantóm s/ud. | zlé výstrely/ud. | výstrely v pokoji/ud. | presnosť okien % |
|---|---|---|---|---|---|---|---|---|---|---|
| s V | 78 | 100 | 100 | 0,80 | 1,05 | 0,84 | 0,00 | 0,00 | 0,00 | 97 |
| V2 | 78 | 100 | 100 | 0,80 | 1,05 | 0,84 | 0,00 | 0,00 | 0,00 | 97 |
| V3 | 78 | 100 | 100 | 0,73 | 0,91 | 0,66 | 0,00 | 0,00 | 0,00 | 98 |
| V4 | 78 | 100 | 100 | 0,74 | 0,89 | 0,68 | 0,00 | 0,00 | 0,00 | 98 |

Zásah = brána ustálila správne gesto včas. Správne = dominantná ustálená odpoveď počas udalosti. Latencia = od začiatku gesta po ustálenú správnu odpoveď. Fantóm = sekundy, keď bolo ustálené zlé gesto okolo udalosti. Presnosť okien = argmax surového výstupu po prvých 0,7 s udalosti.

## 4. Dekodér a brána (S6)

| Verzia | HMM + vyvážená: zásah % | HMM + vyvážená: latencia s | HMM + vyvážená: fantóm s | priemer 5 + vyvážená: zásah % | priemer 5 + vyvážená: latencia s | priemer 5 + vyvážená: fantóm s | priemer 5 + pôvodná brána 0,65/3/0,3: zásah % | priemer 5 + pôvodná brána 0,65/3/0,3: latencia s | priemer 5 + pôvodná brána 0,65/3/0,3: fantóm s |
|---|---|---|---|---|---|---|---|---|---|
| bez V | 100 | 0,92 | 0,00 | 100 | 1,08 | 0,05 | 98 | 1,30 | 0,03 |
| s V | 100 | 0,94 | 0,02 | 100 | 1,05 | 0,04 | 99 | 1,34 | 0,03 |
| V1 | 100 | 0,98 | 0,05 | 100 | 1,13 | 0,06 | 100 | 1,41 | 0,03 |
| V2 | 100 | 0,94 | 0,02 | 100 | 1,05 | 0,04 | 99 | 1,34 | 0,03 |
| V3 | 100 | 0,81 | 0,03 | 100 | 1,04 | 0,02 | 100 | 1,33 | 0,00 |
| V4 | 100 | 0,83 | 0,04 | 100 | 1,03 | 0,04 | 100 | 1,30 | 0,01 |

## 5. Zámeny (S8, Dano, ustálená odpoveď; podiel udalostí)

| Verzia | WAVE_RIGHT → UP | UP → WAVE_RIGHT | OPEN → DOWN | DOWN → OPEN | správne (všetky gestá) % |
|---|---|---|---|---|---|
| s V | 0 % | 0 % | 0 % | 0 % | 100 |
| V2 | 0 % | 0 % | 0 % | 0 % | 100 |
| V3 | 0 % | 0 % | 0 % | 0 % | 100 |
| V4 | 0 % | 0 % | 0 % | 0 % | 100 |

Úplné matice sú v HTML reporte (sekcia 5).

## 6. Čo zlepšilo ktorú metriku (S6, HMM + vyvážená)

| Krok | Čo sa zmenilo | Δ zásah | Δ správne | Δ presnosť okien | Δ latencia s | Δ fantóm s | Δ zlé výstrely |
|---|---|---|---|---|---|---|---|
| bez V → s V | dáta: 4 ľudia, 8 gest vrátane UP/DOWN | +0,0 (≈ šum) | +0,0 (≈ šum) | +2,0 (≈ šum) | +0,02 (≈ šum) | +0,01 (≈ šum) | -0,01 (≈ šum) |
| s V → V2 | okná opakované pod reálnymi kalibráciami Dana | +0,0 (≈ šum) | +0,0 (≈ šum) | +0,0 (≈ šum) | +0,00 (≈ šum) | +0,00 (≈ šum) | +0,00 (≈ šum) |
| V2 → V3 | prúdy s prechodmi REST↔gesto (okno NN 1,0 s) | +0,0 (≈ šum) | +0,0 (≈ šum) | -0,1 (≈ šum) | -0,13 (↑ lepšie) | +0,01 (≈ šum) | +0,04 (≈ šum) |
| V3 → V4 | automaticky rezané klipy z voľných nahrávok | +0,0 (≈ šum) | +0,0 (≈ šum) | -0,2 (≈ šum) | +0,02 (≈ šum) | +0,01 (≈ šum) | +0,03 (≈ šum) |
| V1 → V2 | UP/DOWN namiesto POINT/FINGERS (dáta 2 gest) | +0,0 (≈ šum) | +0,0 (≈ šum) | +0,9 (≈ šum) | -0,04 (≈ šum) | -0,03 (≈ šum) | -0,06 (↑ lepšie) |

## 7. Dano pod dvoma novšími reálnymi kalibráciami

Kalibrácie: 2026-12-04 12:02, 2026-12-04 16:30 – žiadna verzia ich pri tréningu nevidela. „Správne %“, HMM + vyvážená.

| Verzia | S6 Dano odvodená | S6 Dano nové reálne | S8 Dano odvodená | S8 Dano nové reálne |
|---|---|---|---|---|
| bez V | – | 75 | – | – |
| s V | – | 80 | 100 | 92 |
| V1 | – | 100 | – | – |
| V2 | – | 80 | 100 | 92 |
| V3 | – | 83 | 100 | 94 |
| V4 | – | 100 | 100 | 100 |

Čo je „kalibrácia V1 / V2“ (verzia kalibrácie v dialógu) je v `doc/ROBOT_CONTROL_V4.md`, sekcia 4. Je to iná vec ako „V1 / V2 model“.

## 8. Chyba okna NN vo V3 a V4 a oprava V4W

V3 a V4 NN sa trénovali na oknách 1,0 s (60 vzoriek), lebo `run_v4.sh` nemal pri NN `--window 0.7`. Živý robot berie 0,7 s a preškáluje ich na 60 vzoriek, takže signál je pre sieť natiahnutý ~1,4×. V4W sa trénuje na 0,7 s (42 vzoriek). Toto porovnanie to meria presne tak (V3, V4: tréning 1,0 s, hodnotenie 0,7 s živo; V4W: 0,7 s).

## 9. Čo nie je zmerané

- Žiadny živý test na hardvéri (armband + robot) pre žiadnu verziu.
- Nie sú to tie isté modely, aké bežia v robote: kratší tréning, menej kalibrácií, bez vyčlenených nahrávok.
- Veľmi málo vyčlenených udalostí (2 klipy na človeka a gesto, UP/DOWN 8); každý klip je v 3 poradiach, udalosti nie sú nezávislé, rozdiely do ~2 bodov sa neradia.
- UP/DOWN (S8) iba Dano; nič nehovorí o iných ľuďoch.
- Kalibrácia pri hodnotení je odvodená z tréningového setu (u Dana aj dve novšie reálne), nie živý sweep.
- V1 sa trénoval so starými dátami POINT/FINGERS a v S6 sa hodnotí len na 6 spoločných gestách.
- Variabilita zlepenia prúdov sa nemerala (semená menia iba inicializáciu a poradie dávok).
- Subject-independent skóre tu nie je: všetci hodnotení ľudia sú v tréningu svojimi inými nahrávkami.

> **TENTO DOKUMENT NIE JE SÚČASŤOU ČLÁNKU. JE TO MIMO ČLÁNKU – INTERNÁ DOKUMENTÁCIA ROBOT CONTROL (POROVNANIE VERZIÍ GRU).**
