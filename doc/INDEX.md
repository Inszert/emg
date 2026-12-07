# Dokumentácia – index podľa častí a období

> **ČASŤ „ROBOT CONTROL“ (V2–V4) NIE JE SÚČASŤOU ČLÁNKU. JE TO MIMO ČLÁNKU.**

Súbory zostávajú na svojich miestach, lebo generátory v `src/tools/` do `doc/` zapisujú pevnými cestami a dokumenty sa odkazujú relatívne. Tento index ich len zoraďuje. Ak sa niečo presunie do podpriečinka, treba prepísať cesty v príslušnom generátore. Zatiaľ sa nepresunulo nič.

## 1. Časová os projektu

| obdobie | čo sa dialo | dokumenty |
|---|---|---|
| 2026-10-06 – 10-15 | prvé dáta, jeden človek, EDA odhalila zámenu take s gestom | `EDA.md`, `problems.md`, `recommendation.md`, `note.md` |
| 2026-10-15 – 10-16 | nové nahrávanie, dvaja ľudia, band-pass, kalibrácia na jedného nositeľa (affine) | `calib_plan.md`, `ML_PIPELINE.md`, `FEATURES.md` |
| 2026-10-19 – 10-22 | neurónová sieť (GRU), piati ľudia, kombinovaný test ML + NN | `COMB_TEST.md`, `MODELS_COMPARED.md`, `TRAINING_HISTORY.md` |
| 2026-10-27 – 10-28 | zoo modelov, vyraďovanie ľudí, pôvod dát | `EXCLUDING_PEOPLE.md`, `DATASET_SUMMARY.md`, `DATA_MAP.md`, `REPORT.md` |
| 2026-11-25 | prestavba priečinkov do `src/`, posledné úpravy dokumentácie | `MANUAL.md`, `GUIDE.md`, `VERIFICATION.md`, `PUBLICATION_CHECK.md` |
| 2026-11 – 12-04 | robot control V1 → V4 | časť 5 |

## 2. Inštalácia a obsluha

- `INSTALL_NEW_PC.md` – **kompletný postup na novom PC**: git, Python, balíky, torch, ovládače, armband, 32-bitový Python a Dobot SDK, modely, riešenie problémov
- `install_windows.md`, `install_linux.md` – inštalácia
- `GUIDE.md` – príručka k nastaveniam
- `MANUAL.md` – kompletný manuál
- `UI_GUIDE.md`, `UI_REVIEW.md` – obrazovky a ich kontrola

## 3. Dáta a nahrávanie

- `DATASET.md` – formát na disku
- `DATASET_SUMMARY.md` – čo je v `datasets/` (generuje `tools/dataset_summary.py`)
- `EDA.md` – archivovaný prvý dataset a jeho problémy
- `sdk_myo.md` – náramok Myo
- `ARCHITECTURE.md` – vlákna, buffre, stavový automat

## 4. Modely a výsledky

- `ML_PIPELINE.md`, `FEATURES.md` – od nahrávok k modelu
- `MODELS_COMPARED.md`, `COMB_TEST.md`, `TRAINING_HISTORY.md` – porovnania a história tréningov
- `EXCLUDING_PEOPLE.md` – tréning bez vybraných ľudí
- `calib_plan.md` – kalibrácia na nositeľa
- `how_to_fix_long_training.md` – prečo bol tréning pomalý
- `REPORT.md`, `DATA_MAP.md` – kde je ktorý výsledok
- `VERIFICATION.md`, `PUBLICATION_CHECK.md` – kontrola čísel a príprava na publikáciu

## 5. Robot control (MIMO ČLÁNKU)

- `src/robot_control/README.md` – **aplikácia robot control**: gestá → pohyby, okno, simulácia, nahrávky, smooth mód, skutočný robot a bezpečnosť (snímky `doc/images/robot_*.png` generuje `src/tools/make_robot_screens.py`)
- `ROBOT_CONTROL_V2_REPORT.md` – V2: gestá UP/DOWN, viac sweepov
- `ROBOT_CONTROL_V3_REPORT.html` – V3 s prechodmi a StickyDecoder, obsahuje aj sekciu V4
- `ROBOT_CONTROL_V4.md` – dokumentácia V4 (kalibrácia V2, rezanie nahrávok, modely V4)
- `ROBOT_CONTROL_V4_REPORT.html` – vizuálny report s animáciami (aj slovníček HMM/brána)
- `ROBOT_CONTROL_CALIBRATION_V2_VISUAL.html` – kalibrácia V2 krok za krokom na skutočných signáloch (generuje `src/tools/make_calib_v2_visual.py`)
- `ROBOT_CONTROL_GRU_VERSIONS.md` a `ROBOT_CONTROL_GRU_VERSIONS_REPORT.html` – teoretický prehľad verzií GRU (čisté, V1–V4W), bez nových meraní

## 6. Obrázky

- `figures/` – grafy z reportov
- `images/` – snímky obrazoviek
