# ROBOT CONTROL V4 – dokumentácia

> **TENTO DOKUMENT NIE JE SÚČASŤOU ČLÁNKU. JE TO MIMO ČLÁNKU – INTERNÁ DOKUMENTÁCIA ROBOT CONTROL V4.**

Vizuálny report s animáciami: `doc/ROBOT_CONTROL_V4_REPORT.html` (generuje `src/tools/make_v4_report.py`).
Starší report: `doc/ROBOT_CONTROL_V3_REPORT.html` (obsahuje aj sekciu V4).

Všetky cesty sú relatívne k `src/`. Spúšťať z `src/`, s `PYTHONUTF8=1`.

## 1. Čo sa riešilo

1. **Dlhá latencia pri prepnutí gesta.**
2. **Fantómové špičky iného gesta pred správnym.**
3. **Kalibrácia V2** („kalibrácia na steroidoch“), voliteľná vedľa V1.
4. **Zámeny NN:** WAVE_RIGHT↔UP a OPEN↔DOWN (riešené vo V4).

## 2. Živá cesta

```
controller.tick() -> engine.py (MLClassifier / NN)
  -> LivePredictor.predict: resample na 60 Hz, kalibrácia, features bandpass/level,
     soft vote 3 lesov
  -> StickyDecoder (HMM, nahradil kĺzavý priemer 5 odpovedí)
  -> Gate -> robot
```

Gate: vyvážený 0.5 / 2 / 0.15, rýchly 0.5 / 1 / 0.0.

## 3. Latencia a fantómy

**Príčina.** Prechodové okná REST↔gesto neboli v tréningu. Model ich nikdy nevidel, preto sa tam mýlil.

**Oprava.**
- Tréning na zlepených streamoch REST + klip + REST (`tools/live_sim_experiments.py`, `training/train_rob_control.py --transitions`).
- Okno označené podľa podielu gesta θ = 0.5, okno 0.7 s.
- HMM `StickyDecoder` namiesto kĺzavého priemeru (`tests/test_decoder.py`).

**Simulácia** (held-out, 54 udalostí, offline):

| | pred | po |
|---|---|---|
| latencia | 1.58 s | 0.89 s (rýchly Gate 0.68 s) |
| zlé gesto zobrazené | 0.26 s | 0.01 s |
| zásah | 83 % | 94 % |

Meria `tools/live_sim.py`. `tools/live_sim_prod.py` kontroluje len zapojenie produkčnej cesty, je in-sample.

## 4. Kalibrácia V2

Kód: `emg_app/calibration_v2.py`, integrácia `robot_control/calibrator.py` a `robot_control/dialogs.py`.

- **V1/V2 sa volí pri otvorení kalibrácie** (modrý ComboBox „CALIBRATION VERSION“, plus počet opakovaní).
- Každé gesto 3–5×, celý časový priebeh, výpočet cca 20–40 s.
- **Stage A:** robustné šablóny ustálenej hladiny. Multi-start (v1, v1_pool, templates), vyberie sa najnižšie NLL.
- **Stage B:** coordinate descent na log-gainoch, penalta `lam = 0.01`, clamp 0.5–2×.
- **Brána:** leave-one-hold-out porovnanie s V1. Ak V2 nepomôže, použije sa V1.
- Výstup má rovnaký tvar záznamu ako V1. Správa o priebehu: `datasets/<osoba>/calibration_v2_report.json`.
- Nastavenia: `CALIBRATION_V2_REPS = 3`, `CALIBRATION_V2_HOLD_SECONDS = 3.0`, `CALIBRATION_V2_SECONDS = 20.0`, `CALIBRATION_VERSION_DEFAULT = 1` (v `emg_app/config.py`).

**Benchmark** (`tools/calib_v2_bench.py`, LOPO model, k pridržaní na gesto, 3 ľudia):

| k | V1 | V2 |
|---|---|---|
| 3 | 75.9 % | 83.4 % |
| 5 | 82.2 % | 90.1 % |

Ablácia (`tools/calib_v2_ablation.py`): best-start s lam 0.01 dáva 89.5 % oproti 75.9 %.
**Barbora je ťažká osoba, V2 jej v benchi nepomohla.**

## 5. Modely a tréning

Recept: `training/train_rob_control.py --transitions` (+ `--window 0.7` pre ML), `--multi-calib 12`, `--stream-repeats 2`, `--no-cv`.
Ľudia: Dano, Betka, Bruno, Miso (Barbora, Michal, Tomáš vynechaní). UP/DOWN iba od Dana.

| verzia | čo prinieslo |
|---|---|
| V1/V2 | pôvodný robot control, pôvodná kalibrácia |
| V3 | tréning s prechodmi, StickyDecoder, 3 ML lesy + GRU |
| V4 | V3 + 70 automaticky vystrihnutých klipov z voľných nahrávok |

V4 modely: `models/zoo/ROB_CONTROL_V4-*` (rf-500-leaf3, rf-500, et-500-leaf3) a `ROB_CONTROL_V4-nn-gru`.
Výber: `datasets/app_settings.json` (SELECTED_ML, SELECTED_NN) a `robot_control/selection.json`. Zálohy predošlého výberu: `results/app_settings.before_v3.json`, `robot_control/selection.before_v3.json`.
Logy: `results/rob_v3_*.log`, `results/rob_v4_ml.log`, `results/rob_v4_nn.log`, driver `results/run_v4.sh`.

### V4W – oprava okna NN

**Chyba vo V3/V4 NN.** `results/run_v4.sh` pri NN nemal `--window 0.7`, takže sa sieť trénovala na oknách 1,0 s (`win_samples = 60`). Živý NN berie 0,7 s a natiahne ich na 60 vzoriek, teda signál je ~1,4× pomalší než pri tréningu. ML lesy mali `--window 0.7`, tých sa to netýka. Potvrdené z kódu (`TransitionData._stream`) a z `meta.json`, nie z merania na hardvéri.

**Oprava:** `python training/train_rob_control.py --nn-only --transitions --window 0.7 --prefix ROB_CONTROL_V4W --multi-calib 12 --stream-repeats 2` → model `ROB_CONTROL_V4W-nn-gru`, log `results/rob_v4w_nn.log`. V4 sa neprepísala a výber modelov sa nezmenil.

| | V4 | V4W |
|---|---|---|
| okno v tréningu | 1,0 s | 0,7 s |
| okno naživo | 0,7 s natiahnuté na 60 vzoriek | 0,7 s, zhodné s tréningom |
| ostatný recept | rovnaký | rovnaký |
| sweepy Dana | 12 vybraných tréningom | 12 vybraných tréningom, iná sada (V4W má sweep z 12-04T16:30) |

Rozdiel nemožno pripísať iba oknu, lebo sada sweepov nie je rovnaká. Stav: tréning beží (cca 30 min), výsledok nezmeraný, živý test neprebehol. V3 NN má rovnakú chybu.

## 6. Zámeny NN a V4 dáta

**Diagnóza (Dano).** Kosínusová podobnosť profilov UP–WAVE_RIGHT 0.974, OPEN–DOWN 0.785. UP aj DOWN majú 39 nahrávok, ostatné gestá 7–8.

**Rezanie voľných nahrávok** (`tools/cut_takes.py`):
- `python tools/cut_takes.py plot|write <take.npz> ...`
- Kalibrovaná obálka (priemer cez kanály), hysterézny prah HI 0.35 / LO 0.18, kontext 0.4 s, min 0.8 s, max 6 s, zlievanie 0.6 s.
- Zapisuje cez `DatasetWriter`, meta `capture_style: cut_from_take`, `auto_cut: cut_takes.py`.
- Nahrávky (`_takes/`) ostávajú nedotknuté.
- Výsledok: 70 klipov (FIST 17, OPEN 16, THUMB_UP 15, WAVE_RIGHT 22). Dano má teraz WAVE_RIGHT 30, FIST 24, OPEN 23, THUMB_UP 23.
- Obrázky rezov: `results/cut/*.png`.

## 7. Čo nie je overené

- Či V4 znížil zámeny UP/WAVE_RIGHT a OPEN/DOWN. Čaká sa na živý test.
- Žiadne živé overenie V3, V4 ani kalibrácie V2 na hardvéri. Všetky čísla vyššie sú offline.
- `NNWorkerScorer` a `training/nn_calib_worker.py` sa nikdy nespustili.
- Či V4W NN (okno 0,7 s) je lepšia než V4 NN. Tréning ešte beží.
- Dano má málo WAVE_LEFT (8) a REST (6).
- Predvolená kalibrácia ostáva V1.

## 8. Testy a nástroje

- `tests/test_calibrator_v2.py` (6), `tests/test_decoder.py` (7), `tests/test_calibration_v2.py` (4).
- Spustenie robot controlu: len jeden proces smie držať COM3, takže robot control a `emg_dataset_tool` nejdú naraz.
- Nič z tejto práce nie je commitnuté.
