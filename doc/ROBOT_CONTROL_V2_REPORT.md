# ROBOT CONTROL -- V2 report (UP / DOWN, ROB_CONTROL_V2, band-orientation alert)

> **ROBOT CONTROL -- belongs to `src/robot_control` and the `ROB_CONTROL_V2` models**
> Date: 2026-12-04
> What this file is: the record of the 2026-12-03/04 session that taught the armband to drive the robot arm forward / back (UP / DOWN), why the first models failed live, and what was built to prevent it. Paths are relative to `src/` unless they start with `doc/`.

## Zhrnutie

Nové gestá POINT a FINGERS_IN_HLAFWAY sa premenovali na **UP** a **DOWN** a znovu sa nahrali (len Dano). Modely `ROB_CONTROL_V2` (3 × ML + GRU) sú natrénované na Danovi, Betke, Brunovi a Misovi a nastavené ako aktívne. Živé "hlúposti" (ľavá ↔ pravá) spôsobil **náramok nasadený zrkadlovo** oproti nahrávaniu, nie model. Kalibrácia (robot control aj dataset tool) teraz **červeným upozornením** hlási, ak náramok sedí inak než pri nahrávaní. V2 GRU som naživo neskúšal.

## 1. Goal and timeline

| Step | What happened |
|---|---|
| 1 | `POINT` and `FINGERS_IN_HLAFWAY` (name as recorded, typo kept) recorded by **Dano only** (32 recordings each). |
| 2 | **ROB_CONTROL_V1**: soft-vote ML (`rf-500-leaf3`, `rf-500`, `et-500-leaf3`) + `gru`, fitted once on **Dano, Betka, Bruno, Miso** (Barbora, Michal, tomas left out), **not leave-one-person-out**, 8 classes, balanced class weights. 232 recordings. |
| 3 | Live: the GRU answered `FIST` for POINT / FINGERS; later "THUMB_UP and POINT take too much". |
| 4 | Gestures renamed **POINT -> UP, FINGERS_IN_HLAFWAY -> DOWN** (`datasets/gestures.json`). The 64 old recordings were moved to `datasets/Dano/session_01/_deleted/` (nothing erased; one `stage: "deleted"` manifest line per recording, reason in the line), UP/DOWN re-recorded (39 raw each). |
| 5 | **ROB_CONTROL_V2** trained (246 recordings) and made active. |
| 6 | Live again: left/right swapped -> cause found: band worn mirrored -> alert built. |

## 2. "Only gesture" in the RECORDING PLAN

New selector in the recorder's RECORDING PLAN panel: pick one gesture and the plan is that gesture repeated *Repetitions* times in a row; `(all gestures)` keeps the old behaviour. Locked while a session runs, refreshed when the gesture set is edited, plan label reads "1 gesture x N reps". Not saved between runs.
Files: `emg_app/config.py` (`ONLY_GESTURE`), `emg_app/sequence.py` (`build_plan`), `emg_app/gui/main_window/session.py`, `emg_app/gui/main_window/window.py`.

## 3. Robot mapping

`robot_control/robot_config.py` `GESTURE_ACTIONS` (as of 2026-12-04, final): **`UP` = `z_mm +20` (up), `DOWN` = `z_mm -20` (down), `FIST` = `reach_mm +20` (forward), `THUMB_UP` = `reach_mm -20` (back), `WAVE_LEFT` = base +15 (left), `WAVE_RIGHT` = base -15 (right), `OPEN` = grip toggle (open/close)**. UP/DOWN were first mapped to reach (forward/back) and swapped with FIST/THUMB_UP on request. `ARM_FORWARD` / `ARM_BACK` test buttons are kept. Colours in `robot_control/gui.py`. The old POINT / FINGERS keys were removed, so the V1 models (which still answer those names) move nothing.

## 4. Findings

| # | Finding | Evidence |
|---|---|---|
| a | The GRU reads **calibrated levels**, so it breaks when the live calibration scale differs from the training scale. | Trained on the derived scale it scored POINT 350/350, FINGERS 366/366; on the live sweep of that moment POINT -> FIST 151/280 windows. On the next sweep (00:06) overall **100 % -> 49.6 %** (POINT 26 %, FINGERS 11 %). |
| b | Dano's own sweeps vary enormously (reference = per-channel **max over gestures** of p95). | `calibration_log.jsonl`: CH3 reference **174 .. 1015**, CH4 301 .. 1183 across 38 usable sweeps. |
| c | Fix: repeat Dano's windows under **16 of his real sweeps** (`--multi-calib 16`) so the model learns what does not change. | Experiment with the newest 3 sweeps held out of training: **GRU 95.5 / 95.1 / 100 %**, ML rf-500-leaf3 93.6 / 99.9 / 100 %, et-500-leaf3 96.4 / 100 / 100 %. **Caveat:** the recordings themselves were in training; this tests robustness to a new calibration, not to a new person. |
| d | The live **left/right swap was the band worn mirrored** vs. the recordings. | Per-sweep match with the training gesture profiles (cosine): as worn 0.54-0.59 (sweeps 01:07, 01:09, 01:13) vs **0.93-0.95 after reversing the channel order and rolling by 7**; sweeps up to 00:39 matched as worn (0.89-0.95); after re-donning, 01:17 = **0.97**. The prediction log shows the model mostly answering `WAVE_LEFT` at confidence 0.3-0.6 during those sweeps. Calibration cannot fix it (it rescales channels, it does not move them). |

## 5. What was built

- **`emg_app/band_check.py`** (Qt-free): reference profiles (p95 per channel per gesture from the wearer's recordings, cached in `datasets/<person>/band_profile.json`) and `check_orientation()`: compares a sweep with the 16 rotations/mirrors of the 8-pod ring. `ok` >= 0.80 as worn; `wrong` if a transform reaches >= 0.80 and beats as-worn by >= 0.15; `unclear` otherwise; `unknown` with < 3 gestures (not an alarm). Advice only -- never blocks a save.
- **Alert in both calibrations**: robot control (`calibrator.py` judges after every take, red banner in `dialogs.py`, warning appended to the saved message) and the recorder's CalibrationDialog (`emg_app/gui/dialogs/calibration.py`, red line `orient_label`).
- **`tests/test_band_check.py`**: 17 checks pass; `tests/test_calibration.py` still 161/161.
- **Prediction log**: `robot_control/controller.py` writes one JSON line per classifier answer to `robot_control/logs/predictions_<time>.jsonl` (family, label, confidence, gate state, all probabilities). Off with `LOG_PREDICTIONS = False`.
- **`training/train_rob_control.py`**: the ROB_CONTROL trainer (fit on all windows, class-balanced, log in `results/rob_control_v1.log`, progress in `models/rob_control_progress.json`). Flags: `--ml-only`, `--nn-only`, `--epochs`, `--multi-calib K`, `--holdout-last N`, `--suffix`, `--calib-source derived|saved`, `--nn-augment`, `--nn-adapt`. Prefix is now `ROB_CONTROL_V2`.
- **`training/train_zoo.py`**: one-line fix (`fold_accuracies` skips people without a score) so a model with no leave-one-person-out score can be saved.
- **Robot classifier switched to the ML soft vote V2** (`robot_control/selection.json`, family `ml`). Why: on held-out sweeps ML was at least as good as the GRU (94-100 % vs 95-100 %), and on the earlier honest unseen-person test the zoo ML models scored ~80 % (rf-500-leaf3 80.8 %) against 67.7 % for the GRU (6 old gestures, old models). The GRU stays selectable in the MODELS dialog.

## 6. Final models (ROB_CONTROL_V2)

Trained on Dano, Betka, Bruno, Miso; 8 labels (DOWN, FIST, OPEN, REST, THUMB_UP, UP, WAVE_LEFT, WAVE_RIGHT); `affine` calibration; Dano's windows repeated under 16 sweeps; ML adaptation off.

| id (`models/zoo/...`) | windows | train time | recording-grouped 5-fold CV |
|---|---|---|---|
| `ROB_CONTROL_V2-ml-rf-500-leaf3` | 17 072 | 1m05s | 97.6 % |
| `ROB_CONTROL_V2-ml-rf-500` | 17 072 | 1m07s | 97.8 % |
| `ROB_CONTROL_V2-ml-et-500-leaf3` | 17 072 | 13 s | 98.4 % |
| `ROB_CONTROL_V2-nn-gru` (CUDA, 150 epochs) | 28 305 | 5m25s | not measured |

UP recall 97-98 %, DOWN 99-100 % (ML). **These CV numbers are optimistic**: same people and same sitting in train and test (CLAUDE.md 8f). Zoo entries carry no leave-one-person-out score (`window_acc` empty), so they are never ranked or starred.
Selection files changed: `datasets/app_settings.json` (`SELECTED_ML` = the three V2 ML ids, `SELECTED_NN` = V2 GRU) and `robot_control/selection.json` (ML vote V2).

## 7. Honest limits

- **UP / DOWN exist for Dano only** -- nothing is known about other wearers; the models can only have learned "Dano's UP".
- The 97-98 % are same-person / same-sitting numbers; the held-out-sweep test (4c) still contains the training recordings.
- The **V2 GRU was not tested live**; the robot currently runs the ML vote, whose live behaviour is also unmeasured.
- The band-orientation check is **advice only**; it never blocks a save. **No channel remap exists** (offered as an option: mirror + roll 7 was the best fit this time).
- A model trained on affine-calibrated features still requires the wearer to calibrate first.
- Committed and pushed together with this report (V1 models, runtime logs and the band_profile.json cache are left out of git).

## 8. How to reproduce / operate

```powershell
cd src
python training/train_rob_control.py --multi-calib 16                 # 3 ML + GRU, ~9 min
python training/train_rob_control.py --multi-calib 12 --holdout-last 3 --suffix=-HOLDOUT   # robustness experiment
python robot_control\run_robot_control.py                              # the robot window
python emg_dataset_tool.py                                             # the recorder
python tests\test_band_check.py
```

Only one program can hold the armband (COM3): close the recorder before robot control and the reverse.
Putting the band on: **same arm, same direction as when recording**, then CALIBRATE (REST, then every gesture, normal effort -- the reference is the max over gestures, so a too-hard grip inflates it). **Watch for the red alert**; if it appears, take the band off, re-don, calibrate again. Logs: `robot_control/logs/predictions_*.jsonl`, `results/rob_control_v1.log`, calibration history `datasets/Dano/calibration_log.jsonl`.

## 9. Files added or changed

| File | Change | ROBOT CONTROL? |
|---|---|---|
| `robot_control/robot_config.py` | UP / DOWN actions | **yes** |
| `robot_control/gui.py` | UP / DOWN colours | **yes** |
| `robot_control/controller.py` | prediction log | **yes** |
| `robot_control/calibrator.py`, `robot_control/dialogs.py` | band check + red alert | **yes** |
| `robot_control/selection.json` | ML vote V2 | **yes** |
| `robot_control/logs/` | prediction logs (new) | **yes** |
| `emg_app/band_check.py` | new | shared (robot + recorder) |
| `emg_app/gui/dialogs/calibration.py` | red alert in recorder calibration | shared |
| `emg_app/config.py`, `emg_app/sequence.py`, `emg_app/gui/main_window/session.py`, `window.py` | "Only gesture" | recorder |
| `training/train_rob_control.py` (new), `training/train_zoo.py` (1 line) | trainers | **yes** / shared |
| `tests/test_band_check.py` | new | shared |
| `models/zoo/ROB_CONTROL_V2-*` (4 folders), `models/rob_control_progress.json` | models, progress | **yes** |
| `models/zoo/ROB_CONTROL_V1-*` | superseded, kept on disk | **yes** |
| `datasets/gestures.json`, `datasets/app_settings.json` | UP / DOWN set, V2 selection | shared |
| `datasets/Dano/session_01/UP,DOWN,_deleted,manifest.jsonl` | re-recorded / quarantined data | data |
| `datasets/Dano/calibration.json`, `calibration_log.jsonl`, `adaptation_signal.npz`, `band_profile.json` | new sweeps, profile cache | data |
| `results/rob_control_v1.log` | training log | **yes** |
