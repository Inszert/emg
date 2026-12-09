# robot_control — gestures from the armband move a Dobot Magician

Recognised EMG gestures (the same models and the same signal path as the recorder) drive a
**Dobot Magician** with a suction cup, and a **3D simulation** of the arm that always runs, so
the whole thing can be developed, shown and tested with no robot and no armband.

![The robot-control window in simulation](../../doc/images/robot_main.png)

*The window in pure simulation (`SOURCE = "manual"`): TEST GESTURE buttons, the 3D arm, a saved
recording ("PICK AND PLACE") and the gesture history. Regenerate this and the pictures below with
`python tools/make_robot_screens.py`.*

> **Status, honestly.** Everything here has been run in simulation and against the helper's
> `--simulate` mode. The real robot was driven in earlier sessions (limits, corners, live control),
> but the newest pieces — models V3/V4, calibration V2, smooth mode on the real arm, recordings
> played on the real arm — have **not** been verified on hardware. Details in
> [What is and is not verified](#what-is-and-is-not-verified).

---

## Contents

1. [Setup](#setup)
2. [Run it](#run-it)
3. [How a gesture becomes a move](#how-a-gesture-becomes-a-move)
4. [Gestures and actions](#gestures-and-actions)
5. [The window](#the-window)
6. [Calibration](#calibration)
7. [Models](#models)
8. [Limits and safety](#limits-and-safety)
9. [The simulation](#the-simulation)
10. [Recordings](#recordings)
11. [Smooth mode](#smooth-mode)
12. [The real robot](#the-real-robot)
13. [Settings reference](#settings-reference)
14. [Files and what gets written](#files-and-what-gets-written)
15. [Tests and tools](#tests-and-tools)
16. [What is and is not verified](#what-is-and-is-not-verified)
17. [Further reading](#further-reading)

---

## Setup

Everything is run from `src/`. Windows is the supported platform.

**On a new PC, follow [`doc/INSTALL_NEW_PC.md`](../../doc/INSTALL_NEW_PC.md)**: the whole way from an empty Windows to a moving robot (drivers, Python, torch, the 32-bit helper, what is and is not in git). The two sections below are the short version.

### 1. The application (64-bit Python)

```powershell
python -m pip install -r requirements.txt      # pyserial, psutil, numpy, PySide6, pyqtgraph, and the optional extras listed in it
```

The neural net needs `torch` (CUDA build, installed separately, see `../doc/install_windows.md`); the ML
models need only scikit-learn. With `--classifier ml` torch is not needed. The armband needs the Bluegiga
BLED112 dongle; **close the EMG recorder first**, only one process may hold its COM port.

### 2. The real robot (only if you drive one)

1. **A 32-bit Python 3** (Dobot's `DobotDll.dll` is 32-bit). It needs **no packages**. Install "Python 3.13
   (32-bit)" from python.org; `py -0p` lists the installed interpreters.
2. **Dobot's Python SDK folder**: the one that contains `DobotDllType.py`, `DobotDll.dll` and the Qt DLLs
   (the `example_files` folder from Dobot's download).
3. In `robot_config.py` (section 6) set:

   | Setting | Meaning |
   |---|---|
   | `BRIDGE_PYTHON32` | full path to the 32-bit `python.exe` |
   | `DOBOT_SDK_DIR` | the SDK folder from step 2 |
   | `BRIDGE_SERIAL` | `""` (recommended): find the Dobot on whatever COM port it is on. A port such as `"COM5"` is only tried *first* |
   | `END_EFFECTOR` | `"suction"` (this robot), `"gripper"` or `"none"` |
   | `BRIDGE_SPEED_PERCENT` | robot speed ratio 1-100, default **50** (medium-fast). Every powered test so far ran at 10-40 %, so on a new set-up lower it first |

4. **Close DobotStudio / DobotLab / DobotLink**: they hold the robot's port ("port occupied").
5. First contact: run `robot_check.py` (32-bit Python), a step-by-step check that asks before anything moves
   and never goes above 10 % speed (see [Tests and tools](#tests-and-tools)). Then start the app with
   `--source manual`, hand near the power switch.

COM ports are **found, not configured**: the Dobot is searched on every port, the armband dongle by its USB id
(`MYO_PORT = None`). A stale configured port falls back to the search.

---

## Run it

```powershell
python robot_control\run_robot_control.py                       # armband + saved models, TARGET auto
python robot_control\run_robot_control.py --source manual       # no armband: TEST GESTURE buttons only
python robot_control\run_robot_control.py --source replay       # play recordings from datasets/ instead
python robot_control\run_robot_control.py --classifier ml       # scikit-learn models (no torch)
python robot_control\run_robot_control.py --target simulation   # picture only, never the robot
python robot_control\run_robot_control.py --person Dano         # whose calibration.json to use
python robot_control\run_robot_control.py --list-models         # what can be selected
python robot_control\run_robot_control.py --no-gui --duration 20  # text only
```

The window starts full screen; `F11` / `Esc` toggles it and the **EXIT** button (top right) closes the
application. If the armband mode cannot start (no model, no calibration), the app falls back to buttons only
and says why.

| Setting | Values | Meaning |
|---|---|---|
| `SOURCE` | `myo` / `replay` / `manual` | the real armband / recordings played in real time / no armband and no classifier |
| `CLASSIFIER` | `nn` / `ml` | the neural net (starts its own torch worker process) / scikit-learn models |
| `TARGET` | `auto` (default) / `simulation` / `real` / `both` | see below |

`TARGET = "auto"`: the simulation **always** runs, and the real robot is used as well while it is connected
(retried every `AUTO_RECONNECT_S` = 20 s). Nothing the picture did while the robot was away is ever sent to
it: on connect the picture adopts the **real pose**, and the robot still moves only after you press ACTIONS.
With nothing plugged in the app shows `SIMULATION ONLY` and everything still works.

Flags override the config for one run. `ACTIONS_ENABLED_AT_START = None` means actions start ON for pure
simulation and OFF when a robot is involved.

---

## How a gesture becomes a move

```mermaid
flowchart LR
    A[Myo armband] --> B[emg_app<br/>acquisition, calibration,<br/>features]
    B --> C[ML vote or<br/>neural net]
    C --> D[HMM decoder<br/>StickyDecoder]
    D --> E[Gate<br/>confidence, stable,<br/>confirm, cooldown, repeat]
    E --> F[Controller<br/>GESTURE_ACTIONS]
    F --> G[ArmModel<br/>target pose + limits]
    G --> H[3D simulation]
    G --> I[robot_link.py]
    I -- "JSON over localhost" --> J[bridge32.py<br/>32-bit Python]
    J --> K[DobotDllType<br/>real Dobot]
```

The signal part is **not** re-implemented: `engine.py` reuses `emg_app` (the armband driver, the wearer's
calibration, filtering, resampling, features, `LivePredictor` / `NeuralEngine`).

### Decoder (`DECODER = "hmm"`)

A sticky HMM (`engine.StickyDecoder`) filters the classifier's raw per-window probabilities before the gate. It
replaced the old moving average of 5 answers (`DECODER = "legacy"`; switch live with the **DECODER** button).
Why: models were never trained on the REST↔gesture transition windows, so each switch produced a late answer and
short phantom gestures.

| Parameter | Default | Meaning |
|---|---|---|
| `HMM_STAY` | 0.95 | a gesture continues (per answer) |
| `HMM_TO_REST` | 0.25 | falls back to REST (cheap: the robot stops repeating promptly) |
| `HMM_SWITCH` | 0.01 | jumps straight to *another* gesture (expensive: no phantoms) |
| `HMM_REST_STAY` | 0.93 | REST continues |

Measured offline (held-out, 54 events, `tools/live_sim.py`), legacy → HMM: median onset→answer latency
**1.58 s → 0.89 s** (0.68 s with the "fast" gate), a wrong gesture shown on the way in **0.26 s → 0.01 s**,
hit rate **83 % → 94 %**. These are offline numbers, not live ones.

### Gate (when a recognised gesture counts)

| Setting | Default | Meaning |
|---|---|---|
| `MIN_CONFIDENCE` | 0.7 | below this the answer counts as REST |
| `STABLE_PREDICTIONS` | 4 | the same gesture this many answers in a row |
| `CONFIRM_S` | 0.2 s | ...and above the confidence limit for at least this long (the longer rule decides) |
| `COOLDOWN_S` | 0 s | minimum wait after *any* action |
| `SAME_GESTURE_WAIT_S` | 1.3 s | the *same* gesture may count again only this long after it last counted |
| `REPEAT_S` | 1.2 s | a held gesture repeats its step this often (`0`/`None` = once) |
| `PREDICTION_TIMEOUT_S` | 2.0 s | no fresh answer for this long → REST (the robot holds) |
| `INTERVAL_MS` | `None` | how often the classifier runs (`None` = the EMG app's own 150 ms) |

"Fast" profile: `STABLE_PREDICTIONS = 1`, `CONFIRM_S = 0.0` (about 0.2 s quicker, least tolerant of a noisy
band). With the legacy decoder use `MIN_CONFIDENCE 0.65`, `STABLE_PREDICTIONS 3`, `CONFIRM_S 0.3`. All of these
are editable in SETTINGS and saved to `robot_settings.json`, which overrides the defaults above (on this machine it
holds the same values as the defaults).

---

## Gestures and actions

Defined in `GESTURE_ACTIONS` in `robot_config.py`; the step sizes are edited in SETTINGS.

| Gesture | Action | Default step |
|---|---|---|
| `WAVE_LEFT` | turn the base left | +15° |
| `WAVE_RIGHT` | turn the base right | −15° |
| `UP` | raise the tool | +20 mm |
| `DOWN` | lower the tool | −20 mm |
| `FIST` | reach forward | +20 mm |
| `THUMB_UP` | reach back | −20 mm |
| `OPEN` | toggle the suction / gripper | — |
| `REST` | nothing | — |

An action may contain `base_deg`, `reach_mm`, `z_mm`, `grip` (`"toggle"`, `"open"`, `"close"`) or `home`.
`BUTTON_ONLY` lists gestures that only the TEST buttons may run (none now).

The target is **cylindrical**: base angle, reach and height. The real robot is sent the Cartesian point
(x, y, z). `UP` / `DOWN` exist for **one wearer only** (Dano), see [Models](#models).

---

## The window

Two rows of buttons at the top, so nothing runs off a smaller screen:

- **Row 1:** `RECOGNITION` on/off, `ACTIONS` (the master switch that lets anything move the real robot),
  the reconnect buttons when something is missing, `NORMAL SIZE` / `FULL SCREEN` and `EXIT`. With a robot
  connected also `STOP`, `HOME ROBOT`, `READ POSE`, `CLEAR ALARM`.
- **Row 2:** `SETTINGS`, `MODELS`, `DECODER`, `SMOOTH`, `CALIBRATE`, `HOME` (the drawn arm), `CLEAR HISTORY`.

Below: the classifier decision and recent answers (a colour strip), the **TEST GESTURE** buttons (they run the
same action a gesture would, with no armband needed), the **RECORDINGS** card, the 3D arm with its scene
controls, the action rules and the gesture history with a log. The status lines at the top are single, elided
lines (full text in the tooltip), so a missing armband or robot never distorts the layout.

What the robot buttons do:

| Button | Effect |
|---|---|
| `ACTIONS` | enables / disables moving the real robot. Switched off automatically on a robot alarm |
| `STOP` | aborts the robot's queue now and switches actions off |
| `HOME ROBOT` | runs the robot's homing routine (**the arm moves**), actions off until it has homed. With no robot connected the simulated arm just goes to `START_POSE` |
| `READ POSE` | re-reads the robot's real pose into the target (after moving it by hand or homing) |
| `CLEAR ALARM` | clears the robot's alarm state |
| `HOME` | the drawn arm goes to `START_POSE` (picture only) |

---

## Calibration

![The CALIBRATE window](../../doc/images/robot_calibrate.png)

*CALIBRATE: pick V1 or V2, the live channel bars with the REST limit, the list of takes (double-click one to redo it) and TAKE / NEXT / SAVE. The bars read 0 here because the screenshot is made with no armband.*

**CALIBRATE** opens the guided per-wearer calibration (same idea as the recorder's: a per-wearer map that makes
the same effort look the same on anybody). It saves `datasets/<person>/calibration.json` (the previous one stays
in `calibration_log.jsonl`) and the classifier switches to it at once. A model trained with `affine`
calibration **requires** the wearer to calibrate, otherwise the classifier refuses rather than answering on the
wrong scale.

**The last saved calibration is used by default after a restart**, so the armband can stay on the arm. The
window shows how old it is and asks you to press CALIBRATE if you put the band on again.

| | V1 (default) | V2 (supervised) |
|---|---|---|
| Procedure | REST, then **one** take per gesture (default; the *repeats* box can raise it to 10, the holds of a gesture are then pooled) | REST, then every gesture `CALIBRATION_V2_REPS` times (3 by default, 2 to 10), interleaved |
| Fit | per channel: the loudest 95th percentile over the gestures (with several holds per gesture: over all the usable holds of that gesture together, so one sloppy hold is outvoted) | robust steady levels matched to the training templates, then a refinement against the classifier in use (coordinate descent on per-channel log-gains, penalty 0.01, clamped to 0.5-2×); ~20-40 s in a background thread |
| Safety net | each take is judged as it lands (contrast ≥ 2× over rest, level ≥ 60 counts) and can be redone | a **leave-one-hold-out gate** (one fold per hold, so more repeats = more folds): if V2 does not beat V1 on held-out holds, V1's result is used |
| Output | `calibration.json` | the same record shape, plus `calibration_v2_report.json` |

Pick the version in the dialog (a drop-down plus the **repeats** box, which works for both versions and is locked
once the first take exists; each version remembers its own number). With V1 the plan keeps its plain names
(`FIST`) at 1 repeat and becomes `FIST #1`, `FIST #2` ... above that; the take list, *double-click to redo* and SAVE
work the same. A V2 save takes about 20 s plus ~4 s per repeat (measured: 3 repeats 28 s, 6 repeats 40 s on this
PC). Defaults in `emg_app/config.py`: `CALIBRATION_V1_REPS = 1`, `CALIBRATION_V2_REPS = 3`,
`CALIBRATION_MAX_REPS = 10`, `CALIBRATION_V2_HOLD_SECONDS = 3.0`, `CALIBRATION_V2_SECONDS = 20.0`,
`CALIBRATION_VERSION_DEFAULT = 1`. Code: `calibrator.py` here, the maths in `emg_app/calibration_v2.py`.

**Benchmark** (`tools/calib_v2_bench.py`, leave-one-person-out models, 3 people, k holds per gesture):

| k | V1 | V2 |
|---|---|---|
| 3 | 75.9 % | 83.4 % |
| 5 | 82.2 % | 90.1 % |

V2 did **not** help the hardest wearer (Barbora). Step-by-step on real signals:
`../../doc/ROBOT_CONTROL_CALIBRATION_V2_VISUAL.html`.

### Calibration V3 (optional, OFF by default, models NOT retrained yet)

**What it is.** V3 = the V2 procedure unchanged (REST, every gesture N times, the same optimisation) **plus
per-gesture templates**: for each gesture the wearer's own calibrated channel pattern (the median over the steady
windows of all accepted holds, REST included). They are stored in `calibration.json` under a `"v3"` block, so a V3
record is a strict superset of a V1/V2 one: every older model keeps reading only `rest` / `reference` and behaves
exactly as before. A new feature family `"v3"` (relations between channels, the trend in time, and the window
compared with the wearer's own templates; `emg_app/features.py`) is computed in the one shared path
(`model_feature_vector`) for training and live. The idea and the offline measurements are in
`../../doc/ROBOT_CONTROL_CALIBRATION_V3_DESIGN.md`.

**Switch.** `CALIBRATION_V3 = False` in `robot_config.py`, a tick box in **SETTINGS** (group CALIBRATION, saved with
APPLY + SAVE) and a tick box in the **CALIBRATE** window. While it is OFF the CALIBRATE window offers V1 and V2
only and nothing in the application changes. ON adds a third choice, V3. Numbers in `emg_app/config.py`:
`CALIBRATION_V3_REPS = 3` (at least 2), `CALIBRATION_V3_MOTION_CHECK = True`, `CALIBRATION_V3_MOTION_SECONDS = 15`,
`CALIBRATION_V3_MOTION_WARN = 0.05`.

**What the wearer does.** The V2 plan, plus an optional last step **MOVE AT REST** (15 s: the hand completely
relaxed, the arm swinging or walking on the spot). It is only *checked*, never fitted: after SAVE the classifier in
use scores it and the window says how often it would have moved the robot ("while moving at rest N % of windows
would have moved the robot"; amber advice above 5 %). The raw capture is kept as
`datasets/<person>/_calibration/calibration_motion_rest.npz` (not training data; the underscore folder keeps dataset discovery away from it). SAVE does not wait for this step.

**Quality gate at SAVE (advice, never a block).** A leave-one-hold-out check of the templates, and a list of
gesture pairs whose templates are almost the same (cosine above 0.97). A gesture whose holds were all too weak, or
whose template is not finite / negative / built from fewer than 4 windows, gets **no template** (never repaired, never
borrowed); if no template survives, the plain V2 record is saved and the window says why. The report is
`calibration_v3_report.json` beside the V2 one.

**When it is better, and the caveats (read them).** In the offline harness (5 people, leave-one-person-out, 6 shared
gestures) a model with the v3 family and artefact/gain augmentation scored about +9 points on clean data (driven
by the hardest wearer Barbora, +27; the other four -0.6 to +9, partly within the noise) and +14 points under
*simulated* arm-swing noise, with false gestures on resting windows dropping from about 20 % to about 0 %.
**Every noise number is simulated**; no noisy EMG has been recorded. Templates and test clips of the harness came
from the same sitting, the one "band put on again" result rests on a single person, the dropout of a pod is not
fixed, and UP / DOWN were not part of it. **Nothing of this is verified live.**

**It does nothing until a model is retrained.** The deployed models (V1-V4) read `level` features. A V3 record
with such a model changes nothing (the window tells you so after SAVE). A model trained with the `v3` family
**refuses** to run for a wearer whose record has no templates for all its gestures (message: press CALIBRATE and
choose V3). **No `v3` model has been trained yet** (this was implemented without training anything).

**How to retrain for V3 (code ready, NOT run).** `training/train_rob_control.py --v3` trains the recipe of
`ROB_CONTROL_V4W2` (0.7 s windows, all data incl. WAVE_RIGHT, transitions, 12 of Dano's real sweeps, 2 stitchings)
into three new zoo ids next to it; nothing existing is overwritten (an existing id is refused unless `--force`):

| id | what | command |
|---|---|---|
| `ROB_CONTROL_V5CALIBV3` | GRU on the calibrated windows, training with gain + arm-swing artefact augmentation | `python training\train_rob_control.py --v3 --nn-only` |
| `ROB_CONTROL_V5CALIBV3-circ` | the same with `circ_gru` (second architecture, optional) | `python training\train_rob_control.py --v3 --nn-only --nn-kind circ_gru` |
| `ROB_CONTROL_V5CALIBV3-ml` | soft vote of ExtraTrees-500-leaf3 + RF-500-leaf3 on the `v3` feature family (templates per wearer, derived from their recordings; gain + artifact augmentation, 1 copy) | `python training\train_rob_control.py --v3 --ml-only` |

Both nets in one go: `--v3 --nn-only --nn-kind gru circ_gru`. Everything at once: `--v3 --nn-kind gru circ_gru`.
First look at the plan, which trains nothing: `python training\train_rob_control.py --v3 --dry-run`. The net only
sees calibrated windows (its input does not change in V3); the ML model needs the templates, so it **refuses** a
wearer without a V3 record. Each meta.json says it is a V3 model. The sweeps used for the variants get templates
derived under their own rest / reference. Scoring caveat: nothing here is cross-validated across people (like V4W2);
a leave-one-person-out comparison with the V2 models has to leave out the held-out person's template recordings
(`ml_cv.score_mask(D)`), and `train_model.py` prints that warning for its own sweep. Then select the model in
MODELS, switch V3 ON, CALIBRATE with V3 once per wearer, and compare with the V2 record by TEST MODEL; a real noisy
protocol (design document, section 5.2) comes before trusting it. Tests without training:
`tests\test_rob_v3_training.py`.

**A net that really reads the V3 calibration: `ROB_CONTROL_V6V3IN` (code ready, NOT trained).** The two nets above
see only the plain calibrated window, so they ignore the templates (`results/v5calibv3_test.md`: worse than V4W2).
`gru_v3` also gets, per window, the relations between channels per time step (log-ratio to the channel geometric
mean) and the window's cosine / CLR distance / log level ratio to each of the wearer's gesture templates (the same
numbers the V3 ML model uses, `emg_app.features.nn_v3_input`, one function for training, the live worker and the
comparison tool). It needs **V3 calibration ON and a V3 record with templates for all gestures**; for a wearer
without one the net **refuses** to start (message: CALIBRATE, version V3), exactly like the V3 ML model. Old
checkpoints are unchanged (a test compares them with the committed worker bit for bit). Plan first, nothing is
trained: `python training\train_rob_control.py --v3-input --dry-run`. To train (GPU, from `src`, V4W2 recipe, id is
refused if it exists): `python training\train_rob_control.py --v3-input`. Compare with V4W2 before trusting it:
`python tools\test_v5calibv3.py --new ROB_CONTROL_V6V3IN --old ROB_CONTROL_V4W2-nn-gru --out results\v6v3in_test.md`
(in-sample, simulated noise; section 2b shows whether the net really uses the templates). Tests:
`tests\test_nn_v3_input.py`. Nothing here is measured on real data yet.

**Band-orientation alert.** After every take the calibration compares the wearer's profile with the training
profile under all 16 rotations/mirrors of the 8-pod ring (`emg_app/band_check.py`). If the band sits mirrored or
rotated against how the data was recorded, a **red banner** says so. This is advice only, it never blocks a
save, and **no channel remap exists** (the 2026-12-04 "left/right swapped" live problem was a band worn
mirrored, not a model fault). Calibration cannot fix it: it rescales channels, it does not move them.

---

## Models

![The MODELS window](../../doc/images/robot_models.png)

*MODELS: tick one model, or several of the same family for a soft vote. The `ROB_CONTROL_*` rows have no accuracy columns because they are not cross-validated across people; the ticked one is the model in use.*

Which model decides: **MODELS** (any ML or NN entry of the model zoo, several of one family are soft-voted;
"save as default" writes `robot_control/selection.json`). `USE_SAVED_SELECTION = True` makes that saved choice
win over `CLASSIFIER` / `ML_MODELS` / `NN_MODELS` in the config. **Currently selected: `ROB_CONTROL_V4-nn-gru`.**

The robot models are `ROB_CONTROL_V1 … V4` in `src/models/zoo/`. Each version has three ML forests (`rf-500-leaf3`, `rf-500`,
`et-500-leaf3`, soft-voted when several are selected) and one NN: a single-layer GRU with attention pooling.

| Version | What it added |
|---|---|
| V1 | the first robot models: 3 ML forests + GRU, 232 recordings, gestures `POINT` / `FINGERS_IN_HLAFWAY` |
| V2 | those two renamed **UP / DOWN** and re-recorded (Dano only); Dano's windows repeated under 16 of his real calibration sweeps so the model learns what does not change; 246 recordings |
| V3 | **transitions**: training on stitched streams REST + clip + REST so the model has seen the REST↔gesture windows; the StickyDecoder; window 0.7 s |
| V4 | V3 + 70 clips cut automatically from the free takes (`tools/cut_takes.py`: FIST 17, OPEN 16, THUMB_UP 15, WAVE_RIGHT 22) to cut the NN's WAVE_RIGHT↔UP and OPEN↔DOWN confusions |
| V4W | the NN retrained with the correct 0.7 s window (see below); not yet measured |

**The V4 neural net** (`ROB_CONTROL_V4-nn-gru`): 4 585 parameters (24 KB), 8 gestures (`DOWN FIST OPEN REST
THUMB_UP UP WAVE_LEFT WAVE_RIGHT`), window 0.7 s at 0.75 overlap, `affine` calibration, 151 514 training windows,
0.76 ms per window on CUDA.

**Training recipe** (`training/train_rob_control.py`):

```powershell
python training/train_rob_control.py --transitions --window 0.7 --prefix ROB_CONTROL_V4 --multi-calib 12 --stream-repeats 2 --no-cv
python training/train_rob_control.py --nn-only --transitions --window 0.7 --prefix ROB_CONTROL_V4W --multi-calib 12 --stream-repeats 2
```

Other flags: `--ml-only`, `--nn-only`, `--epochs`, `--holdout-last N`, `--suffix`, `--calib-source
derived|saved`, `--nn-augment`, `--nn-adapt`. The drivers are `results/run_v4.sh` and the logs `results/rob_v*_*.log`.

**People:** trained on Dano, Betka, Bruno and Miso (Barbora, Michal and Tomáš left out). **`UP` and `DOWN`
exist for Dano only**, so they can only have learned "Dano's UP/DOWN".

**Read the numbers with these caveats:**

- None of the `ROB_CONTROL_*` models is cross-validated across people, they are fitted once on all windows of
  those four people. So the zoo shows **no leave-one-person-out score** for them and never ranks or stars them.
- The recording-grouped CV numbers quoted for V2 (ML 97.6-98.4 %) are **optimistic**: same people and the same
  sitting in train and test.
- The honest number for a *new person* on the six original gestures is the project's main result:
  ML vote 77.6 % per window (74.0 % nested), NN ≈ 72 % on one seed (`../README.md`, *Current state*).
- **V4 window bug, found afterwards:** the V3/V4 neural nets were trained on 1.0 s windows (60 samples) because
  the driver script had no `--window 0.7`, while live use feeds 0.7 s stretched to 60 samples (a signal ~1.4×
  slower than in training). The ML forests had `--window 0.7` and are not affected. V4W is the corrected net;
  whether it is better is not measured, and its sweep set differs from V4's, so a difference could not be
  attributed to the window alone.

**File sizes.** The ML forests are large (`V4-ml-et-500-leaf3` 1.1 GB, `V4-ml-rf-500` 579 MB, `V4-ml-rf-500-leaf3`
429 MB; V3 670 / 340 / 256 MB; V2 81 / 33 / 27 MB; V1 68 / 26 / 22 MB). They are **not in git** (GitHub's limit
is 100 MB per file), they exist only on the machine that trained them. The nets are 36 KB and are in git.

**Prediction log.** Each classifier answer is written as one JSON line (family, label, confidence, gate state, all
probabilities) to `robot_control/logs/predictions_<time>.jsonl`. Turn it off with `LOG_PREDICTIONS = False`.

---

## Limits and safety

Three nested layers, each inside the next, so a typo in one can never widen what the robot may do:

| Layer | Where | What it limits | Default |
|---|---|---|---|
| **Target box** `LIMITS` | app, `robot_config.py` / SETTINGS | base angle, reach, height of the target | base ±120°, reach 170-290 mm, z −80…140 mm |
| **Joint limits** `JOINT_LIMITS` | app, `ArmModel.joint_problems` | the Magician's joints for a target | J1 ±135°, J2 −4…85°, J3 −10…88°, J3−J2 −43…90° |
| **Helper clamp** `BRIDGE_LIMITS` | the 32-bit helper, last line of defence | every (x, y, z, r) sent, whatever the window asks | x, y ±345 mm, z −105…165 mm, r ±90° |

On this machine `robot_settings.json` widens the height minimum to −95 mm. A move that would need a joint past its
limit is **refused**, not clipped; so the reachable height depends on the reach (`ArmModel.z_max`).

How the numbers were found (all on the real arm, 2026-12-02): `robot_corners.py` visited every corner of the
box (z ≤ 40, and reach 280) to 0.0 mm; every target that needs J2 < 0 stopped the arm with an alarm at J2 = −5°,
so J2's minimum is −4°; powered tests at 40 % alarmed when the arms fold or stretch against each other
(J3−J2 between −46° and −55°), so that limit is −43°; J3 stalls at 89.5°; reach tops out near 305 mm (alarms at
316-330). Hand-guided extremes (`robot_record_limits.py`): J1 −136…+102°, J2 −8.8…38°, J3 −20…74°. The box is
also pulled in by one move step on each side, so one more gesture past the edge cannot reach the true limit.

**The SETTINGS window cannot widen past the hard caps** (enforced in `robot_settings.py`): base ±136°, reach
100-340 mm, height −110…170 mm, J2 −8…85°, J3 −20…90°, J3−J2 −60…0°, speed 1-100 %, and the target box must lie
inside the helper's `BRIDGE_LIMITS`.

Behaviour that keeps the robot safe:

- Nothing moves the real robot until **ACTIONS** is on. **STOP** aborts the queue and turns it off. A robot alarm
  switches actions off too.
- The helper moves only to the **latest** target, and only when the robot is not busy; targets closer than 2 mm
  to the last sent one are skipped. If no message arrives for 1.5 s it holds still. During homing nothing is sent.
- Straight-line moves (`MOVL`) are used only when the whole line is provably inside the joint limits; otherwise a
  joint-space move (`MOVJ`) is used, because the allowed joint region is convex in joint space (a straight line
  once cut through a forbidden corner and alarmed).
- The suction / gripper can switch at most once per `GRIP_MIN_INTERVAL_S` (5 s) on the real robot; a request
  inside the pause is **refused**, not queued. (In pure simulation there is no pause.) `GRIPPER_ON_MEANS_CLOSED`
  flips the meaning if the real tool does the opposite of the picture.
- On connect the arm starts from the robot's **real pose** (`SYNC_FROM_ROBOT`), never jumping to `START_POSE`;
  if that pose is outside the limits, actions stay locked and the window says why.
- First time on hardware: `--source manual`, hand near the power switch, `BRIDGE_SPEED_PERCENT` low (config
  default 50, which is fast; every powered test so far used 10-40 %, `robot_check.py` never exceeds 10 %).

---

## The simulation

![Picking up a cube with the suction](../../doc/images/robot_sim_pick.png)

A painted 3D view (own perspective, depth-sorted faces, shading) of a Magician-shaped arm on a table. Drag to
rotate, wheel to zoom, double-click to reset; `2D VIEW` shows a flat side view. The geometry follows the real
robot's measured link lengths (checked against the real joint angles to a fraction of a millimetre), so the drawn
pose is the pose the robot takes.

- **Objects**: two cubes and a cylinder (switch each on/off, drag them, add up to 6, `RESET OBJECTS`).
  `BACKGROUND` shows the table and wall.
- **Pick up and put down**: with the tool ON next to an object it picks it up and carries it; OFF drops it.
  `TOOL: SUCTION / GRIPPER` switches the tool. Objects fall onto the table or onto another object, and only things
  *below* an object support it, so cubes stack:

![Cube stacked on another cube](../../doc/images/robot_sim_stack.png)

- **Gripper**: `TOOL: GRIPPER` swaps the suction cup for a two-finger gripper (green open, red closed). It
  has a stem and a palm bar joining the fingers to the arm, and when closed on an object the fingers press its
  sides:

![Cube held by the gripper](../../doc/images/robot_sim_gripper.png)

- The simulation always runs and the speeds are `SIM_SPEED` (70°/s, 90 mm/s by default).
- Your scene is remembered in `sim_scene.json` after you change it.

---

## Recordings

Record the commands you give once, then replay them in order.

1. `RECORD`, give the commands (gestures from the armband or TEST buttons, `HOME`), `STOP + SAVE` (optionally
   with a name; an existing name is never overwritten).
2. Pick it in the list and `PLAY` (`LOOP` repeats it). Each step starts when the arm has stopped moving
   (a pause of 0.4 s between steps, `PLAYBACK_PAUSE_S` if you set it).
3. `DELETE` removes it.

Stored in `recordings.json` together with the start pose. A recording made in the simulation can be played on
the **real robot**: it first goes to the recorded start pose (refused if that pose is outside the joint limits)
and then runs the steps with the same limits and checks as live control. A recording made in smooth mode keeps how
long each gesture was held. Giving a command yourself stops a running playback.

---

## UNSURE

Button **UNSURE: ON/OFF** (default OFF = behaviour as before, the choice is remembered). A layer over the model's
probabilities, no retraining, same for ML and NN. When ON an answer is also *UNSURE* if the two best gestures are
close (`UNSURE_MIN_MARGIN`, 0.30) or the answer is smeared over several (`UNSURE_MAX_ENTROPY`, 0.50), besides the
existing "confidence below `MIN_CONFIDENCE`". UNSURE does nothing (the gate counts it like REST; in smooth mode the
arm stops after `SMOOTH_GAP_S`) and is shown on its own: a grey cell in the colour strip and "counts as: UNSURE -
reason". Both thresholds are in SETTINGS -> WHEN A GESTURE COUNTS. It is applied to the answer the gate sees (after
the HMM), so with the HMM on it fires less often than on raw windows. Defaults come from recorded windows of V4W2 /
V6V3IN (in-sample, per raw window): ~12 % of windows flagged, ~60 % of the wrong answers among them; the margin adds
little beyond confidence, entropy is the independent part. Not yet tuned on live use - lower the thresholds if it
trips on clean gestures. Test: `tests	est_unsure.py`.

## Smooth mode

**SMOOTH swaps the "when a gesture counts" numbers** (since 2026-12-09). Steps keep the usual ones
(confidence 0.7, 4 answers, hold 0.2 s, cooldown 0, same gesture again after 1.3 s, repeat 1.2 s). SMOOTH loads
`SMOOTH_PROFILE` from `robot_config.py`: confidence 0.6, 3 answers, hold 0.1 s, cooldown 0, same gesture again
0.5 s (only the gripper still fires), no repeat timer, `SMOOTH_GAP_S` 0.5 s. So the arm does not pause between
gestures and stops only when the answer is REST or the model is not sure for longer than the gap. Edit either
set in SETTINGS (the window says which mode it shows); APPLY + SAVE remembers your edits per mode, DEFAULTS puts
the built-in numbers back, switching the button never loses an edit.

**Calibration version per model.** MODELS has a "best calibration" column and CALIBRATE says which version the
model in use gets the most out of: V3 (required) for `ROB_CONTROL_V6V3IN` and `ROB_CONTROL_V5CALIBV3-ml`, V2 for
every other model (V3 would add nothing for them). For a V3 model the V3 choice is switched on and preselected.

The **SMOOTH** button (the choice is remembered). Off: one step per confirmed gesture (repeated every
`REPEAT_S` while held). On: the target moves **continuously while a gesture is active** (or a TEST button is
held) at `SMOOTH_SPEED` (25°/s, 35 mm/s by default) and stops when the gestures end. Grip and HOME still happen once.

**Gestures follow each other without stopping.** Going straight from one movement gesture to another (WAVE_LEFT →
FIST ...) just changes the direction of the target; nothing is stopped or pulled back in between. The decoder
may drop to REST for a moment on the way, so the robot is only stopped when no gesture took over within
`SMOOTH_GAP_S` (0.4 s; `0` = stop at the first REST). Releasing a TEST button still stops it at once.

On the real robot the target never runs more than `SMOOTH_MAX_LEAD_MM` (30 mm) ahead of the arm's real pose,
and when the gestures end (and none follows within `SMOOTH_GAP_S`) the robot is **stopped where it is**: its queue is
aborted and, once the helper has reported a pose measured *after* the stop, the target is set to that pose, instead of
running on to where the target had got to. (The pose is taken only after the stop: an older status made the arm
travel back a few millimetres, found and fixed on 2026-12-07.) The motion is made of short point-to-point
moves (about 10 per second), so on the real arm it can look slightly stepped; true continuous motion would need
Dobot's jog mode, which is not used.

---

## The real robot

`controller.py` and `arm.py` only compute a target pose. **Only two files talk to the robot:**

| File | Role |
|---|---|
| `robot_link.py` | the 64-bit side: starts `bridge32.py`, sends the target as JSON lines over localhost TCP (at most 10×/s), reads status back about 10×/s (real pose, joints, alarm, busy, homed, tool state) |
| `bridge32.py` | the 32-bit side, the only code that moves the robot: imports `DobotDllType`, connects (115200 baud), queues point-to-point moves, switches the suction / gripper, stops. `--simulate` runs it with no robot and no DLL |

It is a separate process because Dobot's DLL is 32-bit and the rest (Myo, torch, Qt) is 64-bit. The messages:

```
to the robot    {"x": 250, "y": 0, "z": 60, "r": 0, "grip": false, "mode": "l"|"j"}   target pose
                {"cmd": "home"} | {"cmd": "clear_alarms"} | {"cmd": "stop"} | {"cmd": "speed", ...} | {"cmd": "quit"}
from the robot  {"status": {"pose": [x,y,z,r], "alarm": false, "busy": false, "homed": true, "grip": false, ...}}
```

**Finding the port.** The helper tries the configured `BRIDGE_SERIAL` (if any), then the SDK's own "first robot"
search, then every COM port that `SearchDobot` reports, and if none connects it lists why each failed ("not
found: cable / power / driver?" or "port occupied: close DobotStudio / DobotLab / DobotLink"). A robot that is not
connected at start is retried every `AUTO_RECONNECT_S`; the RECONNECT buttons do it on demand.

The helper by hand (32-bit Python, DobotStudio closed):

```powershell
python bridge32.py --sdk-dir "C:\...\example_files"      # the real robot
python bridge32.py --simulate                            # no robot, no DLL, any Python
```

---

## Settings reference

![The SETTINGS window](../../doc/images/robot_settings.png)

*SETTINGS: changes apply to the running app and the robot at once (APPLY), and are remembered for the next start with APPLY + SAVE. Values outside what the helper and the Magician allow are corrected and listed.*

Two layers: `robot_config.py` (defaults, edit by hand) and the **SETTINGS** window, which saves only the values
that differ into `robot_settings.json`, loaded on top at start. Every row below is editable in the window within
the range shown.

| Group | Setting | Range |
|---|---|---|
| Robot | `BRIDGE_SPEED_PERCENT` robot speed | 1-100 % |
| Robot | `GRIP_MIN_INTERVAL_S` pause between suction / gripper switches | 0-60 s |
| Picture | `SIM_SPEED` turn / move speed | 5-360 °/s, 5-500 mm/s |
| Smooth mode | `SMOOTH_SPEED` turn / move speed | 2-120 °/s, 2-200 mm/s |
| Smooth mode | `SMOOTH_MAX_LEAD_MM` real robot: target may run ahead by | 5-100 mm |
| Smooth mode | `SMOOTH_GAP_S` a gesture gap this short does not stop the robot | 0-2 s |
| Target limits | base angle min / max, reach min / max, height min / max | within the hard caps above |
| Joint limits | J2, J3 min / max, J3−J2 min | within the hard caps above |
| When a gesture counts | `MIN_CONFIDENCE` | 0.3-1.0 |
| | `STABLE_PREDICTIONS` | 1-20 |
| | `CONFIRM_S` | 0-5 s |
| | `COOLDOWN_S` | 0-10 s |
| | `SAME_GESTURE_WAIT_S` | 0-20 s |
| | `REPEAT_S` | 0-20 s (0 = once) |
| Step sizes | each gesture's step (base °, reach mm, height mm) | in the window |

The smooth mode on/off choice is saved as well (`"smooth": true`). Other defaults live only in `robot_config.py`:
`START_POSE`, `END_EFFECTOR`, `SHOW_SIMULATION`, `HISTORY_LENGTH`, `STRIP_LENGTH`, the HMM numbers, the replay
source's person / session / sequence, `CALIBRATION_GESTURES` and `CALIBRATE_AT_START`.

---

## Files and what gets written

| File | Role |
|---|---|
| `run_robot_control.py` | entry point and command-line flags |
| `robot_config.py` | the defaults: source, classifier, target, gesture → action, limits, bridge, simulation |
| `robot_settings.py` / `.json` | the SETTINGS window's values, with hard caps |
| `engine.py` | signal source, classifier wrappers, `StickyDecoder`, `Gate` |
| `controller.py` | ties it together: actions, recordings, smooth mode, homing, model selection |
| `arm.py` | target pose, limits, kinematics, smooth nudging |
| `arm3d.py` | the 3D simulation: drawing, objects, picking, stacking |
| `gui.py`, `dialogs.py` | the window, the CALIBRATE and MODELS windows |
| `calibrator.py` | guided calibration V1 / V2 / V3 (V3 optional) |
| `recordings.py` | the saved command sequences |
| `robot_link.py`, `bridge32.py` | the real-robot link |
| `robot_check.py`, `robot_measure.py`, `robot_record_limits.py`, `robot_corners.py`, `robot_base_test.py` | hardware checks (below) |

Written at run time (next to the code unless noted): `robot_settings.json` (SETTINGS), `selection.json` (the chosen
models), `recordings.json`, `sim_scene.json` (your objects), `logs/predictions_*.jsonl`, and the calibration under
`datasets/<person>/` (`calibration.json`, `calibration_log.jsonl`, `calibration_v2_report.json`, and with V3 `calibration_v3_report.json`, `_calibration/calibration_motion_rest.npz`).
`selection.before_v3.json` and `robot_settings.before_*.json` are backups of earlier choices.

A map of the whole project, with a description of every file, is in
[`../../floorplan/index.html`](../../floorplan/index.html) (open it in a browser).

---

## Tests and tools

```powershell
python tests\test_decoder.py            # the HMM decoder
python tests\test_calibration_v2.py     # calibration V2 maths
python tests\test_calibrator_v2.py      # the guided calibrator
python tests\test_calibration_v3.py     # calibration V3: features, templates, refusals (no hardware)
python tests\test_calibrator_v3.py      # V3 in the calibrator and its ON/OFF switch
python tests\test_rob_v3_training.py    # the V3 training code on a few windows (CPU, trains nothing)
python tests\test_band_check.py         # the band-orientation check
python robot_control\bridge32.py --simulate    # the helper with no robot
python tools\make_robot_screens.py      # drives the window in simulation, writes all the pictures above (window, 3D scenes, SETTINGS, MODELS, CALIBRATE)
python tools\live_sim.py                # offline simulation of the live decoder and gate
python tools\cut_takes.py plot|write <take.npz> ...   # cut clips out of free takes
```

Hardware scripts (run with the **32-bit Python**, robot connected, DobotStudio closed). They move the arm slowly and
ask first; none is needed for normal use:

| Script | Does |
|---|---|
| `robot_check.py` | step-by-step first check of the real robot, never above 10 % speed, writes a text report |
| `robot_measure.py` | moves to a few safe points and records pose against joint angles (used to check the arm geometry) |
| `robot_record_limits.py` | **read-only**: you move the arm by hand, it records the extremes; nothing is ever sent to the robot |
| `robot_corners.py` | visits the corners of the target box, stops at the first alarm |
| `robot_base_test.py` | turns the base to ±90 / 120 / 135° at reach 230, stops at the first alarm |

---

## What is and is not verified

Verified (scripted tests, screenshots, the helper's `--simulate` mode, and earlier powered tests):

- the whole simulation, recordings, smooth mode and the window layout;
- the limits and joint limits on the real arm (corners, base turns, alarm boundaries, 2026-12-02);
- smooth mode against a simulated helper: the target ran 13 mm ahead, and on release the robot stopped where it
  was and the target followed it; a gesture followed directly by another (or through a 0.2 s REST) issued **0**
  stop commands, where the version before issued one (the helper is simulated, the real arm was not re-tested);
- calibration with several holds per gesture (V1 and V2, up to 6 repeats tried) on a fake armband
  (`tests/test_calibrator_reps.py`, 33 checks);
- the Dobot port search against a fake SDK (configured port, then automatic, then every reported port).

**Not verified on hardware:** models V3, V4 and V4W live (the offline numbers above are not live results); whether
V4 reduced the WAVE_RIGHT↔UP and OPEN↔DOWN confusions; calibration V2 live; smooth mode on the real arm; recordings
played on the real arm. UP / DOWN are Dano's only. The neural net is a separate second opinion in the recorder but
here it is the model that drives the robot, with its ≈ 72 % for a new person.

---

## Further reading

All in `../../doc/` (internal notes, separate from the article):

- `ROBOT_CONTROL_V4.md`, `ROBOT_CONTROL_V4_REPORT.html`: latency, phantom gestures, calibration V2, models V3-V4
- `ROBOT_CONTROL_V3_REPORT.html`, `ROBOT_CONTROL_V2_REPORT.md`: earlier versions (V2's text mentions
  `ARM_FORWARD` / `ARM_BACK` buttons, which were later removed)
- `ROBOT_CONTROL_CALIBRATION_V2_VISUAL.html`: calibration V2 step by step on real signals
- `ROBOT_CONTROL_GRU_VERSIONS.md`, `ROBOT_CONTROL_GRU_VERSIONS_REPORT.html`: the GRU versions
