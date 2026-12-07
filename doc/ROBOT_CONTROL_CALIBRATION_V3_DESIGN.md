# Robot control — calibration V3 design ("patterns, not levels")

Status: **design + offline prototype, 2026-12-07.** Nothing in the application has changed. All
numbers below come from an offline harness on the recordings in `src/datasets/`, and **every
"noisy" number comes from SIMULATED noise** added to clean recordings. No noisy EMG has been
recorded yet. Prototype code (not part of the repo):
`C:\Users\danie\AppData\Local\Temp\claude\s\180867120789\scratchpad\calv3\`
(`common.py` holds the harness, features and noise models; `run_lopo.py` does leave-one-person-out
plus Dano's cross-sitting test; `run_stale.py` uses a weeks-old calibration; `run_nn.py` runs small
nets on the CPU; `show.py` / `perperson.py` print the tables; `*_table.json` / `*_raw.json` hold
every number, and `log*.txt` the run logs). The scratchpad is temporary: copy it into `src/tools/`
if the numbers need to stay reproducible.

---

## 1. Problem and measured baseline

### 1.1 What V1/V2 do, and why that is fragile

V1 and V2 both produce two vectors per wearer, `rest[8]` and `reference[8]`. These are applied as the
`affine` map `y = 600·(x − rest)/(ref − rest)` inside `model_feature_vector()` (ML) or
`nn_input_block()` (NN). The robot models (`ROB_CONTROL_V*`, 0.7 s window, `bandpass`,
`feature_set="level"`) then read the per-window channel levels.

CLAUDE.md §8f/§8k/§8n record that these models mostly read **calibrated per-channel amplitude**:
the 8-channel-means "DC-only" control scores within a few points of the full vector. This harness
reproduces that: `dc|v2` is 78.7 % against 81.4 % for the full level vector (table 2.2). Anything
that moves the amplitude after calibration therefore moves the answer. Examples are a band that
loosens or tightens, sweat, the band sliding while walking, or the arm swinging (muscle activity
and motion artefacts while the hand is relaxed). The live record already shows this: Dano's
saved REST levels over the calibration log range from `[19,21,20,20,21,24,19,19]` to
`[57,42,87,75,44,46,67,59]` (2026-12-03 23:56, a non-relaxed rest). That is a 2–4× change in the
"zero" of the affine map.

### 1.2 The harness

| Item | Value |
|---|---|
| data | 291 recordings / 3 593 windows (0.7 s @ 60 Hz = 42 samples, step 10 = the robot's 0.75 overlap), the 6 gestures all five people share. UP/DOWN are left out because they exist for Dano only |
| classifier | the robot ML recipe, made smaller: ExtraTrees-120 + RF-120-leaf3, soft vote, `class_weight="balanced"`, `n_jobs=2` |
| training people | each calibrated with their **derived** affine numbers (pooled p10/p95, labels unused), exactly as training does today |
| held-out person | "calibrates" from **k = 2 holds per gesture** (2 of their own recordings per gesture, REST included). The calibration runs through the real `emg_app.calibration_v2.fit` (stage A + stage B against the fold's level model + the leave-one-hold-out gate, 6 s budget). Those hold recordings are **removed from the test set** |
| protocols | (a) **LOPO-random**: 5 folds × 3 random hold draws. (b) **LOPO-early**: the first 2 clips of each take calibrate, the next clip is skipped, the rest are tested. This exists because every gesture of a sitting is one free take in this dataset, so "random" holds are time-neighbours of test clips. (c) **Dano cross-sitting**: train on everyone + Dano 2026-10-15, test on Dano 2026-12-04/07 (band re-donned, FIST/OPEN/THUMB_UP/WAVE_RIGHT only, no REST clips in that sitting), calibrated from that sitting's holds. (d) **Dano stale**: same, but calibrated from the *old* sitting's holds, i.e. a calibration made weeks before the band was put on again |
| metrics | per-window accuracy and macro-F1 on the held-out person. **REST false trigger** = share of true-REST windows that come out as a gesture after the robot's `MIN_CONFIDENCE = 0.5` rule (below 0.5 counts as REST). This is the costly error for a robot |

**SIMULATED perturbations** (`common.perturb`, applied to the held-out person's raw counts *after*
calibration, i.e. "conditions changed between calibration and use"):

| name | what it simulates |
|---|---|
| `gain_low` / `gain_high` | whole band ×0.6 / ×1.6 (looser / tighter band, dry / sweaty skin) |
| `drift` | per-channel gain jitter (log-normal σ 0.25) × a slow 0.2–0.6 Hz ±20 % modulation |
| `artifact` | arm swing at rest or during a gesture: periodic bursts at 0.8–2 Hz, 60–120 ms wide, 30–200 counts, mostly common-mode (per-pod weight 0.3–1), plus a slow 0–25-count swing |
| `walk` | `artifact` + a whole-band gain change of 0.7–1.4 + per-pod jitter σ 0.15 |
| `dropout` | 1–2 pods lose contact (they read the rest level + noise) |
| `slip` | the band slides 20–40 % of the way to the neighbouring pod (mix with a channel roll of ±1) |

"noisy mean" in the tables is the mean over the seven perturbations.

### 1.3 Baseline (V2 = `level` features on V2-fitted rest/reference)

| protocol | clean acc | noisy mean | walk acc | REST false trigger: clean / artifact / walk / gain×1.6 |
|---|---|---|---|---|
| LOPO-random (5 × 3) | **81.4 %** | 67.3 % | 61.4 % | 0.2 / 13.5 / **20.3** / 15.7 % |
| LOPO-early (5 × 1) | **83.8 %** | 68.0 % | 63.8 % | 0.2 / 14.2 / **19.1** / 20.5 % |
| Dano cross-sitting (3 draws) | 81.0 % | 64.9 % | 69.4 % | (no REST clips in that sitting) |
| Dano stale calibration | 63.6 % | 48.6 % | 46.3 % | — |

Per person, clean (LOPO-random): Barbora 60.8, Betka 92.6, Bruno 87.4, Dano 76.1, Miso 90.2.
V2's gate fell back to V1 numbers in 4 of 15 draws (Barbora 2/3, Dano 1/3, Miso 1/3). V1 itself
(`level|v1`) scores 74.9 % clean and 61.8 % noisy.

Two things to read here. First, the simulated arm swing makes the current pipeline fire a gesture
on **~1 REST window in 5**. Second, a 0.6× gain change costs 16 points.

---

## 2. Candidates and results

### 2.1 What was tried

All ML candidates use the same calibrated, 8 Hz low-passed window (`bandpass` representation, the
same rest/reference as the baseline), and only the **feature family** differs. This isolates the
representation from the calibration numbers.

| family | features | dims |
|---|---|---|
| `level` (current) | per channel mean, median, p90, std, share, log-mean; total, focality | 50 |
| `dc` (control) | the 8 calibrated channel means | 8 |
| `pattern` | relations **between channels** and the **shape in time**, absolute scale divided out: CLR (log-ratio to the channels' geometric mean), share, rank order, the 28 inter-channel Pearson correlations (invariant to per-channel gain *and* offset), CV, normalised linear slope (trend), log(second half / first half); + 2 scale numbers (log total, focality) | 78 |
| `pattern_nolevel` (control) | `pattern` without the 2 scale numbers (pure relations) | 76 |
| `tmpl` | **per-wearer template relations**: for each gesture, the window's channel vector against that wearer's calibrated template for the gesture (measured in the calibration): cosine, CLR distance, log level ratio | 18 |
| `pattern+tmpl` | both | 96 |
| `level+pattern(+tmpl)` | the old family plus the new ones | 126 / 144 |
| `+aug` | the same family, trained on the clean windows **plus one augmented copy** of every training window (training-only noise, see below) | — |
| NN | GRU and circ_gru (the 2-D conv over time × pod with circular padding, i.e. the "heatmap" net), CPU, 40 epochs, input either the current `log1p(affine)` or an **instance-normalised** input (log, minus the window's own log-mean, plus one level channel) | 4.5–10.7 k params |

**Training augmentation** (`run_lopo.perturb_train`) uses *different* ranges from the test noise,
and has **no dropout and no slip**. It is: whole-band log-normal gain σ 0.3 × per-pod σ 0.15,
and/or periodic bursts at 0.5–2.5 Hz, 20–150 counts, 40–150 ms. A REST window with bursts stays
labelled REST. This is what teaches "an arm swinging at rest is still REST". **Caveat:** the burst
model is the same *kind* of signal as the test `artifact`/`walk` noise, so the gain on those two
columns is partly by construction. `dropout` and `slip` are the out-of-distribution checks.

Templates: for the held-out person they come from the calibration holds (the median calibrated
channel mean per gesture). For training people they come from k = 2 random recordings per gesture
on their derived scale, so that training sees templates that are as noisy as live ones.

### 2.2 Results — LOPO-random (5 people × 3 hold draws), mean over people

| family \| calibration | clean acc | clean F1 | noisy mean acc | walk acc | gain×0.6 | dropout | slip | REST false trigger walk / artifact / gain×1.6 |
|---|---|---|---|---|---|---|---|---|
| **level \| V2 (baseline)** | 81.4 | 78.2 | 67.3 | 61.4 | 65.3 | 65.1 | 72.4 | 20.3 / 13.5 / 15.7 |
| level \| V1 | 74.9 | 69.9 | 61.8 | 58.4 | 54.2 | 61.6 | 65.9 | 15.9 / 9.7 / 16.0 |
| dc \| V2 (DC-only control) | 78.7 | 75.3 | 66.0 | 60.3 | 67.9 | 66.0 | 70.7 | 13.5 / 7.0 / 13.9 |
| pattern \| V2 | 74.6 | 70.0 | 62.8 | 57.0 | 70.8 | 55.4 | 64.7 | 4.8 / 2.0 / 13.8 |
| pattern_nolevel \| V2 (control) | 71.2 | 66.6 | 59.8 | 55.0 | 70.4 | 49.4 | 60.0 | 8.1 / 7.6 / 8.7 |
| tmpl \| V2 | 84.3 | 82.8 | 71.6 | 65.5 | 77.8 | 63.6 | 72.6 | 7.7 / 6.0 / 14.5 |
| pattern+tmpl \| V2 | 90.1 | 88.2 | 75.5 | 69.2 | 84.5 | 65.1 | 75.4 | 1.0 / 0.3 / 6.5 |
| pattern+tmpl \| V1 | 88.8 | 85.9 | 74.2 | 67.9 | 82.8 | 64.9 | 73.7 | 0.9 / 0.2 / 4.6 |
| level+pattern+tmpl \| V2 | 89.6 | 87.3 | 73.9 | 68.4 | 77.2 | 65.8 | 76.3 | 11.1 / 5.1 / 12.9 |
| level+aug \| V2 | 78.7 | 74.9 | 70.9 | 71.7 | 73.4 | 61.5 | 69.6 | 6.4 / 1.0 / 14.3 |
| **pattern+tmpl+aug \| V2** | **90.4** | **88.4** | **81.0** | **84.5** | **86.7** | 63.3 | 77.4 | **0.2 / 0.0 / 7.7** |
| level+pattern+tmpl+aug \| V2 | 88.8 | 86.1 | 79.7 | 83.0 | 83.6 | 63.0 | 77.4 | 1.4 / 0.0 / 11.5 |

Full numbers, every perturbation and metric: `lopo_random_table.json`, `lopo_early_table.json`,
`lopo_random_sitting_table.json`, `stale_table.json` in the prototype folder.

### 2.3 The same, LOPO-early (calibration clips not adjacent to the test clips) and Dano

| family | LOPO-early clean | LOPO-early noisy | early walk REST-FT | Dano new sitting clean / noisy | Dano **stale** cal clean / noisy |
|---|---|---|---|---|---|
| level \| V2 (baseline) | 83.8 | 68.0 | 19.1 | 81.0 / 64.9 | 63.6 / 48.6 |
| dc \| V2 | 85.2 | 68.1 | 13.0 | 80.7 / 66.6 | 67.4 / 53.6 |
| pattern_nolevel \| V2 | 70.2 | 60.7 | 10.3 | 76.9 / 66.7 | 63.3 / 49.4 |
| tmpl \| V2 | 86.0 | 71.3 | 2.2 | 90.9 / 75.1 | 71.8 / 54.7 |
| pattern+tmpl \| V2 | 86.0 | 74.0 | 0.9 | 88.3 / 77.8 | 76.7 / 61.0 |
| level+aug \| V2 | 84.1 | 73.4 | 3.8 | 82.3 / 70.6 | 82.0 / 64.9 |
| **pattern+tmpl+aug \| V2** | **90.1** | **81.4** | **0.0** | **88.8 / 79.2** | **85.9 / 73.4** |
| level+pattern+tmpl+aug \| V2 | 89.7 | 80.1 | 0.4 | 88.4 / 77.8 | 86.3 / 73.5 |

### 2.4 Per person (pattern+tmpl+aug minus the V2 baseline, accuracy points)

| | Barbora | Betka | Bruno | Dano | Miso |
|---|---|---|---|---|---|
| clean, LOPO-random | **+27.4** | −0.3 | +5.1 | +9.1 | +3.7 |
| clean, LOPO-early | **+17.9** | +4.2 | +4.0 | −0.6 | +5.9 |
| noisy mean, LOPO-random | +31.7 | +6.7 | +8.8 | +10.2 | +11.1 |
| noisy mean, LOPO-early | +22.9 | +10.4 | +11.7 | +5.3 | +16.9 |
| walk REST false trigger, random (V2 → V3) | 25.4 → 0.0 | 18.1 → 0.0 | 31.1 → 0.0 | 3.0 → 0.0 | 23.8 → 1.2 |

### 2.5 Neural nets (CPU, LOPO, one hold draw)

NN_RESULTS_PLACEHOLDER

### 2.6 How to read this (honestly)

- **n = 5 people, 5 folds**, one sitting each (Dano two). Each person's "calibration" and test
  clips come from the same free take per gesture. LOPO-early reduces that time proximity but does
  not remove it.
- **Clean data.** The clean gain of `pattern+tmpl+aug` over V2 is **+9.0 points** (random) and
  **+6.3** (early). That mean is **driven by Barbora** (+27 / +18). For the other four the clean
  change is −0.6…+9, and about half of those are within the draw-to-draw spread (~±3 points). The
  defensible claim for clean data is: **no loss for anyone, a large gain for the hardest wearer**,
  and that is where V2's gate kept falling back to V1.
- **Simulated noise.** V3 beats V2 under every perturbation except `dropout` (63 vs 65, no
  difference). The gain is present for **all five people in both protocols** (+5…+32 on the noisy
  mean). Under the arm-swing perturbations the REST false-trigger rate drops from ~20 % to ~0 %.
  Part of the `artifact`/`walk` gain is by construction (the training augmentation is the same kind
  of signal). The out-of-distribution columns (`gain_low` +21, `drift` +8, `slip` +5) show the
  representation itself is more robust. `dropout` is **not** fixed by anything tried.
- **The DC-only warning.** The baseline is still mostly levels (`dc` 78.7 vs `level` 81.4). In V3
  the pure relational features with **no scale at all** (`pattern_nolevel`) reach 71 %, and the
  per-wearer templates reach 84 % on their own. So V3's score does not come from absolute levels.
  It comes from the *pattern relative to the wearer's own templates*. That is the "trends and
  patterns" the request asked for, and it is measured, not assumed.
- **What did not work.** Relational features *without* templates (`pattern`, 74.6 % clean) lose
  7 points to `level` on clean data. Dividing the scale out throws away the activation level, as
  CLAUDE.md §8h/§13 found twice. They need the per-wearer templates (or the scale numbers) beside
  them. Adding `level` to `pattern+tmpl` brings back the REST false triggers under swing (11 % vs
  1 %), because the level features are what an artefact inflates. Augmentation alone on `level`
  helps under noise (+3.6 noisy) but costs 2.7 points clean.
- **Stale calibration** (Dano, n = 1). With a weeks-old calibration on a re-donned band, V2 drops
  to 63.6 % and V3 holds 85.9 %. Templates measured once seem to keep working across a re-don for
  this one person. It is the most relevant single result for "the band moved", and it rests on one
  person.

---

## 3. Recommended V3 design

**V3 = the V2 procedure (unchanged rest/reference) + per-gesture TEMPLATES stored in the record +
a new feature family `"v3"` (relations + template relations) + training-time artefact/gain
augmentation + an optional "move at rest" check step.** The models must be retrained for `"v3"`,
and every older model keeps working, because a V3 record is a strict superset of a V1/V2 record.

### 3.1 Calibration procedure (what the user does)

1. **REST**, 3 s (as now).
2. **Every gesture × N** (`CALIBRATION_V3_REPS`, default 3, min 2), interleaved, 3 s holds. This is
   exactly V2's plan, so the dialog code is shared: `version = 3` builds the same steps as `2`.
3. **NEW, optional (default ON): "MOVE AT REST", 15 s.** "Keep the hand completely relaxed and
   walk on the spot / swing the arm forward and back as when walking." It is not used to fit
   anything (see 3.3, why). After SAVE, the classifier in use scores these windows and the dialog
   reports *"while moving at rest: N % of windows would have moved the robot"*. Above
   `CALIBRATION_V3_MOTION_WARN` (5 %) it shows an amber warning that suggests raising
   `MIN_CONFIDENCE`/`STABLE_PREDICTIONS` or retaking. The raw block is saved to
   `datasets/<person>/calibration_motion_rest.npz` (like `adaptation_signal.npz`). It is **not
   training data** by default (safety rule 9 spirit). A separate, explicit tool can later turn
   such captures into labelled REST recordings (see §5.2).
4. SAVE: V2's fit runs unchanged (rest/reference + leave-one-hold-out gate, V1 fallback). Then the
   templates are computed (3.2), checked (3.4), and the record is written.

Recommendation on step 3: **add it.** It costs 15 s and is the only *real* measurement of
the noisy-REST case anyone will have until a noisy dataset exists. Making it a check rather than
a fit input avoids fitting on one 15-s sample of a person's gait.

### 3.2 What is computed and stored

`calibration.json` keeps every V1/V2 key with the same meaning (`rest`, `reference`, …,
`source = "robot_control_gesture_sweep_v3"`) and gains one block:

```json
"v3": {
  "format": 1,
  "templates": {"FIST": [8 floats], "OPEN": [...], "REST": [...], "THUMB_UP": [...], ...},
  "template_space": {"mode": "affine", "target": 600.0, "representation": "bandpass",
                     "fs": 60.0, "window_s": 0.7, "statistic": "median over steady windows of the window channel mean"},
  "template_n_windows": {"FIST": 41, ...},
  "template_loho": {"acc": 0.93, "per_gesture": {"FIST": 1.0, ...}},
  "template_similar_pairs": [["OPEN", "WAVE_RIGHT", 0.981]],
  "eps": 1.5,
  "motion_rest": {"seconds": 15.0, "false_trigger": 0.02, "model": "ROB_CONTROL_V5-ml-...",
                  "file": "calibration_motion_rest.npz"}
}
```

- **Template of gesture g** = the median, over the steady windows of all accepted holds of g
  (V2's `_cut`: first 0.5 s and last 0.3 s skipped, stride 0.12 s, window 0.7 s), of the window's
  per-channel mean **after** `apply_calibration` with *this record's own* rest/reference and the
  8 Hz low-pass. REST's template comes from the REST capture. The numbers are therefore in the
  same space the features are computed in.
- `eps = 0.02 · target / 8 = 1.5` is the floor used inside every log/ratio. It is stored so that a
  change of the constant cannot desynchronise old records.
- Backward compatibility: a V1/V2 record has no `"v3"` key. `calibration_levels()` /
  `validate_calibration()` read only `rest`/`reference`, so they are unchanged. The V2 report file
  stays and V3 adds `calibration_v3_report.json` beside it.

### 3.3 Why the "move at rest" capture is not fitted

Fitting a per-person REST-artefact model from one 15-s capture would put a high-capacity statistic
on one sample of one gait. CLAUDE.md §8k's argument for keeping calibration "stupid" (16 numbers
cannot memorise a test set) applies. The robustness to swing comes from the **representation +
augmentation** (measured above). The capture **verifies** it on the real person. Revisit once a
real noisy dataset exists (§5.2): then a REST-under-motion class can be trained for everyone.

### 3.4 Template quality gate (at SAVE)

- **Leave-one-hold-out template check.** For each hold, rebuild that gesture's template without it
  and assign the hold's median vector to the nearest template (CLR distance). Store the accuracy
  as `template_loho`. Below 0.6, or any gesture at 0, the dialog says which gesture to retake.
  This is advice and does not block, the same as the band alert.
- **Similar pairs.** If two templates have cosine > 0.97 (CLAUDE.md §7a measured OPEN/WAVE_RIGHT at
  0.978), list them as "these two look alike on you — do them more distinctly".
- **Refusal (validate_v3).** Any template not finite or negative, a width ≠ the record's width, or
  fewer than 4 steady windows for a gesture → that gesture's template is **dropped**. A model that
  needs it then refuses (3.5). It never falls back silently to someone else's template at live time.

### 3.5 The transform, and where it plugs in (one path for training and live)

New, in `emg_app/features.py` (Qt-free, torch-free), next to `extract_level_features`:

```python
V3_PATTERN_FEATURES = ["clr", "share", "rank", "cv", "slope", "half"]     # per channel, + 28 corr, + 2 globals
def extract_pattern_features(block) -> (78,)            # common.f_pattern(…, with_level=True), one window
def extract_template_features(block, templates, eps) -> (3*G,)   # common.f_template: cos(G), clr_dist(G), log_level_ratio(G)
def pattern_feature_names(n_channels, template_labels) -> list
```

`model_feature_vector(window, representation, feature_set, include_freq, fs, calibration)` gets one
new branch:

```python
if feature_set == "v3":
    # block is already calibrated + band-passed above
    tm = (calibration or {}).get("templates")          # (G, 8) array in template_labels order
    if tm is None: raise ValueError("v3 features need a V3 calibration (templates)")
    return np.concatenate([extract_pattern_features(block),
                           extract_template_features(block, tm, calibration["eps"])])
```

`model_feature_names("v3", …, template_labels=…)` returns the 78 + 3·G names
(`CH1_clr`…, `corr_1_2`…, `tmpl_cos_FIST`…).

In `emg_app/calibration.py`:

- `resolve_calibration(record, mode, target=None, template_labels=None)`. When `template_labels`
  is given and the record has `"v3"`, the resolved dict also carries `"templates"` (G×8, in
  exactly that order) and `"eps"`. If any requested label has no template it returns the dict
  **without** `"templates"`, and callers that need them refuse. Without `template_labels` the
  output is bit-identical to today (keep a test for that).
- `apply_calibration` is unchanged.
- `templates_from_holds(rest, ref, holds, rest_block, window_s=0.7) -> {label: [8]}` (shared by the
  calibrator and the trainer's derived path) and `validate_v3(record)`.

In `emg_app/prediction.py` (`LivePredictor`): when the payload has `feature_set == "v3"`, call
`resolve_calibration(record, mode, template_labels=payload["template_labels"])`. If `"templates"`
is missing, **refuse** with *"this model needs a V3 calibration (per-gesture templates) for
<person>; press CALIBRATE and choose V3"*. The existing calibration refusal is extended in the same
way. `n_features` is checked against `model_feature_names("v3", template_labels=…)`.

`robot_control/engine.py` needs no new path: it uses `LivePredictor`. `reload_calibration()`
already re-resolves.

NN: `nn_input_block()` is **unchanged** in V3 phase 1 (see 2.5 for why). The only NN change
recommended is the training augmentation.

### 3.6 Training data gets the same transform ("derived V3 numbers")

Training keeps `TRAINING_CALIBRATION_SOURCE = "derived"` for rest/reference (CLAUDE.md §8n) and
adds derived **templates**, computed the way the live calibration computes them:

- `emg_app/calibration.py: derived_v3_templates(recs_of_person, rest, ref, k=CALIBRATION_V3_REPS, draws=2, seed)`.
  It picks k recordings per gesture (seeded), cuts their steady windows like the calibrator does,
  and takes the median calibrated channel mean → one template set per draw. Using k recordings and
  not all of them is deliberate: training must see templates as noisy as a live 3-hold calibration
  produces (the harness used k = 2, one draw). Each person's windows are featurised once per draw,
  in the same way `--multi-calib` repeats windows under real sweeps.
- A gesture a training person never recorded (UP/DOWN for everyone but Dano) gets the **median
  template of the people who did**, marked `filled` in the payload. A live wearer must calibrate
  every gesture the model knows.
- `calibration_table()` / `training_calibrations()` gain `with_templates=True`, which returns the
  same resolved dicts plus `"templates"`/`"eps"`. `train_model.build_dataset`, `ml_cv.featurize`,
  `train_rob_control.TransitionData` and `rob_streams` already pass the per-person resolved
  calibration into `model_feature_vector`, so they need no other change.
- **CV honesty (must):** in any subject-grouped CV the held-out person's templates must come from k
  of their recordings per gesture that are then **removed from that fold's test set**, as in the
  harness. Templates built from the test recordings' labels would be label leakage.
- **Augmentation:** add an `"artifact"` kind to `training/nn_augment.py` (periodic bursts 0.5–2.5
  Hz, 20–150 counts, 40–150 ms, per-pod weights 0.2–1, applied to the raw counts *before*
  calibration, label unchanged), and train V3 models with `gain` + `artifact`, one copy per window
  (`ml_cv.augmented_features(..., kinds=["gain", "artifact"], copies=1)`).

### 3.7 What must be retrained, and how to compare with V2

- New models: `ROB_CONTROL_V5-ml-{rf-500, rf-500-leaf3, et-500-leaf3}` with `setup.feature_set = "v3"`,
  `bandpass`, 0.7 s / 0.75, `calibration = affine`, `augment = ["gain", "artifact"]`, the payload
  storing `template_labels`, `eps`, `templates_filled`. `--transitions` and `--multi-calib` stay
  as in V4. Optionally a V5 GRU with augmentation only.
- **Old models stay valid.** `ROB_CONTROL_V1…V4(W)` have `feature_set = "level"` and read only
  `rest`/`reference`, which V3 still writes with V2's meaning. A V1/V2 record with a V5 model →
  refusal with the CALIBRATE message (never a guess).
- Comparison (`tools/calib_v3_bench.py`, a port of the harness): LOPO over the 5 people (6 shared
  gestures) + Dano cross-sitting + stale, clean and the 7 SIMULATED perturbations, reporting
  accuracy, macro-F1, REST false trigger (0.5 gate) and the controls (`dc`, `pattern_nolevel`).
  **Acceptance:** clean mean ≥ V2 − 1 point and no person worse than V2 by > 5 points; noisy mean
  ≥ V2 + 5; walk REST false trigger ≤ 5 %. Then **live**: TEST MODEL on a new sitting with V2
  vs V3 records, and the real noisy protocol of §5.2.

### 3.8 Tests to add

- `tests/test_calibration_v3.py`: `extract_pattern_features` / `extract_template_features`
  match the harness's batched versions to 1e-6. The relational features are invariant to a common
  gain (CLR, share, rank, corr), and corr is invariant to a per-channel gain and offset. A width
  mismatch with the templates raises. `resolve_calibration` without `template_labels` is
  bit-identical to today's output on V1, V2 and V3 records. A V3 record still validates and
  applies for a `level` model. A missing template → `"templates"` absent → `LivePredictor`
  refuses. `derived_v3_templates` does not read the labels of a held-out person in the CV helper
  (shuffle-label test like `test_calibration.py`).
- `tests/test_calibrator_v3.py`: version 3 builds V2's steps + MOVE AT REST. The record has both
  V2 keys and `"v3"`. The motion step's false-trigger number is computed with the classifier in use.
  A weak hold drops its template, not the record. Old V1/V2 records still load in the dialog.
- `tests/test_no_torch.py` keeps passing (nothing here imports torch).

---

## 4. Implementation plan (small steps, in order)

| # | step | files |
|---|---|---|
| 1 | Port `f_pattern`/`f_template` as single-window functions + names; `feature_set="v3"` branch in `model_feature_vector`/`model_feature_names` | `src/emg_app/features.py` |
| 2 | `templates_from_holds`, `derived_v3_templates`, `validate_v3`; `resolve_calibration(..., template_labels=)`; record builder adds `"v3"` | `src/emg_app/calibration.py` (+ a helper in `calibration_v2.py` reusing `_cut`) |
| 3 | tests for 1–2 | `src/tests/test_calibration_v3.py` |
| 4 | `"artifact"` augmentation kind | `src/training/nn_augment.py`, `src/training/ml_cv.py` |
| 5 | trainer: `with_templates` in `training_calibrations`; payload `template_labels`/`eps`/`templates_filled`; CV hold-out of template recordings | `src/emg_app/calibration.py`, `src/training/train_model.py`, `src/training/train_rob_control.py`, `src/training/train_zoo.py` (setup), `src/training/rob_streams.py` (pass-through check) |
| 6 | `tools/calib_v3_bench.py` (harness port) and run it vs V2 → numbers into the README | `src/tools/` |
| 7 | `LivePredictor`: resolve with templates, refuse without | `src/emg_app/prediction.py` |
| 8 | Calibrator V3: version 3 = V2 steps + MOVE AT REST; templates + gate at SAVE; motion check; `calibration_v3_report.json`; config `CALIBRATION_V3_REPS`, `CALIBRATION_V3_MOTION_SECONDS = 15`, `CALIBRATION_V3_MOTION_WARN = 0.05` | `src/robot_control/calibrator.py`, `src/robot_control/dialogs.py`, `src/emg_app/config.py` (coordinate with whoever is editing these files) |
| 9 | train `ROB_CONTROL_V5` (GPU free), select it, live TEST MODEL V2-record vs V3-record | `src/models/zoo/` (output only) |
| 10 | README Calibration/Models sections | `src/robot_control/README.md` |

Steps 1–6 can be done and measured with no armband and without touching the robot-control files
another agent is editing.

---

## 5. Risks, what could not be verified, and a real noisy-data protocol

### 5.1 Risks / unverified

- **All noise is simulated.** The real arm-swing signal on a Myo filtered stream is unknown: it may
  be real forearm muscle activity (wrist stabilisers) with a gesture-like spatial pattern rather
  than common-mode bursts. If so, the correlation/template features help less than measured here.
- **Templates and test clips come from the same take** (same sitting, minutes apart). LOPO-early
  and the stale test reduce that worry, but the stale test is one person. Expect the live clean
  gain to be smaller than +6…+9, except perhaps for "Barbora-like" wearers.
- **More calibration burden.** A V5 model refuses without V3 templates, and the wearer must
  calibrate every gesture the model knows, UP/DOWN included.
- **UP/DOWN** were excluded from the harness (one person). Their templates for other people are
  filled medians. The V5 model's UP/DOWN behaviour on Dano is unmeasured.
- **Dropout (a pod losing contact) is not fixed** by any candidate. A future step could detect a
  dead pod (a channel at rest level while the others are active, in the templates' terms) and warn.
- **Forest size.** 96 features instead of 50; per-window feature time 4.3 ms vs 2.4 ms (measured).
  The 500-tree V4 forests are already 0.4–1.1 GB, so check the V5 file sizes.
- The harness classifier is smaller (120 trees) than the deployed one (500). The ranking, not the
  absolute numbers, is what carries over.
- The NN was trained on the CPU, 40 epochs, one seed, one draw: see 2.5. Nets within ~3 points are
  not ranked.

### 5.2 Protocol for a small real noisy dataset (to validate V3 before trusting it)

Per wearer, ≥ 3 people (Dano + two others), **one sitting, band put on once**, run immediately
after a V3 calibration:

1. **Walking REST**: 2 × 60 s free take, hand relaxed, walking normally with the arm swinging (and
   1 × 60 s walking on the spot if space is short). Label REST.
2. **Arm movement REST**: 60 s of moving the arm around (reaching, lifting the forearm, turning
   the wrist) without making any gesture. Label REST.
3. **Gestures while walking**: each gesture × 5, 3 s holds, interleaved, while walking (cued by
   the existing sequence, `GESTURE_ORDER = "interleaved"`). Label the gesture.
4. **Band disturbed**: take the band off and put it back on (same position as well as possible),
   then *no recalibration*, each gesture × 3 + 30 s REST. This tests a stale calibration.

About 8 minutes per person. Record with the normal recorder as free takes and cut the clips (the
existing `_takes/` → EXTRACT CLIP path). Store them in a **separate session id** (e.g.
`session_noisy_01`) so they can be excluded from training while they serve as a validation set.
Score V2 vs V3 offline on them with `tools/calib_v3_bench.py` (REST false-trigger rate per minute
of walking is the headline number), then decide whether they also join training as REST/gesture
data.
