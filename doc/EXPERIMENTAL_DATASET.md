# Experimental dataset (1M samples) and experiment framework

Generated 2026-12-07 outside the repo (on the author's disk, folder `EMG_experimental`), 1 000 369 samples (369 real clips + 1 000 000 variants), ~2.6 GB, NOT in git. This repo holds the generator (`src/tools/experimental_dataset/`: `scripts/generate.py`, `augment_lib.py`, `configs/`) and the experiment framework (`src/tools/experimental_dataset/package_templates/experiments/`). Rebuild: `python scripts/build_sources.py` then `python scripts/generate.py`, `python scripts/make_package.py`. The package carries its own `CLAUDE.md` and `prompt.txt` for the big computer. Everything below is the training plan shipped with the package.

# Training plan for the experimental dataset (instructions for the big computer)

Everything about using this dataset is in this one file plus `DATASET_FORMAT.md`. The dataset was generated WITHOUT
training any model; nothing here has been run yet. The goal: run MANY models, keep improving until there is a really good
one, and find out WHAT in the data and the setup matters.

## 0. Setup (once)
1. Copy `portable_training_dataset/` (or its `archives/` parts) to the big computer, extract all `part_*.zip` into one empty folder.
2. `python -m venv .venv`, activate, `python -m pip install -r requirements.txt`; install torch for that GPU separately.
3. `python scripts/verify_integrity.py` must print `RESULT: PASS`.
4. `import sys; sys.path.insert(0, "loader"); from dataset_loader import EMGDataset`

## 1. The honesty rules (read before reading any score)
* The 1 000 000 generated samples are variants of **369 real clips from 5 people**. A score on generated test samples
  measures how well a model undoes the generator, not how well it works on a new person.
* **Report every result on three test sets, always:**
  1. `scheme="person_holdout", split="test"`, `categories=["original"]` (real clips of unseen people: the honest number),
  2. `scheme="person_holdout", split="test"`, all valid categories (generated, unseen people),
  3. `scheme="default", split="test"` (same people, unseen source recordings).
  Quote (1) first. If (2) is far above (1) the model learned the generator.
* Keep a **DC-only control** (the 8 channel means) in every sweep. If it scores near the full model, the model reads
  amplitude levels, not gestures (`CLAUDE.md` 8f / 8k of the project).
* UP and DOWN exist for one person only; they cannot be judged across people.
* Never tune on the test split. Choose by `validation`, report on `test` once.
* `ambiguous`, `unverified`, `invalid` are not training data by default. `invalid` is for robustness tests.
* Use class weights (WAVE_LEFT has 92 k, REST 162 k samples), or sample balanced.

## 2. Experiment grid (run as many as time allows; log every run to one CSV)
Factors, each varied on its own against a fixed baseline, then in combinations:

| factor | values |
|---|---|
| model | ExtraTrees, RandomForest, HistGradientBoosting, SVM, LDA, kNN, LightGBM/XGBoost; GRU, LSTM, TCN, CNN-GRU, circ-GRU (2-D conv over time x pod, circular padding), small Transformer, 1-D ResNet |
| input | window 0.5 / 0.7 / 1.0 s at 50 Hz; level features / v3 features (section 3) / raw sequence |
| categories used for training | original only; + conservative; + temporal; + noise_heavy; + all valid; + hybrids with soft labels; + hard_negatives |
| labels | hard (argmax) / soft (weights) |
| split scheme | default / person_holdout |
| calibration | OFF / affine (V2) / V3 (section 3) |
| seeds | at least 3, report mean +- std |

Rules for the sweep: change one factor at a time first; keep a table of (factors, validation score, test score (1),
(2), (3), DC-only control, seconds, parameters). Stop a branch when it is clearly behind, widen where it wins. Repeat the
best 3 setups with 5 seeds and report the spread: differences below the seed spread are not differences.

Useful questions the data can answer (that the 369 real clips alone cannot):
* Does adding category X to the original clips raise score (1)? (ablation, one category at a time)
* Do noise_heavy / hard_negatives reduce false gestures on REST under arm movement?
* Does soft-label training on hybrids / morphs help or hurt the clean classes?
* Is `invalid` data useful as a robustness test only?

## 3. Calibration V3 ON / OFF (the selector)
The dataset itself is not calibrated per person (device counts; per-person levels are in `configs/person_levels.json`).
So calibration is part of the experiment grid, not baked in:
* **OFF:** use the counts as they are.
* **affine (V2-like):** per person, `600 * (x - rest) / (ref - rest)` with rest / ref derived from that person's ORIGINAL
  clips (labels unused), as the project's training does. Generated samples are calibrated with the person of their source.
* **V3 ("patterns, not levels"):** the project's `v3` feature family: relations between channels (log-ratios, rank order,
  inter-channel correlations), the temporal trend, and distances to per-wearer gesture TEMPLATES, built from the same
  person's original clips. See `doc/ROBOT_CONTROL_CALIBRATION_V3_DESIGN.md` in the project repository; in the project, V3 is an
  ON / OFF selector (default OFF) and a model trained with `v3` features is only used when it is ON. Decide ON or OFF
  by the numbers in section 1: V3 is worth switching on only if it wins score (1) and the noise tests, not only
  the generated ones.
Compare OFF / affine / V3 with the SAME model and seeds. In the project's own earlier measurement (5 people, simulated
noise, not this dataset) V3 features gave 90.4 % clean / 81.0 % noisy against 81.4 % / 67.3 % for V2 with extra trees +
random forest; that is a hypothesis to re-test here, not a result.

## 4. Robustness tests (no training on these)
Evaluate the best models on: `noise_heavy`, `hard_negatives` (REST false-trigger rate: the share of REST that comes out
as a gesture), `partial_gestures`, `temporal`, and `invalid_samples` (should not crash, should not be confident). Report the
REST false-trigger rate separately: it is the costly error for a robot.

## 5. Deliverable
One CSV of all runs, a short table of the best model per family (score (1) / (2) / (3), DC-only control, size, time per
window), and the answer to: which category / calibration / model family mattered. Only after that, pick a model for the robot;
the robot application uses the 8 real classes at 0.7 s windows, and a model must be re-checked with TEST MODEL on a real wearer.

## 6. Reproducing the dataset
`generator/` holds the code. `python generator/generate.py --workdir <new empty dir>` re-creates the generated samples
from `dataset/original` + `configs/augmentation_config.yaml` (same seed; per-draw seeds are deterministic, but a bit-identical re-creation on another machine has not been tested). The recipe lists every technique
and which were skipped (`metadata/augmentation_history.json`, "techniques").
