# Experiments: how to run them on the big computer

This folder is a Python package (`experiments/`) that sits in the root of the dataset package (next to `metadata/`, `dataset/`,
`splits/`, `loader/`). It implements the experiment spec in `EXPERIMENT_SPEC.md` and the honesty rules in `TRAINING_PLAN.md`.
**Nothing here has been run at scale. Expected runtimes are UNKNOWN** (they depend on the GPU, the CPU and `--subset`); use the
tools below to find out before committing hours.

## 1. Install (once)
```
python -m venv .venv && .venv\Scripts\activate          (Linux: source .venv/bin/activate)
python -m pip install numpy pandas pyarrow pyyaml scipy matplotlib scikit-learn psutil
python -m pip install torch --index-url https://download.pytorch.org/whl/cu128     # EXAMPLE: pick the build for YOUR GPU/driver
python -m pip install xgboost lightgbm                  # optional: without them those runs are skipped with a message
python -m pip install torchvision                       # optional: used for size=large ResNet18 / EfficientNet-B0
python -m experiments.check_env                         # must print RESULT: PASS
```
`check_env` shows versions, the GPU and its free VRAM, RAM, disk, finds the dataset and runs a forward/backward pass on the device.
Extract every `part_*.zip` into one folder first and check `python scripts/verify_integrity.py` (see `TRAINING_PLAN.md`).
All commands run from the **package root**.

## 2. Quick smoke test (minutes, use a SEPARATE results folder)
```
python -m experiments.tests.test_experiments            # 26 checks on a synthetic mini dataset, CPU, ~1 min
python -m experiments.run --phase 1 --subset 3000 --epochs 2 --seeds 0 --out smoke_results --device auto
python -m experiments.report --out smoke_results
```
`--subset N` = at most N training samples (validation N/4, test sets N): a smoke run, not a result. Smoke runs have their own run ids
(the subset is part of the id), but keep them in their own `--out` folder so they do not mix into the real report.

## 3. The plan: 6 phases (plan.yaml)
```
python -m experiments.run --list                 phases and run counts (x seeds x 2 scheme twins)
python -m experiments.run --phase 2 --dry-run    exactly what would run, done / todo
```
| phase | spec section | content |
|---|---|---|
| 1 | baseline | 1D CNN on raw; SVM, RF, ExtraTrees, XGBoost, LightGBM, kNN, LDA on classic features; DC-only model |
| 2 | preprocessing | raw vs band-pass / notch (skipped) / wavelet denoise / envelope / RMS / MAV / low-pass; norm none / z-score / min-max / per-channel / per-person; window 100-1000 ms; overlap 0-75 % |
| 3 | image representations | STFT, CWT, GASF, GADF, RP, MTF, correlation, PSD, wavelet features; each pod alone vs all 8; image size |
| 4 | architectures | CNN+LSTM / GRU / BiLSTM, TCN, CNN+attention, Transformer, SE-CNN, channel attention, 2D CNN, ResNet18, EfficientNet-B0; size presets |
| 5 | combined | multi-branch (raw+STFT, raw+STFT+CWT, raw+STFT+corr), CNN+Transformer, CNN+GRU+attention, ensemble of the best (stored probabilities) |
| 6 | advanced + robustness | self-supervised (masked, SimCLR), contrastive, metric learning, domain adaptation (per-person norm, DANN), distillation, augmentation one by one and combined, calibration OFF / affine / v3, value of each generated category, soft vs hard labels, session-independent (group hold-out), robustness (noise, dead pods, gain, rotation, REST false-triggers, invalid samples), calibration-data curve |

One-factor-at-a-time: every `ofat` block changes exactly one key against the phase base. Edit `plan.yaml` to add values, change the
baseline or add a grid. Every run is repeated for the seeds in `plan.yaml` (default 0, 1, 2).

## 4. Full run
```
python -m experiments.run --phase 1 --budget-minutes 120
python -m experiments.run --phase 2 3 --budget-minutes 480
python -m experiments.run --phase 4 5 6
python -m experiments.run --only cnn1d_raw --seeds 0          one setup (run id prefix, name or label)
python -m experiments.report --out experiment_results --root .
```
Useful flags: `--device auto|cuda|cpu` (`cuda` FAILS LOUDLY if no CUDA; `auto` falls back to CPU and says so in the banner),
`--size small|medium|large|auto` (auto picks from total VRAM), `--max-train N`, `--epochs N`, `--schemes holdout|default|both`,
`--seeds 0,1,2`, `--retry-failed`, `--no-save-models`, `--cache <dir>` (cache loaded sample sets), `--max-run-minutes M`.

* **Time budget.** `--budget-minutes M` stops *starting* runs after M minutes (and stops epochs of a running neural run shortly after).
  Runs are ordered seed-major, so a short budget gives complete seed-0 coverage first. Time one run (`--only ... --seeds 0`, then read
  `train_seconds` in `results.jsonl` or the log) and multiply by the dry-run count before a big launch.
* **Resume.** Each finished run appends one line to `experiment_results/results.jsonl` (ok, skipped with reason, or failed with
  traceback). Re-running the same command skips finished ids. A neural run killed mid-training resumes from its last epoch
  (`runs/<id>/partial.pt`). A half-written last line after a power cut is ignored. `--retry-failed` repeats failed runs.
* **Memory.** Batch size is probed on the GPU and halved on out-of-memory (also during training). Samples are held as float16
  (~2.4 kB each); a 600k-sample training set needs about 1.5 GB RAM. Windows are cut on the fly, never stored.
  If RAM is short use `--max-train 200000`.
* Outputs: `results.jsonl`, `runs/<id>/model.pt|joblib`, `probs/<id>_<set>.npz` (per-sample probabilities, used by ensembles),
  `dc_control/`, `run.log`, `report/index.html`.

## 5. The honesty rules the code enforces (read before reading any score)
1. **Splits by source group / person, windows inside samples.** `data.prepare()` raises `AssertionError` if one source group (or, under
   person_holdout, one person) is on both sides of a split. Windows never leave their sample.
2. **Three test sets in every run, and why there are two "twins".** T1 = real clips of unseen people (person_holdout test, category
   original: *the honest number*), T2 = generated samples of unseen people, T3 = same people, unseen source groups (default test).
   T1/T2 are only valid for a model trained on the `person_holdout` scheme and T3 only for one trained on `default` (a model trained on
   one scheme has seen the other scheme's test groups). So every setup runs as two twin runs (`--schemes both`, doubling the cost; use
   `--schemes holdout` to skip T3) and the report joins them. T3o = originals of the default test.
3. **Selection on validation only** (best epoch, leaderboard order, "best by validation" for ensembles / teachers). Test sets are
   evaluated once, after training; robustness / smoothing results are computed afterwards and never used for choices.
4. **DC-only control** (ExtraTrees on the 8 channel means, same windows and data) is stored with every run and shown in the leaderboard.
   If it is within a few points of the full model, the model reads amplitude levels, not gestures.
5. **Normalisation statistics are fitted on the training frames only** and stored in the checkpoint. `norm: person` is a per-person
   z-score from that person's *unlabelled* signal (domain adaptation; a held-out person's own signal is used, like calibration).
   `calibration: affine` uses the person's original clips, labels unused (a new wearer who calibrates first, not zero-shot).
6. **Filters that are impossible at 50 Hz are skipped with a written reason, never clamped** (notch 50 Hz; band-pass above 25 Hz).
   The skip reason is stored in the run record and listed in the report.
7. Augmentation is label preserving (gain, noise, shift, stretch, warp, short mask, one dead pod, baseline offset); mixup mixes the
   soft labels with the signals. The dataset's own generated categories are controlled by `train_categories`.
8. Generated test data measure how well a model undoes the generator. If T2 is far above T1 the report says so.
9. UP and DOWN exist for one person only: absent from person_holdout validation/test; macro-F1 is over classes present in the truth.
10. `calibration: v3` is skipped unless you pass `--calibration-v3-module file.py` with `fit(originals)` and
    `obj.transform(x, person)` (the V3 code lives in the project repository and is not part of this package).

## 6. Smoothing over the model output (`smoothing.py`)
The model scores one window; a sample is a sequence of windows. For every run and every test set the report stores, over the windows of
each sample in time order: **raw**, **vote3 / vote5 / vote9** (causal mean of the last N windows), **hmm_forward** (sticky HMM, causal,
usable live) and **hmm_viterbi** (offline). Metrics per method: window-sequence accuracy and macro-F1, prediction changes per second,
windows (and ms) to the first correct answer, REST false-trigger rate. Settings per run (plan.yaml keys): `hmm_stay` (self-transition
probability, default 0.9), `hmm_floor`, `hmm_conf` (windows below this top probability are ignored), `hmm_trans` (full matrix),
`vote_n`, `smooth_max_samples` (cap for the python HMM loop, default 20000 samples per test set).
Windows per sample at evaluation are capped by `eval_max_windows` (default 24, evenly spaced); raise it for the overlap study.

## 7. Reading the report (`report/index.html`, double-click)
Leaderboard (sortable; sorted by validation F1; columns T1/T2/T3, DC-only, `raw / vote5 / HMM`, cost), per-phase bars with seed error
bars, honest-vs-generated gap, smoothing table and difference plot, confusion matrices and per-gesture scores of the best runs,
accuracy vs time / parameters / VRAM (Pareto), window x overlap heatmap with latency and stability, representation comparison,
channel importance, robustness curves, calibration-data curve, learning curves, example images of every representation per gesture
(needs `--root`), and **What mattered**, computed from the numbers: for each factor block the range of T1 accuracy against the
seed spread ("NOT distinguishable from seed noise" when range <= 2 x mean seed std). Differences below the seed spread are not differences.

## 8. Where things are
| file | content |
|---|---|
| `run.py`, `plan.yaml`, `plan.py`, `store.py` | runner, plan, expansion, results store |
| `data.py`, `windows.py` | splits, leakage guard, calibration + preprocessing of sets, windows, stability / latency |
| `preprocessing.py`, `calibration.py` | steps (with skip reasons), train-only normaliser, OFF / affine / v3 hook |
| `representations.py`, `features.py` | torch representations (GPU), classic features |
| `models.py`, `classic.py`, `trainer.py` | torch models and size presets, sklearn/XGBoost/LightGBM, training / evaluation |
| `advanced.py`, `robustness.py`, `smoothing.py` | augmentation, SSL, contrastive, DANN, distillation, ensembles; robustness suite; HMM / vote smoothing |
| `report.py`, `check_env.py`, `tests/` | report, environment check, tests + synthetic dataset generator |
