# NN comparison: `ROB_CONTROL_V5CALIBV3` (new) vs `ROB_CONTROL_V4W2-nn-gru` (old)

Generated 2026-12-07 17:22:25 by `tools/test_v5calibv3.py`, CPU, read-only. Run time 11 s.

## 1. Sanity

| | new | old |
|---|---|---|
| id | ROB_CONTROL_V5CALIBV3 | ROB_CONTROL_V4W2-nn-gru |
| kind / hidden | gru / 32 | gru / 32 |
| labels equal | yes (DOWN, FIST, OPEN, REST, THUMB_UP, UP, WAVE_LEFT, WAVE_RIGHT) | |
| window (samples / s) | 42 / 0.7 | 42 / 0.7 |
| parameters | 4585 | 4585 |
| file size (model.pt) | 24397 B | 24333 B |
| calibration mode in checkpoint | affine | affine |
| created | 2026-12-07T17:21:43.024 | 2026-12-07T14:19:19.047 |
| trained on | Dano, Betka, Bruno, Miso | Dano, Betka, Bruno, Miso |
| CPU latency / window (median of 200, 2 threads) | 1.82 ms | 1.78 ms |
| extra checkpoint keys | none | none |
| `calibration_v3` block present | no | no |

Windows: 4443 used of 4443 available (42 samples at 60 Hz, step 10); recordings with labels unknown to the model were skipped: none. No dedup is applied (the trainers dedupe).

## 2. Agreement and IN-SAMPLE accuracy

**IMPORTANT: both models were trained on ALL these recordings, so every number in this section is IN-SAMPLE and optimistic. It is NOT a generalisation estimate.** People that are not in a model's training set (see 'trained on' above) are the only partly out-of-sample rows, and the calibration of those people is derived from their own recordings.

Agreement of argmax between new and old: 87.8%; mean absolute probability difference: 0.0309.

| metric | new | old | diff (new-old) |
|---|---|---|---|
| accuracy (argmax) | 87.3% | 90.9% | -3.65 pt |
| macro-F1 | 87.3% | 91.1% | -3.80 pt |
| accuracy, robot rule (conf<0.5 -> REST) | 85.1% | 89.1% | -4.03 pt |
| REST false-trigger rate | 15.8% | 8.3% | +7.50 pt |

Per person (accuracy / macro-F1, windows):

| person | in training (new/old) | windows | new acc | old acc | new F1 | old F1 |
|---|---|---|---|---|---|---|
| Barbora | NO/NO | 507 | 56.8% | 59.2% | 41.1% | 41.2% |
| Betka | yes/yes | 516 | 92.8% | 95.7% | 67.2% | 80.8% |
| Bruno | yes/yes | 641 | 95.8% | 95.5% | 72.0% | 71.5% |
| Dano | yes/yes | 2224 | 98.1% | 98.4% | 98.1% | 98.3% |
| Miso | yes/yes | 555 | 56.8% | 80.0% | 45.8% | 62.6% |

Per gesture recall:

| gesture | windows | new | old | diff |
|---|---|---|---|---|
| DOWN | 450 | 98.9% | 99.3% | -0.44 pt |
| FIST | 632 | 83.5% | 83.9% | -0.32 pt |
| OPEN | 713 | 80.1% | 89.1% | -8.98 pt |
| REST | 533 | 77.7% | 83.7% | -6.00 pt |
| THUMB_UP | 478 | 86.6% | 88.9% | -2.30 pt |
| UP | 400 | 98.8% | 97.0% | +1.75 pt |
| WAVE_LEFT | 548 | 94.9% | 97.3% | -2.37 pt |
| WAVE_RIGHT | 689 | 85.6% | 92.2% | -6.53 pt |

## 3. Noise robustness (SIMULATED, not real arm movement)

Perturbations are added to the calibrated windows (the calibrated scale is close to device counts, target 600.0), on a random subset of 4443 windows; the same perturbed input is given to both models; 3 repetitions with fixed seeds, mean +- std. (a) arm swing: bursts at 0.5-2.5 Hz, 20-150 counts, 40-150 ms, per-channel gain 0.5-1; (b) gain x0.6 / x1.6; (c) one random dead channel per window; (d) additive Gaussian noise sd 15 counts (floored at 0). REST false trigger = true-REST windows predicted as a gesture with confidence >= 0.5; below that counts as REST. These are in-sample windows, so the clean row is optimistic too.

| perturbation | acc new | acc old | REST false-trig new | REST false-trig old | robot-rule acc new | robot-rule acc old |
|---|---|---|---|---|---|---|
| clean | 87.3 +- 0.0% | 90.9 +- 0.0% | 15.8 +- 0.0% | 8.3 +- 0.0% | 85.1 +- 0.0% | 89.1 +- 0.0% |
| arm_swing_bursts | 87.5 +- 0.1% | 89.3 +- 0.1% | 15.7 +- 0.2% | 16.4 +- 0.9% | 85.2 +- 0.0% | 86.7 +- 0.4% |
| gain_x0.6 | 82.4 +- 0.0% | 89.3 +- 0.0% | 12.9 +- 0.0% | 2.4 +- 0.0% | 80.0 +- 0.0% | 85.9 +- 0.0% |
| gain_x1.6 | 84.2 +- 0.0% | 81.9 +- 0.0% | 18.8 +- 0.0% | 18.4 +- 0.0% | 81.6 +- 0.0% | 78.8 +- 0.0% |
| dead_channel | 43.2 +- 0.5% | 40.3 +- 0.4% | 11.6 +- 0.7% | 9.0 +- 1.1% | 37.9 +- 0.4% | 37.2 +- 0.5% |
| add_noise | 85.7 +- 0.1% | 90.0 +- 0.2% | 15.4 +- 0.3% | 6.9 +- 0.2% | 83.4 +- 0.1% | 88.3 +- 0.1% |

## 4. Verdict (generated from the numbers above only)

Rule: 'equal' when |difference| is within the larger seed std of the two models (or 0.5 pt for in-sample metrics without seeds); otherwise better/worse by the direction of the metric.

| metric | verdict | diff (new-old) | seed spread (std) |
|---|---|---|---|
| in-sample accuracy | new worse | -3.65 pt | n/a (single fit) |
| in-sample macro-F1 | new worse | -3.80 pt | n/a (single fit) |
| in-sample REST false trigger | new worse | +7.50 pt | n/a (single fit) |
| clean: accuracy (SIMULATED) | new worse | -3.65 pt | 0.00 pt |
| clean: REST false trigger (SIMULATED) | new worse | +7.50 pt | 0.00 pt |
| arm_swing_bursts: accuracy (SIMULATED) | new worse | -1.83 pt | 0.11 pt |
| arm_swing_bursts: REST false trigger (SIMULATED) | equal | -0.75 pt | 0.94 pt |
| gain_x0.6: accuracy (SIMULATED) | new worse | -6.89 pt | 0.00 pt |
| gain_x0.6: REST false trigger (SIMULATED) | new worse | +10.51 pt | 0.00 pt |
| gain_x1.6: accuracy (SIMULATED) | new better | +2.25 pt | 0.00 pt |
| gain_x1.6: REST false trigger (SIMULATED) | equal | +0.38 pt | 0.00 pt |
| dead_channel: accuracy (SIMULATED) | new better | +2.87 pt | 0.50 pt |
| dead_channel: REST false trigger (SIMULATED) | new worse | +2.63 pt | 1.06 pt |
| add_noise: accuracy (SIMULATED) | new worse | -4.31 pt | 0.16 pt |
| add_noise: REST false trigger (SIMULATED) | new worse | +8.44 pt | 0.31 pt |

### What this test cannot show

- Real arm movement: the arm-swing bursts are a synthetic add-on, not real motion artefacts, electrode shift or sweat.
- The real robot: no latency of the control loop, no smoothing/stability logic (STABLE_PREDICTIONS, CONFIRM_S), no real-time behaviour; only the single-window MIN_CONFIDENCE rule.
- New people: all recordings were seen in training by both models (except people explicitly marked NO above), so nothing here measures generalisation to a new wearer or a new sitting.
- A real calibration sweep: calibrations are DERIVED from recordings (labels unused), not the live ones used on the robot, and no V3 templates are applied to the net.
- Differences in the clean in-sample rows reflect fit to the training data, not usefulness.

![robustness](v5calibv3_test.png)
