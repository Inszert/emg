# NN comparison: `ROB_CONTROL_V6V3IN` (new) vs `ROB_CONTROL_V4W2-nn-gru` (old)

Generated 2026-12-08 00:18:43 by `tools/test_v5calibv3.py`, CPU, read-only. Run time 24 s.

## 1. Sanity

| | new | old |
|---|---|---|
| id | ROB_CONTROL_V6V3IN | ROB_CONTROL_V4W2-nn-gru |
| kind / hidden | gru_v3 / 32 | gru / 32 |
| labels equal | yes (DOWN, FIST, OPEN, REST, THUMB_UP, UP, WAVE_LEFT, WAVE_RIGHT) | |
| window (samples / s) | 42 / 0.7 | 42 / 0.7 |
| parameters | 5881 | 4585 |
| file size (model.pt) | 30277 B | 24333 B |
| calibration mode in checkpoint | affine | affine |
| created | 2026-12-08T00:18:01.866 | 2026-12-07T14:19:19.047 |
| trained on | Dano, Betka, Bruno, Miso | Dano, Betka, Bruno, Miso |
| CPU latency / window (median of 200, 2 threads) | 2.15 ms | 1.78 ms |
| extra checkpoint keys | eps, input, n_templates, template_labels | none |
| `calibration_v3` block present | no | no |
| net input | v3_templates | window |

A model here reads V3 templates (`input: v3_templates`): it is fed exactly what the live worker feeds it, `emg_app.features.nn_v3_input` over the calibrated window and the templates of the window's person (derived from that person's own recordings, k = 3 per gesture; people with templates: Barbora, Betka, Bruno, Dano, Miso). Those templates come from the same recordings that are scored below, so the V3-input net's in-sample numbers are even more optimistic than the plain net's; compare it with the plain net only through section 3 (perturbations) and 2b, and judge it live (TEST MODEL on a fresh V3 calibration).

Windows: 4443 used of 4443 available (42 samples at 60 Hz, step 10); recordings with labels unknown to the model were skipped: none. No dedup is applied (the trainers dedupe).

## 2. Agreement and IN-SAMPLE accuracy

**IMPORTANT: both models were trained on ALL these recordings, so every number in this section is IN-SAMPLE and optimistic. It is NOT a generalisation estimate.** People that are not in a model's training set (see 'trained on' above) are the only partly out-of-sample rows, and the calibration of those people is derived from their own recordings.

Agreement of argmax between new and old: 89.4%; mean absolute probability difference: 0.0352.

| metric | new | old | diff (new-old) |
|---|---|---|---|
| accuracy (argmax) | 92.7% | 90.9% | +1.76 pt |
| macro-F1 | 92.9% | 91.1% | +1.72 pt |
| accuracy, robot rule (conf<0.5 -> REST) | 92.5% | 89.1% | +3.38 pt |
| REST false-trigger rate | 2.6% | 8.3% | -5.63 pt |

Per person (accuracy / macro-F1, windows):

| person | in training (new/old) | windows | new acc | old acc | new F1 | old F1 |
|---|---|---|---|---|---|---|
| Barbora | NO/NO | 507 | 57.8% | 59.2% | 43.3% | 41.2% |
| Betka | yes/yes | 516 | 96.3% | 95.7% | 71.0% | 80.8% |
| Bruno | yes/yes | 641 | 98.0% | 95.5% | 73.7% | 71.5% |
| Dano | yes/yes | 2224 | 99.3% | 98.4% | 99.4% | 98.3% |
| Miso | yes/yes | 555 | 88.3% | 80.0% | 88.9% | 62.6% |

Per gesture recall:

| gesture | windows | new | old | diff |
|---|---|---|---|---|
| DOWN | 450 | 98.7% | 99.3% | -0.67 pt |
| FIST | 632 | 79.6% | 83.9% | -4.27 pt |
| OPEN | 713 | 97.1% | 89.1% | +7.99 pt |
| REST | 533 | 88.4% | 83.7% | +4.69 pt |
| THUMB_UP | 478 | 90.6% | 88.9% | +1.67 pt |
| UP | 400 | 99.8% | 97.0% | +2.75 pt |
| WAVE_LEFT | 548 | 97.3% | 97.3% | +0.00 pt |
| WAVE_RIGHT | 689 | 93.2% | 92.2% | +1.02 pt |

### 2b. Does the V3-input net really read the templates? (IN-SAMPLE)

The same windows, the same net, only the templates handed to it change. A net that ignores the templates would not move; a large drop for the wrong templates shows it relies on them (and therefore on the wearer's V3 calibration being right).

| model | templates given | accuracy | macro-F1 |
|---|---|---|---|
| ROB_CONTROL_V6V3IN | own templates (as live) | 92.7% | 92.9% |
| ROB_CONTROL_V6V3IN | gesture order rolled by one (wrong template for every gesture) | 22.4% | 24.1% |
| ROB_CONTROL_V6V3IN | another person's templates | 81.9% | 78.9% |

## 3. Noise robustness (SIMULATED, not real arm movement)

Perturbations are added to the calibrated windows (the calibrated scale is close to device counts, target 600.0), on a random subset of 4443 windows; the same perturbed input is given to both models; 3 repetitions with fixed seeds, mean +- std. (a) arm swing: bursts at 0.5-2.5 Hz, 20-150 counts, 40-150 ms, per-channel gain 0.5-1; (b) gain x0.6 / x1.6; (c) one random dead channel per window; (d) additive Gaussian noise sd 15 counts (floored at 0). REST false trigger = true-REST windows predicted as a gesture with confidence >= 0.5; below that counts as REST. These are in-sample windows, so the clean row is optimistic too.

| perturbation | acc new | acc old | REST false-trig new | REST false-trig old | robot-rule acc new | robot-rule acc old |
|---|---|---|---|---|---|---|
| clean | 92.7 +- 0.0% | 90.9 +- 0.0% | 2.6 +- 0.0% | 8.3 +- 0.0% | 92.5 +- 0.0% | 89.1 +- 0.0% |
| arm_swing_bursts | 92.0 +- 0.1% | 89.3 +- 0.1% | 3.1 +- 0.2% | 16.4 +- 0.9% | 92.4 +- 0.0% | 86.7 +- 0.4% |
| gain_x0.6 | 91.1 +- 0.0% | 89.3 +- 0.0% | 2.4 +- 0.0% | 2.4 +- 0.0% | 90.1 +- 0.0% | 85.9 +- 0.0% |
| gain_x1.6 | 90.6 +- 0.0% | 81.9 +- 0.0% | 4.1 +- 0.0% | 18.4 +- 0.0% | 91.0 +- 0.0% | 78.8 +- 0.0% |
| dead_channel | 46.4 +- 0.8% | 40.3 +- 0.4% | 7.2 +- 0.4% | 9.0 +- 1.1% | 40.4 +- 0.7% | 37.2 +- 0.5% |
| add_noise | 92.5 +- 0.1% | 90.0 +- 0.2% | 1.7 +- 0.5% | 6.9 +- 0.2% | 91.7 +- 0.1% | 88.3 +- 0.1% |

## 4. Verdict (generated from the numbers above only)

Rule: 'equal' when |difference| is within the larger seed std of the two models (or 0.5 pt for in-sample metrics without seeds); otherwise better/worse by the direction of the metric.

| metric | verdict | diff (new-old) | seed spread (std) |
|---|---|---|---|
| in-sample accuracy | new better | +1.76 pt | n/a (single fit) |
| in-sample macro-F1 | new better | +1.72 pt | n/a (single fit) |
| in-sample REST false trigger | new better | -5.63 pt | n/a (single fit) |
| clean: accuracy (SIMULATED) | new better | +1.76 pt | 0.00 pt |
| clean: REST false trigger (SIMULATED) | new better | -5.63 pt | 0.00 pt |
| arm_swing_bursts: accuracy (SIMULATED) | new better | +2.72 pt | 0.11 pt |
| arm_swing_bursts: REST false trigger (SIMULATED) | new better | -13.38 pt | 0.94 pt |
| gain_x0.6: accuracy (SIMULATED) | new better | +1.78 pt | 0.00 pt |
| gain_x0.6: REST false trigger (SIMULATED) | equal | +0.00 pt | 0.00 pt |
| gain_x1.6: accuracy (SIMULATED) | new better | +8.62 pt | 0.00 pt |
| gain_x1.6: REST false trigger (SIMULATED) | new better | -14.26 pt | 0.00 pt |
| dead_channel: accuracy (SIMULATED) | new better | +6.14 pt | 0.77 pt |
| dead_channel: REST false trigger (SIMULATED) | new better | -1.81 pt | 1.06 pt |
| add_noise: accuracy (SIMULATED) | new better | +2.54 pt | 0.16 pt |
| add_noise: REST false trigger (SIMULATED) | new better | -5.25 pt | 0.46 pt |

### What this test cannot show

- Real arm movement: the arm-swing bursts are a synthetic add-on, not real motion artefacts, electrode shift or sweat.
- The real robot: no latency of the control loop, no smoothing/stability logic (STABLE_PREDICTIONS, CONFIRM_S), no real-time behaviour; only the single-window MIN_CONFIDENCE rule.
- New people: all recordings were seen in training by both models (except people explicitly marked NO above), so nothing here measures generalisation to a new wearer or a new sitting.
- A real calibration sweep: calibrations are DERIVED from recordings (labels unused), not the live ones used on the robot, and no V3 templates are applied to the net.
- Differences in the clean in-sample rows reflect fit to the training data, not usefulness.

![robustness](v6v3in_test.png)
