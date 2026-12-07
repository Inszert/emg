# Dataset report

Generated 2026-12-07. **No model was trained or evaluated to produce or check this dataset.**

## What it is

1 000 369 samples: **369 real clips** (5 people, Myo armband, 50 Hz filtered envelope, 8 channels) and
**1 000 000 generated variants** of them, in 15 categories. Eight classes: DOWN, FIST, OPEN, REST, THUMB_UP, UP,
WAVE_LEFT, WAVE_RIGHT. The 369 clips are the recordings the project's own training uses (folders beginning with `_`,
takes and quarantined files are excluded, as in the project's discovery).

| category | samples | what it contains |
|---|---|---|
| conservative | 140 000 | small, realistic changes (gain, shift, light noise, time stretch) |
| aggressive | 130 000 | strong changes, several transformations stacked |
| noise_heavy | 130 000 | strong noise, arm-swing like low-frequency swings, bursts, drift, quantisation |
| hybrid_gestures | 100 000 | two or three real clips spliced / blended in time (soft labels) |
| temporal | 90 000 | time warping, jitter, dropped / duplicated frames, pauses, delay |
| gesture_morphing | 80 000 | morphs between two gestures along linear and non-linear curves (soft labels) |
| counterfactual | 70 000 | ONE characteristic changed (speed, amplitude, timing, position, one channel) |
| hard_negatives | 60 000 | partial, incomplete, weak gestures and confusable pairs |
| style_transfer | 50 000 | movement style of a donor clip of the same class |
| partial_gestures | 40 000 | gesture cut off or weak |
| experimental_combinations, multi_source, trajectory_experiments | 30 000 each | stacked ideas, mixes across people, trajectory deformations |
| ambiguous | 10 000 | time reversal / mirrored channels: label validity not established |
| invalid_samples | 10 000 | intentionally corrupted (saturation, dead channels, spikes): for robustness tests only |
| original | 369 | the real clips, unchanged |

Exact counts per split, label, validity and realism are in `metadata/dataset_statistics.json`. Summary:
valid 939 250, ambiguous 41 119, unverified 10 000, invalid 10 000; single-label 726 933, hybrid 141 524, multi
90 793, ambiguous 41 119; 934 437 samples are marked `use_for_supervised`. Length 20 to 600 frames, median 151.
80 different transformation operations occur, in 36 037 different combinations; 164 different multi-gesture label
combinations.

## Splits and leakage

Splits are made on the source level before anything is generated (all clips cut from one recording take form one
group, a group lives in exactly one split, a generated sample only combines sources of one person and one split).
Cross-person mixes and invalid samples are `excluded` (14 813). `scripts/verify_integrity.py` checks this and passed on
the package and on a fresh extraction of the archives (21 to 22 of 22 checks).

| scheme | train | validation | test |
|---|---|---|---|
| default (source groups, all people in all splits) | 679 104 | 161 532 | 144 920 |
| person_holdout (whole people held out) | 768 657 | 109 096 | 107 803 |

## Quality control, measured

* 1 245 686 candidates were drawn; **245 686 were rejected**: 167 387 as trivial variants (too close to the source),
  50 815 as near duplicates of another generated sample, 27 097 because no valid source combination existed, and a few
  hundred as too short, flat or too empty.
* Relative distance of a variant to its source (median): conservative 0.16, noise_heavy 0.17, temporal 0.21,
  trajectory 0.29, style 0.29, counterfactual 0.31, partial 0.37, hard negatives 0.56, experimental 0.45, aggressive
  0.51, ambiguous 0.86.
* Diversity (20 000 sampled valid samples, shape signature): the median distance of a generated sample to its nearest
  OTHER generated sample is 3.07, among the real clips 3.36, so the generated set is about as spread out as the real
  one. 1.0 % of generated samples have another generated sample closer than 0.3, 3.3 % closer than 0.6, 10.8 % closer
  than 1.0. The tail of near-neighbours is real: conservative variants are by construction close to their source.
* Each of the 369 sources has 1 740 to 2 475 single-source variants (median 1 933). The variety is limited by the
  number of real clips: **many samples are variants of the same few hundred recordings**.
* `validate_dataset.py` result: see `validation_report.json` in the package root.

## What to be careful about

1. **Quantity is not independence.** The effective number of independent observations is closer to the 369 clips
   than to one million. Never quote a score on generated test data as evidence of generalisation.
2. **Honest numbers:** use `person_holdout` and report the `original` category of the test split separately
   (`categories=["original"]`).
3. **UP and DOWN come from one person (Dano).** They cannot be validated across people; they are absent from the
   `person_holdout` validation and test splits.
4. **Class balance is not even** (REST 162 k, WAVE_RIGHT 161 k against WAVE_LEFT 92 k): use class weights or sample
   balanced.
5. **Soft labels:** hybrids and morphs carry mixing weights. Heuristic weights (partial / weak gestures) are flagged
   with `weights_heuristic`. They are a model of the data, not ground truth.
6. **`ambiguous`, `unverified`, `invalid` samples are off by default** (`validity=("valid",)`). Reversed time or mirrored
   channels are not known to be real gestures.
7. **Amplitude:** the data are device counts, not calibrated per person. A model that mostly reads per-channel levels
   (the project's earlier models do: see `CLAUDE.md` section 8f / 8k) will mostly learn what the generator did to the
   levels. Use the DC-only control (8 channel means) as the baseline, as the project does.
8. Missing values are NaN in 30 336 samples (loader fills 0 by default).

## What was NOT done

No model was trained, scored or used to filter anything. There was no check against real noisy EMG, because none has
been recorded: how realistic the noise categories are for real arm movement is not measured.
