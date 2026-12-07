"""Experiment framework for the generated 1M-sample Myo EMG gesture dataset.

Run from the dataset package root (the folder that contains `metadata/`, `dataset/`, `experiments/`):

    python -m experiments.check_env
    python -m experiments.run --list
    python -m experiments.run --phase 1 --subset 3000 --device auto
    python -m experiments.report

Needs only the dataset package (no project repo code). See README_EXPERIMENTS.md.
"""
__version__ = "1.0"

CLASSES = ["DOWN", "FIST", "OPEN", "REST", "THUMB_UP", "UP", "WAVE_LEFT", "WAVE_RIGHT"]
N_CLASSES = 8
N_CHANNELS = 8
FS = 50.0  # Hz, the dataset is resampled to 50 Hz (Myo on-device filtered/rectified envelope)
REST_INDEX = CLASSES.index("REST")
