# Experiment overview for gesture recognition from Myo EMG (user's specification, condensed, nothing dropped)

GOAL: compare ways of processing the 8-channel EMG signal, its representation, classification and generalisation, under the
same conditions and with a correct data split.

## Rules
1. Build a reliable baseline first.
2. Split train/validation/test by original recordings, sessions or participants. Overlapping windows from one recording must never land in different splits.
3. Never tune on the test set.
4. For every experiment log: seed, preprocessing, parameters, training time, VRAM/RAM use, metrics.
5. Compare accuracy, macro-F1, precision, recall, confusion matrix, per-gesture performance.
6. Beware overfitting and leakage with small data.
7. Transformations / augmentation must keep the label correct.
8. Fit every transformation that estimates statistics (e.g. normalisation) on the training data only.

## 1. Signal as image
A STFT spectrogram + 2D CNN; B CWT scalogram + 2D CNN; C GAF (Gramian Angular Field) + 2D CNN; D Recurrence Plot + 2D CNN;
E MTF (Markov Transition Field) + 2D CNN; F PSD (as classifier input or extra features); G wavelet decomposition (features of the
levels); H signal envelope; I channel correlation matrix (extra branch of a multi-branch model).
First comparison: raw EMG, STFT, CWT, GAF. With 8 channels test each channel separately AND multichannel inputs.

## 2. Network architectures
A 1D CNN (basic benchmark); B 2D CNN (on STFT/CWT/GAF/RP/MTF); C CNN+LSTM; D CNN+GRU; E CNN+BiLSTM (offline; consider latency online);
F ResNet (e.g. ResNet18); G EfficientNet (e.g. B0) for 2D representations; H TCN; I Transformer / time-series Transformer;
J CNN+Attention; K Multi-Branch CNN (raw + STFT + CWT, feature fusion); L CNN+Transformer; M CNN+GRU+Attention.

## 3. Preprocessing / filtering
A raw (reference); B band-pass; C notch (only if mains interference is present); D wavelet denoising; E z-score; F min-max;
G per-channel normalisation; H RMS; I MAV; J rectification + low-pass (envelope); K compare filtered vs unfiltered.
NOTE: filter cutoffs must match the real sampling rate and the device. Do not use universal settings without checking.
(In this dataset: 50 Hz sampling of the Myo's on-device filtered/rectified envelope, so Nyquist is 25 Hz: a 50 Hz notch and a
20-450 Hz band-pass are impossible; skip with a written reason, do not clamp.)

## 4. Classic features and machine learning
Time: MAV, RMS, VAR, WL, ZC, SSC, IEMG, Willison amplitude. Frequency: mean frequency, median frequency, spectral power, PSD, band features.
Classifiers: SVM (RBF), Random Forest, XGBoost, LightGBM, KNN, LDA. Experiment: EMG -> features -> SVM/RF/XGBoost; compare with 1D CNN on the same split.

## 5. Windows and segmentation
Window lengths: 100, 150, 200, 250, 300 ms and longer where the clips allow. Overlap: none, 25 %, 50 %, 75 %.
Track: accuracy, prediction stability, recognition latency, number of samples, leakage risk with overlapping windows.
(At 50 Hz 100 ms = 5 samples: report it, it may be too short for some representations; say so in the results.)

## 6. Attention and channel selection
A attention over time; B channel attention; C SE-Net; D channel ablation (subsets of channels); E channel correlation analysis.

## 7. Advanced learning
A self-supervised pretraining; B contrastive learning; C domain adaptation (other user/session/device); D transfer learning (from another suitable EMG dataset, only if one is approved);
E knowledge distillation; F ensemble; G metric learning.

## 8. Augmentation (alone and combined)
amplitude scaling; realistic noise; time shift; small time stretch/compress; time warping; random masking of short segments; channel masking/dropout;
baseline shift; mixup if suitable; CutMix-like mixing only if the label stays meaningful; generative methods only after the simple ones.
Augmentation must not create physiologically nonsensical signals nor change the meaning of the gesture without changing the label.

## 9. Generalisation and robustness
A subject-independent; B session-independent; C cross-dataset (only after hardware, laterality, gestures and protocol are verified);
D noise robustness; E channel-dropout robustness; F amplitude / band-placement robustness; G calibration: how much new user data is needed to adapt.

## 10. Order
PHASE 1 baseline: 1D CNN on raw; SVM on classic features; RF or XGBoost on the same features.
PHASE 2 preprocessing: raw vs filtered; normalisations; window length and overlap.
PHASE 3 image representations: STFT, CWT, GAF, RP, MTF (+ 2D CNN).
PHASE 4 architectures: CNN+LSTM, CNN+GRU, TCN, CNN+Attention, ResNet18 or EfficientNet-B0 on the images.
PHASE 5 combined: Multi-Branch (raw+STFT), (raw+STFT+CWT), CNN+Transformer, ensemble of the best separate models.
PHASE 6 advanced and robustness: contrastive, self-supervised, domain adaptation, channel dropout and noise robustness, subject- and session-independent testing.

## 11. Measure in every experiment
accuracy, macro-F1, precision and recall per gesture, confusion matrix, number of parameters, training time, inference time per sample,
peak VRAM, system RAM, stability over several seeds, performance on separate participants or sessions, size of the saved model.

## 12. Limited hardware (the original note was for 3 GB VRAM / 16 GB RAM; the big computer is unknown)
Start with small experiments: 1D CNN; SVM/RF on features; STFT + small 2D CNN; CWT + small 2D CNN; CNN+GRU with few units; TCN with fewer channels/filters.
Smaller batch sizes, moderate image sizes, checkpoints, VRAM measurement. Transformer, large image nets and big multi-branch models later.
The code must adapt to the available VRAM (auto batch size / flags) and must resume after an interruption.

## Final recommendation
Build a quality baseline, then change one main thing at a time. Highest initial priority: 1D CNN on raw; SVM on MAV/RMS/WL/ZC/SSC;
preprocessing + normalisation variants; STFT + 2D CNN; CWT + 2D CNN; CNN+GRU or CNN+LSTM; TCN; channel attention; Multi-Branch CNN;
subject-independent testing and domain adaptation. The goal is not the highest accuracy on a random split but a model that recognises
gestures on new recordings and under realistic changes of conditions.
