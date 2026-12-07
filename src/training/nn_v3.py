"""
The neural net that USES calibration V3 (zoo id ROB_CONTROL_V6V3IN): fitting and saving.

    python training/train_rob_control.py --v3-input --nn-only --dry-run        # plan, trains nothing
    python training/train_rob_control.py --v3-input --nn-only                  # the real run (GPU)

What the net sees (ONE definition, `emg_app.features.nn_v3_input`, also used by the live worker
`nn_serve.py` and by tools/test_v5calibv3.py):

    the affine calibrated window  (T x 8, log1p + the checkpoint's scaler, as every other net)
    ++ per time step, each channel's log-ratio to the channel geometric mean
    ++ the window's cosine / CLR distance / log level ratio to each of the wearer's G gesture
       templates (the numbers the V3 ML model gets), constant over time, fused after the GRU.

The wearer's templates are DATA, not weights, so they travel with every window's wearer:
training gives each window the templates of the wearer (and of the real sweep) it was calibrated
with; live, the application sends the templates of calibration.json to the worker.

LEAKAGE RULES (same as the ML V3 path, doc/ROBOT_CONTROL_CALIBRATION_V3_DESIGN.md 3.6):
templates of a training person come from k = 3 of THAT person's own recordings per gesture
(`emg_app.calibration_v2.derived_v3_templates`; labels are used only for that person's own
templates); a gesture a person never recorded is filled with the median template of the people
who did; nobody is held out here (the model is fitted once on all people, like V4W2, and has no
subject-independent score), so no held-out person's labels can reach any template.
Windows of the template-source recordings see templates that contain themselves: the same
optimism as in the ML V3 models, which is why live TEST MODEL on a fresh calibration is the
only honest number.

Nothing in this module trains by itself; the CLI is train_rob_control.py.
"""
from __future__ import annotations

import os
import time

import numpy as np

import emg_dataset_tool as T
import nn_arch
import nn_checkpoint
import train_nn as NN
import zoo_roster as ZR
from emg_app.features import nn_v3_input

KIND = "gru_v3"


def template_table(cals):
    """
    Per-window calibration dicts -> (table (K, G, C) float32, index (N,) int64, labels, eps).
    Every calibration must carry templates (a wearer nobody recorded a gesture for has none:
    refuse, naming them). Windows of one wearer / sweep share a row.
    """
    rows, key_of, index = [], {}, np.empty(len(cals), dtype=np.int64)
    labels = eps = None
    missing = set()
    for i, c in enumerate(cals):
        if not c or "templates" not in c:
            missing.add(str((c or {}).get("person_id", "?")))
            continue
        k = id(c)
        if k not in key_of:
            if labels is None:
                labels, eps = list(c["template_labels"]), float(c["eps"])
            elif list(c["template_labels"]) != labels:
                raise ValueError("calibrations disagree about the template label order")
            key_of[k] = len(rows)
            rows.append(np.asarray(c["templates"], dtype=np.float32))
        index[i] = key_of[k]
    if missing:
        raise ValueError("no V3 templates for: " + ", ".join(sorted(missing))
                         + " (nobody recorded every gesture)")
    return np.stack(rows), index, labels, eps


def make_input_fn(mean, std, table, index, eps, device):
    """The batch hook of train_one: raw augmented window -> the V3 net input."""
    import torch

    def fn(xb, idx):
        sel = idx.detach().cpu().numpy()
        out = nn_v3_input(xb.detach().cpu().numpy(), table, mean, std,
                          index=index[sel], eps=eps)
        return torch.from_numpy(out).to(device)
    return fn


def predict_chunks(model, X, table, index, mean, std, eps, device, chunk=2048):
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for a in range(0, len(X), chunk):
            xi = nn_v3_input(X[a:a + chunk], table, mean, std,
                             index=index[a:a + chunk], eps=eps)
            out.append(model(torch.from_numpy(xi).to(device)).argmax(1).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0, dtype=np.int64)


def fit_final_v3(D, device, epochs, seed=0, augment=(), hidden=None, dropout=None):
    """
    Fit on ALL windows. `D` needs X (N, T, C) calibrated, y, labels, tmpl_table (K, G, C),
    tmpl_idx (N,), eps. Returns (model, mean, std, train_accuracy).
    """
    import torch
    X, y = D["X"], D["y"]
    n_classes, win, n_ch = len(D["labels"]), X.shape[1], X.shape[2]
    table, index, eps = D["tmpl_table"], D["tmpl_idx"], float(D["eps"])
    hidden = nn_arch.HIDDEN if hidden is None else hidden
    dropout = nn_arch.DROPOUT if dropout is None else dropout
    _scale, mean, std = NN.fold_scaler(X)
    bins = np.bincount(y, minlength=n_classes).astype(float)
    weights = np.where(bins > 0, bins.sum() / (n_classes * np.maximum(bins, 1)), 1.0)
    model = nn_arch.build(KIND, n_ch, n_classes, win, hidden=hidden, dropout=dropout,
                          seed=NN.RANDOM_STATE + seed, n_templates=table.shape[1])
    augmenter = None
    if augment:
        from nn_augment import Augmenter
        augmenter = Augmenter(augment, seed=seed, device=device)
    model = NN.train_one(
        model, X, y, device, epochs, n_classes, class_weights=weights,
        seed=NN.RANDOM_STATE + seed, augmenter=augmenter, scale_stats=(mean, std),
        input_fn=make_input_fn(mean, std, table, index, eps, device))
    pred = predict_chunks(model, X, table, index, mean, std, eps, device)
    return model, mean, std, float((pred == y).mean())


def latency_ms(model, device, win, width, reps=200):
    import torch
    model.eval()
    x = torch.zeros((1, win, width), dtype=torch.float32, device=device)
    ts = []
    with torch.no_grad():
        for _ in range(20):
            model(x)
        for _ in range(reps):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(x)
            if device.type == "cuda":
                torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(ts))


def fit_nn_v3(eid, D, scores, folder, epochs, augment, device_name="cuda", root=None):
    """Fit, write `<folder>/model.pt` (+ json sidecar) and return the zoo meta (like Z.fit_nn)."""
    import torch
    from train_zoo import PROTOCOL
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was asked for but is not available (use --nn-device cpu for a smoke "
                         "test only)")
    root = root or NN.DATASET_ROOT
    model, mean, std, fit_acc = fit_final_v3(D, device, epochs, seed=0, augment=tuple(augment))
    win, n_ch = D["X"].shape[1], D["X"].shape[2]
    g = D["tmpl_table"].shape[1]
    people = sorted(set(D["persons"].tolist()))
    mode = D["calibration"]
    stats = {
        "model_name": "NN-gru_v3 (calibration V3 input)", "trainer": "train_rob_control.py --v3-input",
        "kind": KIND, "validation_protocol": PROTOCOL, "grouping": "none",
        "grouping_note": "fitted once on all people; NOT cross-validated",
        "grouping_contrast": None, "dc_only_control": None,
        "majority_class_baseline": float(max(np.bincount(D["y"])) / len(D["y"])),
        "train_fit_accuracy": fit_acc, "subjects": people, "labels": D["labels"],
        "epochs": epochs, "batch_size": NN.BATCH_SIZE, "learning_rate": NN.LEARNING_RATE,
        "weight_decay": NN.WEIGHT_DECAY, "label_smoothing": NN.LABEL_SMOOTHING,
        "early_stopping": False, "deduped": True, "augmentation": list(augment),
        "adaptation": False,
        "subject_independent": {"per_subject": {}, "mean": None, "std": None},
        "window_accuracy": None, "window_accuracy_std": None, "window_macro_f1": None,
        "recording_vote_accuracy": None, "n_recordings_voted": int(len(set(D["uid"].tolist()))),
        "n_splits": 0, "fold_accuracies": [], "confusion_matrix": None,
        "n_windows": int(len(D["y"])), "n_parameters": nn_arch.count_parameters(model),
        "window_s": ZR.NN_SETUP["window_s"], "overlap": ZR.NN_SETUP["overlap"],
        "win_samples": int(win), "architecture_note": nn_arch.DESCRIPTIONS.get(KIND, ""),
        "separation_note": ("This net is NOT part of the deployed answer unless it is selected "
                            "in the settings; it is never blended with the ML models."),
        "input": "v3_templates",
        "created_iso": T.iso_time(time.time()),
    }
    spec = {"input": "v3_templates", "template_labels": list(D["labels"]),
            "n_templates": int(g), "eps": float(D["eps"])}
    info = ({"device": "cuda", "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__}
            if device.type == "cuda" else {"device": "cpu", "torch": torch.__version__})
    payload = nn_checkpoint.build_payload(
        model, kind=KIND, labels=D["labels"], n_channels=n_ch, win=win,
        window_s=ZR.NN_SETUP["window_s"], overlap=ZR.NN_SETUP["overlap"], model_fs=NN.MODEL_FS,
        hidden=nn_arch.HIDDEN, dropout=nn_arch.DROPOUT, mean=mean, std=std, applied_mode=mode,
        requested_mode=T.CALIBRATION_MODE or "off", calibration_subjects=[], root=root,
        stats=stats, device_info=info, adaptation={"mode": "off"}, augmentation=augment,
        input_spec=spec)
    payload["calibration"]["subjects"] = people
    os.makedirs(folder, exist_ok=True)
    path, _, _ = nn_checkpoint.save_payload(payload, os.path.join(folder, "model.pt"),
                                            archive=False)
    return {
        "id": eid, "family": "nn", "name": stats["model_name"], "kind": KIND,
        "description": nn_arch.DESCRIPTIONS.get(KIND, ""),
        "file": "model.pt", "sidecar": "model.json",
        "params": stats["n_parameters"], "size_bytes": os.path.getsize(path),
        "scores": scores,
        "latency_ms": latency_ms(model, device, win, nn_arch.v3_width(n_ch, g)),
        "latency_note": "model forward only, batch of 1 (the V3 features add ~1 ms on the CPU)",
        "setup": ZR.NN_SETUP,
        "trained_with": {"augment": list(augment), "adapt": False, "calibration": mode,
                         "input": "v3_templates"},
        "compat": {"labels": D["labels"], "window_s": ZR.NN_SETUP["window_s"],
                   "win_samples": int(win), "n_channels": int(n_ch), "calibration_mode": mode,
                   "input": "v3_templates", "template_labels": list(D["labels"])},
        "n_windows": int(len(D["y"])), "created_iso": T.iso_time(time.time()),
    }
