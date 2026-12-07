"""Classic classifiers on hand-made features (CPU).  SVM / KNN are subsampled so they stay feasible on 600k+ samples."""
from __future__ import annotations

import numpy as np

from . import N_CLASSES
from .models import ModelUnavailable

CLASSIC = ["svm", "rf", "et", "xgboost", "lightgbm", "knn", "lda", "hgb", "logreg", "dc_only"]
DEFAULT_CAP = {"svm": 20000, "knn": 100000}


def _make(name, seed, n_jobs, params):
    p = dict(params or {})
    if name == "svm":
        from sklearn.svm import SVC
        return SVC(kernel="rbf", C=p.get("C", 10.0), gamma=p.get("gamma", "scale"), probability=True, random_state=seed)
    if name == "rf":
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(p.get("n_estimators", 300), n_jobs=n_jobs, random_state=seed, max_depth=p.get("max_depth"))
    if name in ("et", "dc_only"):
        from sklearn.ensemble import ExtraTreesClassifier
        return ExtraTreesClassifier(p.get("n_estimators", 100 if name == "dc_only" else 300), n_jobs=n_jobs, random_state=seed,
                                    min_samples_leaf=p.get("min_samples_leaf", 1))
    if name == "knn":
        from sklearn.neighbors import KNeighborsClassifier
        return KNeighborsClassifier(p.get("k", 15), n_jobs=n_jobs, weights="distance")
    if name == "lda":
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        return LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")
    if name == "logreg":
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(C=p.get("C", 1.0), max_iter=300)
    if name == "hgb":
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(max_iter=p.get("max_iter", 200), random_state=seed)
    if name == "xgboost":
        try:
            import xgboost as xgb
        except Exception:
            raise ModelUnavailable("xgboost is not installed (pip install xgboost); this run is skipped")
        return xgb.XGBClassifier(n_estimators=p.get("n_estimators", 300), max_depth=p.get("max_depth", 6), learning_rate=p.get("lr", 0.1),
                                 tree_method="hist", n_jobs=n_jobs, random_state=seed, verbosity=0)
    if name == "lightgbm":
        try:
            import lightgbm as lgb
        except Exception:
            raise ModelUnavailable("lightgbm is not installed (pip install lightgbm); this run is skipped")
        return lgb.LGBMClassifier(n_estimators=p.get("n_estimators", 300), learning_rate=p.get("lr", 0.1), n_jobs=n_jobs,
                                  random_state=seed, verbose=-1)
    raise ModelUnavailable(f"unknown classic model {name!r}; available {CLASSIC}")


class ClassicModel:
    """Scaler (fitted on train only) + estimator.  Labels are the hard (argmax) class; sample_weight carries class weights."""

    def __init__(self, name, seed=0, n_jobs=-1, params=None, max_samples=None):
        self.name, self.seed = name, seed
        self.clf = _make(name, seed, n_jobs, params)
        self.max_samples = max_samples if max_samples else DEFAULT_CAP.get(name)
        self.scaler = None
        self.fit_n = 0

    def fit(self, X, y, sw=None):
        from sklearn.preprocessing import StandardScaler
        X = np.asarray(X, np.float32)
        y = np.asarray(y, int)
        if self.max_samples and len(X) > self.max_samples:
            sel = np.random.default_rng(self.seed).choice(len(X), self.max_samples, replace=False)
            X, y, sw = X[sel], y[sel], (None if sw is None else sw[sel])
        self.scaler = StandardScaler().fit(X)
        Xs = self.scaler.transform(X)
        self.fit_n = len(X)
        # xgboost needs contiguous 0..k-1 labels
        self.classes_ = np.unique(y)
        self._remap = {c: i for i, c in enumerate(self.classes_)}
        yy = np.array([self._remap[v] for v in y])
        try:
            self.clf.fit(Xs, yy, sample_weight=sw)
        except TypeError:
            self.clf.fit(Xs, yy)
        return self

    def predict_proba(self, X):
        P = self.clf.predict_proba(self.scaler.transform(np.asarray(X, np.float32)))
        out = np.zeros((len(P), N_CLASSES), np.float32)
        out[:, self.classes_] = P
        return out

    def size_bytes(self, path):
        import joblib
        joblib.dump({"clf": self.clf, "scaler": self.scaler, "classes": self.classes_}, path, compress=3)
        import os
        return os.path.getsize(path)

    def n_params(self):
        c = self.clf
        for a in ("n_support_",):
            if hasattr(c, a):
                return int(c.support_vectors_.size)
        if hasattr(c, "estimators_"):
            try:
                return int(sum(t.tree_.node_count for t in np.ravel(c.estimators_)))
            except Exception:
                return 0
        if hasattr(c, "coef_"):
            return int(c.coef_.size)
        if hasattr(c, "_fit_X"):
            return int(c._fit_X.size)
        return 0
