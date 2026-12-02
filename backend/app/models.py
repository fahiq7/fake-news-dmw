"""Classification models, evaluation and persistence (DMW: data mining step).

Four models are trained and compared:
    {Multinomial Naive Bayes, Linear SVM (probability-calibrated)} x {TF-IDF, Bag of Words}

Each fitted (vectorizer + classifier) pair is saved with joblib so inference never
retrains. Label convention: 1 = FAKE (positive class), 0 = REAL.
"""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from itertools import product
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

from .config import ALGORITHMS, ARTIFACT_DIR, LABELS, RANDOM_STATE, VECTORIZERS
from .features import build_vectorizer

METRICS_FILE = "metrics.json"
TOP_K_STORED = 25


def _artifact_path(vec: str, algo: str):
    return ARTIFACT_DIR / f"{vec}__{algo}.joblib"


# ------------------------------------------------------------------ training
def _fit_classifier(algo: str, X, y):
    """Fit one classifier and return (classifier, fake_weights).

    fake_weights[i] > 0 means feature i pushes a document towards FAKE, < 0 towards REAL.
    It powers both the global "top features" view and per-article explanations.
    """
    if algo == "naive_bayes":
        clf = MultinomialNB(alpha=0.5).fit(X, y)
        weights = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]   # log P(w|fake)/P(w|real)
    elif algo == "svm":
        clf = CalibratedClassifierCV(LinearSVC(C=1.0), cv=3, method="sigmoid").fit(X, y)
        coefs = []
        for cc in clf.calibrated_classifiers_:
            base = getattr(cc, "estimator", None) or getattr(cc, "base_estimator")
            coefs.append(base.coef_[0])
        weights = np.mean(coefs, axis=0)                                  # hyperplane coefficients
    else:
        raise ValueError(f"Unknown algorithm {algo}")
    return clf, weights


def evaluate(y_true, y_pred) -> Dict:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
        "confusion_matrix": cm.tolist(),          # rows = actual [REAL, FAKE], cols = predicted
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def _top_terms(names: np.ndarray, weights: np.ndarray, k: int = TOP_K_STORED) -> Dict[str, List[Dict]]:
    order = np.argsort(weights)
    fake_idx, real_idx = order[::-1][:k], order[:k]
    return {
        "fake": [{"term": str(names[i]), "weight": round(float(weights[i]), 4)} for i in fake_idx],
        "real": [{"term": str(names[i]), "weight": round(float(weights[i]), 4)} for i in real_idx],
    }


def train_all(df: pd.DataFrame, dataset_name: str, test_size: float = 0.2) -> List[Dict]:
    """Train + evaluate every (vectorizer, algorithm) pair, persist artifacts and metrics.json.

    `df` must contain `clean_text` (pre-processed) and `label` columns.
    """
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    X_tr, X_te, y_tr, y_te = train_test_split(
        df["clean_text"], df["label"], test_size=test_size,
        stratify=df["label"], random_state=RANDOM_STATE)

    results = []
    for vec_name, algo in product(VECTORIZERS, ALGORITHMS):
        vec = build_vectorizer(vec_name)
        A_tr = vec.fit_transform(X_tr)          # fit ONLY on the training split (no leakage)
        A_te = vec.transform(X_te)
        clf, weights = _fit_classifier(algo, A_tr, y_tr)
        metrics = evaluate(y_te, clf.predict(A_te))
        names = vec.get_feature_names_out()
        trained_at = datetime.now(timezone.utc).isoformat(timespec="seconds")

        joblib.dump({"vectorizer": vec, "classifier": clf, "weights": weights,
                     "feature_names": names}, _artifact_path(vec_name, algo))
        results.append({
            "model": algo, "model_label": ALGORITHMS[algo],
            "vectorizer": vec_name, "vectorizer_label": VECTORIZERS[vec_name],
            "trained_at": trained_at, "dataset": dataset_name,
            "n_train": int(len(X_tr)), "n_test": int(len(X_te)),
            "n_features": int(len(names)),
            "metrics": metrics, "top_features": _top_terms(names, weights),
        })

    (ARTIFACT_DIR / METRICS_FILE).write_text(json.dumps(results, indent=2))
    return results


# ----------------------------------------------------------------- inference
class ModelStore:
    """Loads saved artifacts once and serves predictions (thread-safe, lazy)."""

    def __init__(self):
        self._models: Dict[tuple, Dict] = {}
        self._metrics: List[Dict] = []
        self._lock = threading.Lock()

    @property
    def ready(self) -> bool:
        return len(self._models) == len(ALGORITHMS) * len(VECTORIZERS)

    def load(self) -> bool:
        with self._lock:
            self._models.clear()
            for vec, algo in product(VECTORIZERS, ALGORITHMS):
                p = _artifact_path(vec, algo)
                if p.exists():
                    self._models[(vec, algo)] = joblib.load(p)
            mp = ARTIFACT_DIR / METRICS_FILE
            self._metrics = json.loads(mp.read_text()) if mp.exists() else []
        return self.ready

    @property
    def metrics(self) -> List[Dict]:
        return self._metrics

    def top_features(self, vec: str, algo: str, k: int = 20) -> Optional[Dict]:
        for m in self._metrics:
            if m["vectorizer"] == vec and m["model"] == algo:
                return {"fake": m["top_features"]["fake"][:k], "real": m["top_features"]["real"][:k]}
        return None

    def predict(self, vec: str, algo: str, clean: str, top_n: int = 8) -> Dict:
        art = self._models.get((vec, algo))
        if art is None:
            raise KeyError(f"Model {algo}/{vec} not loaded. Run `python -m scripts.train`.")
        X = art["vectorizer"].transform([clean])
        proba = art["classifier"].predict_proba(X)[0]           # classes_ == [0, 1]
        fake_p = float(proba[1])
        label = 1 if fake_p >= 0.5 else 0

        # per-article explanation: contribution_i = x_i * weight_i
        X = X.tocsr()
        idx, vals = X.indices, X.data
        contrib = vals * art["weights"][idx]
        order = np.argsort(contrib)
        names = art["feature_names"]
        fake_terms = [{"term": str(names[idx[i]]), "weight": round(float(contrib[i]), 4)}
                      for i in order[::-1] if contrib[i] > 0][:top_n]
        real_terms = [{"term": str(names[idx[i]]), "weight": round(float(contrib[i]), 4)}
                      for i in order if contrib[i] < 0][:top_n]
        return {
            "label": LABELS[label], "is_fake": label,
            "fake_probability": round(fake_p, 4), "real_probability": round(1 - fake_p, 4),
            "confidence": round(max(fake_p, 1 - fake_p), 4),
            "top_fake_terms": fake_terms, "top_real_terms": real_terms,
            "known_terms": int(X.nnz),
        }


store = ModelStore()
