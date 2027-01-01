"""Decision layer: never forces a verdict when models disagree or evidence is weak."""
import json, uuid
from .config import ALGORITHMS, ARTIFACT_DIR, VECTORIZERS
from .models import store

def decide(preds, threshold, words, coverage):
    reasons = []
    if len({p["label"] for p in preds}) > 1:
        reasons.append("Models disagree: " + ", ".join(f"{p['name']} says {p['label']}" for p in preds))
    if min(p["confidence"] for p in preds) < threshold:
        reasons.append(f"At least one model is below the {threshold:.0%} confidence threshold")
    if words < 20:
        reasons.append("Text is too short (under 20 words)")
    if coverage < 0.5:
        reasons.append("Less than half of the words are known to the models")
    status = "UNCERTAIN - MANUAL VERIFICATION REQUIRED" if reasons else "LIKELY " + preds[0]["label"]
    return {"status": status, "reasons": reasons}

def analyse(clean, words):
    preds = [dict(store.predict(v, a, clean), name=f"{ALGORITHMS[a]} / {v}") for v in VECTORIZERS for a in ALGORITHMS]
    path = ARTIFACT_DIR / "thresholds.json"
    threshold = json.loads(path.read_text())["threshold"] if path.exists() else 0.9
    vocab = store._models[("tfidf", "svm")]["vectorizer"].vocabulary_
    tokens = clean.split()
    coverage = sum(t in vocab for t in tokens) / len(tokens) if tokens else 0.0
    out = decide(preds, threshold, words, coverage)
    keep = ("name", "label", "confidence", "top_fake_terms", "top_real_terms")
    return dict(out, run_id=uuid.uuid4().hex, threshold=threshold, coverage=round(coverage, 3),
                models=[{k: p[k] for k in keep} for p in preds])
