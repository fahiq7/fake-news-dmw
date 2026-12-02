"""Feature extraction (DMW: transformation / feature engineering).

* TF-IDF and Bag-of-Words vectorizers with unigrams + bigrams
* Hand-crafted lexical / stylometric features (shown in the UI)
Fitted vectorizers are persisted together with their classifier in models.py.
"""
from __future__ import annotations

import re
from typing import Dict

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

from .config import VECTORIZERS

SENSATIONAL_WORDS = {
    "shocking", "breaking", "unbelievable", "exposed", "hoax", "secret", "miracle",
    "outrage", "destroyed", "bombshell", "banned", "conspiracy", "cover-up", "coverup",
    "leaked", "urgent", "must", "wake", "truth", "forbidden", "deadly", "stunning",
}


def build_vectorizer(kind: str):
    """Return an UNFITTED vectorizer. Input text is expected to be pre-cleaned."""
    if kind not in VECTORIZERS:
        raise ValueError(f"Unknown vectorizer '{kind}'. Choose from {list(VECTORIZERS)}")
    common = dict(ngram_range=(1, 2), min_df=2, max_df=0.95, max_features=50_000)
    if kind == "tfidf":
        return TfidfVectorizer(sublinear_tf=True, **common)
    return CountVectorizer(**common)


def lexical_features(text: str) -> Dict[str, float]:
    """Stylometric features often correlated with sensational / fake content."""
    words = re.findall(r"[A-Za-z']+", text)
    letters = [c for c in text if c.isalpha()]
    upper = sum(1 for c in letters if c.isupper())
    all_caps = sum(1 for w in words if len(w) > 2 and w.isupper())
    sensational = sum(1 for w in words if w.lower() in SENSATIONAL_WORDS)
    return {
        "char_count": len(text),
        "word_count": len(words),
        "avg_word_length": round(sum(len(w) for w in words) / len(words), 2) if words else 0.0,
        "uppercase_ratio": round(upper / len(letters), 3) if letters else 0.0,
        "all_caps_words": all_caps,
        "exclamation_count": text.count("!"),
        "question_count": text.count("?"),
        "sensational_words": sensational,
    }
