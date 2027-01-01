"""NLP text preprocessing pipeline (DMW: data cleaning / pre-processing).

The pipeline is deliberately split into small named steps so the UI and the
evaluation scripts can show exactly how raw text is transformed:

    raw -> lowercase -> strip HTML & URLs -> strip punctuation/digits
        -> tokenize -> remove stop-words -> stem -> cleaned string
"""
from __future__ import annotations

import html
import re
from functools import lru_cache
from typing import Dict, List

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

try:  # NLTK is optional: its Porter stemmer needs no corpus download.
    from nltk.stem import PorterStemmer

    _porter = PorterStemmer()
except Exception:  # pragma: no cover - fallback when nltk is not installed
    _porter = None

STOP_WORDS = frozenset(ENGLISH_STOP_WORDS) - {"no","not","nor","never","none","cannot","without","against"}

_URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
_HTML_RE = re.compile(r"<[^>]+>")
_NON_ALPHA_RE = re.compile(r"[^a-z0-9\s]")
_SPACE_RE = re.compile(r"\s+")
_SUFFIXES = ("ingly", "edly", "ing", "ed", "ly", "ies", "es", "s")


@lru_cache(maxsize=100_000)
def stem(token: str) -> str:
    """Stem one token (Porter if NLTK is present, else a tiny suffix stripper)."""
    if _porter is not None:
        return _porter.stem(token)
    for suf in _SUFFIXES:
        if token.endswith(suf) and len(token) - len(suf) >= 3:
            return token[: -len(suf)] + ("y" if suf == "ies" else "")
    return token


# ----- individual steps (each is a pure function) ------------------------
def to_lowercase(text: str) -> str:
    return text.lower()


def remove_html_and_urls(text: str) -> str:
    text = html.unescape(text)
    text = _HTML_RE.sub(" ", text)
    return re.sub(r"\breuters\b", " ", _URL_RE.sub(" ", text), flags=re.I)


def remove_punctuation(text: str) -> str:
    text = re.sub(r"n['\u2019]t\b", " not", text).replace("'", "").replace("\u2019", "")  # don't -> dont
    text = _NON_ALPHA_RE.sub(" ", text)                  # drops digits + punctuation
    return _SPACE_RE.sub(" ", text).strip()


def tokenize(text: str) -> List[str]:
    return [t for t in text.split() if len(t) > 2 or t == "no" or t.isdigit()]


def remove_stopwords(tokens: List[str]) -> List[str]:
    return [t for t in tokens if t not in STOP_WORDS]


def stem_tokens(tokens: List[str]) -> List[str]:
    return [stem(t) for t in tokens]


# ----- orchestration ------------------------------------------------------
def preprocess_steps(text: str) -> List[Dict]:
    """Run the pipeline and return every intermediate result (for the UI)."""
    s1 = to_lowercase(text)
    s2 = remove_html_and_urls(s1)
    s3 = remove_punctuation(s2)
    s4 = tokenize(s3)
    s5 = remove_stopwords(s4)
    s6 = stem_tokens(s5)
    return [
        {"step": "1. Raw text", "description": "Original input", "output": text},
        {"step": "2. Lowercasing", "description": "Normalise case", "output": s1},
        {"step": "3. Remove HTML / URLs", "description": "Strip tags, entities and links", "output": s2.strip()},
        {"step": "4. Remove punctuation", "description": "Keep letters and numbers", "output": s3},
        {"step": "5. Tokenization", "description": "Split on whitespace, drop 1-2 letter tokens", "output": s4},
        {"step": "6. Stop-word removal", "description": "Remove common function words", "output": s5},
        {"step": "7. Stemming", "description": "Reduce words to their stem", "output": s6},
    ]


def clean_text(text: str) -> str:
    """Fast path used for training and inference: returns the final cleaned string."""
    if not isinstance(text, str):
        return ""
    t = remove_punctuation(remove_html_and_urls(to_lowercase(text)))
    return " ".join(stem_tokens(remove_stopwords(tokenize(t))))
