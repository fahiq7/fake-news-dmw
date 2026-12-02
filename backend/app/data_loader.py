"""Dataset loading + normalisation (DMW: data integration / selection).

Supported inputs (first match wins):
  1. explicit --data path (CSV file, or a folder containing Fake.csv + True.csv)
  2. data/raw/Fake.csv + data/raw/True.csv   (Kaggle "Fake and Real News")
  3. data/news.csv                           (WELFake, FakeNewsNet export, LIAR, ...)
  4. data/sample_news.csv                    (generated automatically as a fallback)

Output columns: text, label (1=FAKE, 0=REAL), topic, source
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import pandas as pd

from .config import DATA_DIR, TRAIN_TEXT_CHARS
from .sample_data import ensure_sample_csv

FAKE_WORDS = {"fake", "false", "pants-fire", "barely-true", "1_fake"}
REAL_WORDS = {"real", "true", "mostly-true", "half-true", "0_real"}


def _normalise_labels(series: pd.Series, invert: bool) -> pd.Series:
    def conv(v):
        s = str(v).strip().lower()
        if s in FAKE_WORDS:
            return 1
        if s in REAL_WORDS:
            return 0
        if s in {"0", "0.0"}:
            return 0
        if s in {"1", "1.0"}:
            return 1
        return None

    out = series.map(conv)
    if invert:
        out = out.map(lambda v: None if v is None or pd.isna(v) else 1 - int(v))
    return out


def _build_text(df: pd.DataFrame) -> pd.Series:
    cols = {c.lower(): c for c in df.columns}
    parts = [df[cols[c]].fillna("").astype(str) for c in ("title", "headline") if c in cols]
    for c in ("text", "content", "statement", "article"):
        if c in cols:
            parts.append(df[cols[c]].fillna("").astype(str))
            break
    if not parts:
        raise ValueError(f"No text column found. Columns present: {list(df.columns)}")
    text = parts[0]
    for p in parts[1:]:
        text = text + ". " + p
    return text.str.slice(0, TRAIN_TEXT_CHARS)


def _from_single_csv(path: Path, invert: bool) -> pd.DataFrame:
    df = pd.read_csv(path)
    low = {c.lower(): c for c in df.columns}
    label_col = low.get("label") or low.get("class") or low.get("target")
    if label_col is None:
        raise ValueError(f"No label column (label/class/target) in {path}")
    out = pd.DataFrame({"text": _build_text(df), "label": _normalise_labels(df[label_col], invert)})
    out["topic"] = df[low["topic"]] if "topic" in low else (df[low["subject"]] if "subject" in low else "unspecified")
    out["source"] = df[low["source"]] if "source" in low else "unspecified"
    return out


def _from_fake_true(folder: Path) -> pd.DataFrame:
    frames = []
    for fname, label in (("Fake.csv", 1), ("True.csv", 0)):
        d = pd.read_csv(folder / fname)
        part = pd.DataFrame({"text": _build_text(d), "label": label})
        part["topic"] = d["subject"] if "subject" in d.columns else "unspecified"
        part["source"] = "unspecified"
        frames.append(part)
    return pd.concat(frames, ignore_index=True)


def load_dataset(path: Optional[str] = None, invert_labels: bool = False,
                 max_rows: Optional[int] = None) -> Tuple[pd.DataFrame, str]:
    """Return (dataframe, dataset_name)."""
    if path:
        p = Path(path)
        if p.is_dir() and (p / "Fake.csv").exists() and (p / "True.csv").exists():
            df, name = _from_fake_true(p), f"Fake/True CSVs in {p.name}"
        else:
            df, name = _from_single_csv(p, invert_labels), p.name
    elif (DATA_DIR / "raw" / "Fake.csv").exists() and (DATA_DIR / "raw" / "True.csv").exists():
        df, name = _from_fake_true(DATA_DIR / "raw"), "Kaggle Fake & Real News"
    elif (DATA_DIR / "news.csv").exists():
        df, name = _from_single_csv(DATA_DIR / "news.csv", invert_labels), "news.csv"
    else:
        df, name = _from_single_csv(ensure_sample_csv(), False), "sample_news.csv (synthetic)"

    df = df.dropna(subset=["label"]).copy()
    df["label"] = df["label"].astype(int)
    df["text"] = df["text"].astype(str)
    df = df[df["text"].str.strip().str.len() > 10].drop_duplicates(subset="text")
    if max_rows and len(df) > max_rows:
        df = df.sample(max_rows, random_state=42)
    return df.reset_index(drop=True), name
