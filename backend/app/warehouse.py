"""Data warehouse layer: a SQLite STAR SCHEMA (DMW: warehouse design + ETL load).

                    dim_date ----+
                    dim_model ---+---- fact_news_predictions
                    dim_topic ---+
                    dim_source --+

    fact_model_evaluation  (grain: one row per model)   -> dim_model
    fact_term_weights      (grain: one row per model/class/term) -> dim_model

Every analysed article is an INSERT into `fact_news_predictions` (grain: one
prediction by one model for one article). Dimensions are filled on demand
(get-or-create), which is the "load" step of our tiny ETL.
"""
from __future__ import annotations

import hashlib
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Dict, Iterator, List, Optional

from .config import ALGORITHMS, DB_PATH, VECTORIZERS

SCHEMA = """
CREATE TABLE IF NOT EXISTS dim_date (
    date_key     INTEGER PRIMARY KEY,           -- yyyymmdd surrogate key
    full_date    TEXT NOT NULL UNIQUE,
    year         INTEGER NOT NULL,
    month        INTEGER NOT NULL,
    day          INTEGER NOT NULL,
    day_of_week  TEXT NOT NULL,
    is_weekend   INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS dim_model (
    model_key    INTEGER PRIMARY KEY AUTOINCREMENT,
    model_name   TEXT NOT NULL,                 -- naive_bayes | svm
    algorithm    TEXT NOT NULL,                 -- human readable
    vectorizer   TEXT NOT NULL,                 -- tfidf | bow
    trained_at   TEXT,
    UNIQUE (model_name, vectorizer)
);
CREATE TABLE IF NOT EXISTS dim_topic (
    topic_key    INTEGER PRIMARY KEY AUTOINCREMENT,
    topic_name   TEXT NOT NULL UNIQUE
);
CREATE TABLE IF NOT EXISTS dim_source (
    source_key   INTEGER PRIMARY KEY AUTOINCREMENT,
    source_name  TEXT NOT NULL UNIQUE
);
CREATE TABLE IF NOT EXISTS fact_news_predictions (
    prediction_id      INTEGER PRIMARY KEY AUTOINCREMENT,
    date_key           INTEGER NOT NULL REFERENCES dim_date(date_key),
    model_key          INTEGER NOT NULL REFERENCES dim_model(model_key),
    topic_key          INTEGER NOT NULL REFERENCES dim_topic(topic_key),
    source_key         INTEGER NOT NULL REFERENCES dim_source(source_key),
    text_hash          TEXT NOT NULL,           -- sha256 of the raw text
    text_snippet       TEXT NOT NULL,           -- first 200 chars
    predicted_label    TEXT NOT NULL CHECK (predicted_label IN ('FAKE','REAL')),
    is_fake            INTEGER NOT NULL CHECK (is_fake IN (0,1)),
    fake_probability   REAL NOT NULL,
    confidence         REAL NOT NULL,
    processing_time_ms REAL NOT NULL,
    word_count         INTEGER NOT NULL,
    created_at         TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS fact_model_evaluation (
    model_key  INTEGER PRIMARY KEY REFERENCES dim_model(model_key),
    dataset    TEXT, n_train INTEGER, n_test INTEGER, n_features INTEGER,
    accuracy REAL, precision_fake REAL, recall_fake REAL, f1_fake REAL,
    tn INTEGER, fp INTEGER, fn INTEGER, tp INTEGER, evaluated_at TEXT
);
CREATE TABLE IF NOT EXISTS fact_term_weights (
    model_key INTEGER NOT NULL REFERENCES dim_model(model_key),
    label     TEXT NOT NULL CHECK (label IN ('FAKE','REAL')),
    term_rank INTEGER NOT NULL,
    term      TEXT NOT NULL,
    weight    REAL NOT NULL,
    PRIMARY KEY (model_key, label, term_rank)
);
CREATE INDEX IF NOT EXISTS ix_fact_date  ON fact_news_predictions(date_key);
CREATE INDEX IF NOT EXISTS ix_fact_model ON fact_news_predictions(model_key);
CREATE INDEX IF NOT EXISTS ix_fact_topic ON fact_news_predictions(topic_key);
CREATE INDEX IF NOT EXISTS ix_fact_hash  ON fact_news_predictions(text_hash);
"""


@contextmanager
def get_conn() -> Iterator[sqlite3.Connection]:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def migrate() -> None:
    """Additive migration; backs up the database first and keeps all history."""
    with get_conn() as c:
        cols = {r[1] for r in c.execute("PRAGMA table_info(fact_news_predictions)")}
        if "prediction_run_id" in cols:
            return
        bak = sqlite3.connect(str(DB_PATH) + ".bak")
        c.backup(bak)
        bak.close()
        c.execute("ALTER TABLE fact_news_predictions ADD COLUMN prediction_run_id TEXT")
        c.execute("ALTER TABLE fact_news_predictions ADD COLUMN consensus_status TEXT")


def tag_run(ids, run_id: str, status: str) -> None:
    with get_conn() as c:
        c.executemany("UPDATE fact_news_predictions SET prediction_run_id=?, consensus_status=? WHERE prediction_id=?",
                      [(run_id, status, i) for i in ids])


def init_db() -> None:
    with get_conn() as c:
        c.executescript(SCHEMA)
    migrate()


# ------------------------------------------------------------- dimension ETL
def _get_or_create(c: sqlite3.Connection, table: str, key: str, col: str, value: str) -> int:
    value = (value or "unspecified").strip().lower()[:80] or "unspecified"
    row = c.execute(f"SELECT {key} FROM {table} WHERE {col} = ?", (value,)).fetchone()
    if row:
        return row[0]
    return c.execute(f"INSERT INTO {table} ({col}) VALUES (?)", (value,)).lastrowid


def _date_key(c: sqlite3.Connection, dt: datetime) -> int:
    key = int(dt.strftime("%Y%m%d"))
    c.execute(
        "INSERT OR IGNORE INTO dim_date VALUES (?,?,?,?,?,?,?)",
        (key, dt.strftime("%Y-%m-%d"), dt.year, dt.month, dt.day,
         dt.strftime("%A"), int(dt.weekday() >= 5)))
    return key


def _model_key(c: sqlite3.Connection, model: str, vectorizer: str, trained_at: Optional[str] = None) -> int:
    row = c.execute("SELECT model_key FROM dim_model WHERE model_name=? AND vectorizer=?",
                    (model, vectorizer)).fetchone()
    if row:
        if trained_at:
            c.execute("UPDATE dim_model SET trained_at=? WHERE model_key=?", (trained_at, row[0]))
        return row[0]
    return c.execute(
        "INSERT INTO dim_model (model_name, algorithm, vectorizer, trained_at) VALUES (?,?,?,?)",
        (model, ALGORITHMS.get(model, model), vectorizer, trained_at)).lastrowid


# ---------------------------------------------------------------- fact loads
def text_hash(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()


def log_prediction(*, text: str, model: str, vectorizer: str, label: str, fake_probability: float,
                   confidence: float, processing_time_ms: float, word_count: int,
                   topic: Optional[str] = None, source: Optional[str] = None,
                   created_at: Optional[datetime] = None) -> int:
    """Insert one row into fact_news_predictions and return its id."""
    ts = created_at or datetime.now(timezone.utc)
    with get_conn() as c:
        return c.execute(
            """INSERT INTO fact_news_predictions
               (date_key, model_key, topic_key, source_key, text_hash, text_snippet, predicted_label,
                is_fake, fake_probability, confidence, processing_time_ms, word_count, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (_date_key(c, ts), _model_key(c, model, vectorizer),
             _get_or_create(c, "dim_topic", "topic_key", "topic_name", topic or "unspecified"),
             _get_or_create(c, "dim_source", "source_key", "source_name", source or "unspecified"),
             text_hash(text), " ".join(text.split())[:200], label, int(label == "FAKE"),
             fake_probability, confidence, round(processing_time_ms, 3), word_count,
             ts.isoformat(timespec="seconds"))).lastrowid


def register_evaluations(results: List[Dict]) -> None:
    """Store model metrics + top terms (called after each training run)."""
    with get_conn() as c:
        for r in results:
            mk = _model_key(c, r["model"], r["vectorizer"], r["trained_at"])
            m = r["metrics"]
            c.execute("INSERT OR REPLACE INTO fact_model_evaluation VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                      (mk, r["dataset"], r["n_train"], r["n_test"], r["n_features"], m["accuracy"],
                       m["precision"], m["recall"], m["f1"], m["tn"], m["fp"], m["fn"], m["tp"],
                       r["trained_at"]))
            c.execute("DELETE FROM fact_term_weights WHERE model_key=?", (mk,))
            for label in ("fake", "real"):
                for rank, t in enumerate(r["top_features"][label], start=1):
                    c.execute("INSERT INTO fact_term_weights VALUES (?,?,?,?,?)",
                              (mk, label.upper(), rank, t["term"], t["weight"]))


def reset_predictions() -> None:
    """Delete logged predictions (keeps dimensions and model evaluations)."""
    with get_conn() as c:
        c.execute("DELETE FROM fact_news_predictions")


def is_available() -> bool:
    """Cheap read-only check for the health endpoint. Never creates or changes the file."""
    try:
        conn = sqlite3.connect(f"{DB_PATH.resolve().as_uri()}?mode=ro", uri=True, timeout=2)
        try:
            conn.execute("SELECT 1 FROM fact_news_predictions LIMIT 1").fetchone()
        finally:
            conn.close()
        return True
    except (sqlite3.Error, OSError, ValueError):
        return False
