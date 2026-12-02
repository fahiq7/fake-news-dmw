"""Glue: dataset -> preprocessing -> training -> warehouse registration."""
from __future__ import annotations

import logging
from typing import Dict, List, Optional

from . import warehouse
from .data_loader import load_dataset
from .models import store, train_all
from .preprocessing import clean_text

log = logging.getLogger("dmw.pipeline")


def train_and_register(data_path: Optional[str] = None, invert_labels: bool = False,
                       max_rows: Optional[int] = None, test_size: float = 0.2) -> List[Dict]:
    df, name = load_dataset(data_path, invert_labels, max_rows)
    log.info("Loaded %s: %d rows (%.1f%% fake)", name, len(df), 100 * df["label"].mean())
    df["clean_text"] = df["text"].map(clean_text)
    df = df[df["clean_text"].str.len() > 0]
    results = train_all(df, name, test_size)
    warehouse.init_db()
    warehouse.register_evaluations(results)
    store.load()
    return results


def ensure_ready() -> None:
    """Called at API start-up: load artifacts, or train on the sample data if absent."""
    warehouse.init_db()
    if not store.load():
        log.warning("No trained models found - training on the bundled/sample dataset...")
        train_and_register()
