"""Fill the warehouse with demo predictions spread over the last N days so the
dashboard has something to show. Safe to re-run (use --reset to start clean).

    python -m scripts.seed_warehouse --n 400 --days 30 --reset
"""
import argparse
import random
import time
from datetime import datetime, timedelta, timezone

from app import warehouse
from app.config import VECTORIZERS, ALGORITHMS
from app.data_loader import load_dataset
from app.features import lexical_features
from app.models import store
from app.pipeline import ensure_ready
from app.preprocessing import clean_text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400, help="number of articles to log")
    ap.add_argument("--days", type=int, default=30)
    ap.add_argument("--reset", action="store_true")
    a = ap.parse_args()

    ensure_ready()
    if a.reset:
        warehouse.reset_predictions()
    df, _ = load_dataset()
    rng = random.Random(7)
    now = datetime.now(timezone.utc)
    rows = df.sample(min(a.n, len(df)), random_state=7)

    for _, r in rows.iterrows():
        when = now - timedelta(days=rng.randint(0, a.days - 1), hours=rng.randint(0, 23), minutes=rng.randint(0, 59))
        clean = clean_text(r["text"])
        vec = "tfidf" if rng.random() < 0.8 else "bow"
        for algo in ALGORITHMS:                      # log both models, like "Compare Both"
            t0 = time.perf_counter()
            p = store.predict(vec, algo, clean)
            ms = (time.perf_counter() - t0) * 1000
            warehouse.log_prediction(
                text=r["text"], model=algo, vectorizer=vec, label=p["label"],
                fake_probability=p["fake_probability"], confidence=p["confidence"],
                processing_time_ms=ms, word_count=lexical_features(r["text"])["word_count"],
                topic=r["topic"], source=r["source"], created_at=when)
    print(f"Logged {len(rows) * len(ALGORITHMS)} predictions ({len(rows)} articles x {len(ALGORITHMS)} models).")


if __name__ == "__main__":
    main()
