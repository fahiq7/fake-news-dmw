"""Central configuration. Every path is derived from this file's location or an
environment variable, so nothing is hard-coded to a local machine."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]          # fake-news-dmw/backend
PROJECT_ROOT = BASE_DIR.parent                          # fake-news-dmw

DATA_DIR = Path(os.getenv("DMW_DATA_DIR", PROJECT_ROOT / "data"))
ARTIFACT_DIR = Path(os.getenv("DMW_ARTIFACT_DIR", BASE_DIR / "artifacts"))
DB_PATH = Path(os.getenv("DMW_DB_PATH", PROJECT_ROOT / "warehouse" / "dmw.sqlite"))
FRONTEND_DIR = Path(os.getenv("DMW_FRONTEND_DIR", PROJECT_ROOT / "frontend"))
SAMPLE_CSV = DATA_DIR / "sample_news.csv"

RANDOM_STATE = 42
MAX_TEXT_CHARS = 20_000      # request size guard
TRAIN_TEXT_CHARS = 5_000     # truncate very long articles when training (speed)

# Internal label convention used EVERYWHERE: 1 = FAKE, 0 = REAL
LABELS = {0: "REAL", 1: "FAKE"}

ALGORITHMS = {
    "naive_bayes": "Multinomial Naive Bayes",
    "svm": "Linear SVM (calibrated)",
}
VECTORIZERS = {
    "tfidf": "TF-IDF (unigrams + bigrams)",
    "bow": "Bag of Words (unigrams + bigrams)",
}
DEFAULT_VECTORIZER = "tfidf"
