import pytest

from app import analytics, warehouse
from app.features import build_vectorizer, lexical_features
from app.pipeline import train_and_register
from app.models import store
from app.preprocessing import clean_text, preprocess_steps


def test_preprocessing_steps():
    steps = preprocess_steps("Hello <b>WORLD</b>! Visit https://x.com now, it's 100% TRUE")
    assert [s["step"][0] for s in steps] == list("1234567")
    final = clean_text("Hello <b>WORLD</b>! Visit https://x.com now")
    assert "http" not in final and "<" not in final and final == final.lower()
    assert "the" not in clean_text("the cat and the hat").split()


def test_lexical_features():
    f = lexical_features("SHOCKING!!! Is this real?")
    assert f["exclamation_count"] == 3 and f["question_count"] == 1 and f["sensational_words"] == 1


def test_unknown_vectorizer():
    with pytest.raises(ValueError):
        build_vectorizer("nope")


@pytest.fixture(scope="module")
def trained():
    return train_and_register()


def test_training_metrics(trained):
    assert len(trained) == 4
    for r in trained:
        m = r["metrics"]
        assert 0.7 < m["accuracy"] <= 1.0
        assert m["tn"] + m["fp"] + m["fn"] + m["tp"] == r["n_test"]


def test_prediction_and_logging(trained):
    fake = store.predict("tfidf", "svm", clean_text("SHOCKING leaked secret EXPOSED, share before they delete this!!!"))
    real = store.predict("tfidf", "naive_bayes", clean_text("Officials said the committee approved the budget on Monday"))
    assert fake["label"] == "FAKE" and real["label"] == "REAL"
    pid = warehouse.log_prediction(text="x" * 20, model="svm", vectorizer="tfidf", label="FAKE",
                                   fake_probability=0.9, confidence=0.9, processing_time_ms=1.0,
                                   word_count=1, topic="Politics", source="demo")
    assert pid > 0
    assert analytics.run_query("summary")[0]["total_predictions"] >= 1
    assert analytics.run_query("by_topic")[0]["topic"] == "politics"
    assert analytics.run_query("top_terms", model="svm", vectorizer="tfidf", label="FAKE", limit=5)


def test_api_end_to_end(trained):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from app.main import app

    with TestClient(app) as c:
        assert c.get("/api/health").json()["models_loaded"] is True
        r = c.post("/api/predict", json={"text": "BREAKING!!! secret hoax exposed, share now", "model": "both"})
        assert r.status_code == 200 and len(r.json()["results"]) == 2
        assert c.post("/api/predict", json={"text": "short"}).status_code == 422
        assert c.get("/api/analytics/summary").json()["total_predictions"] >= 2
        assert c.get("/api/analytics/nope").status_code == 404
        assert len(c.get("/api/models/metrics").json()) == 4
