import os, tempfile
tmp = tempfile.mkdtemp()
os.environ.update(DMW_DB_PATH=tmp + "/t.sqlite", DMW_ARTIFACT_DIR=tmp, DMW_DATA_DIR=tmp)
from fastapi.testclient import TestClient
from app.main import app
from app.consensus import decide
from app.preprocessing import clean_text

def p(label, conf=0.99):
    return {"label": label, "confidence": conf, "name": "m"}

def test_negation():
    assert "not" in clean_text("It isn't true").split() and "no" in clean_text("No proof").split()

def test_consensus():
    assert decide([p("REAL"), p("REAL")], .9, 50, 1)["status"] == "LIKELY REAL"
    for preds, words, cov in [([p("REAL"), p("FAKE")], 50, 1), ([p("REAL", .6)], 50, 1), ([p("FAKE")], 5, 1), ([p("FAKE")], 50, 0)]:
        assert decide(preds, .9, words, cov)["status"].startswith("UNCERTAIN")

def test_api_runs_and_validation():
    with TestClient(app) as c:
        body = {"text": "zzqx blorf vmmt qqpl wibble", "vectorizer": "all"}
        a, b = (c.post("/api/predict", json=body).json() for _ in range(2))
        assert a["consensus"]["run_id"] != b["consensus"]["run_id"]
        assert a["consensus"]["status"].startswith("UNCERTAIN")
        assert c.get("/api/analytics/model_agreement").json()["articles_compared"] == 2
        assert c.post("/api/predict", json={"text": ""}).status_code == 422
        assert c.get("/api/predictions/export").status_code == 200
