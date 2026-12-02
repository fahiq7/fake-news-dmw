"""FastAPI application: REST API + static frontend.

Run (from the backend/ folder):  uvicorn app.main:app --reload
Interactive API docs:            http://localhost:8000/docs
"""
from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from . import analytics, warehouse
from .config import ALGORITHMS, FRONTEND_DIR, VECTORIZERS
from .features import lexical_features
from .models import store
from .pipeline import ensure_ready
from .preprocessing import clean_text, preprocess_steps
from .schemas import PredictRequest, PredictResponse, PreprocessRequest

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
log = logging.getLogger("dmw.api")


@asynccontextmanager
async def lifespan(_: FastAPI):
    ensure_ready()          # load saved models (or train on the sample data on first run)
    yield


app = FastAPI(title="Fake News Detection & Analysis (DMW)", version="1.0.0", lifespan=lifespan,
              description="NLP + data mining + data warehouse mini-project.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


# ------------------------------------------------------------------- health
@app.get("/api/health", tags=["system"])
def health():
    return {"status": "ok", "models_loaded": store.ready,
            "algorithms": ALGORITHMS, "vectorizers": VECTORIZERS}


# ------------------------------------------------------------ preprocessing
@app.post("/api/preprocess", tags=["nlp"])
def preprocess(req: PreprocessRequest):
    """Return every intermediate step of the NLP pipeline."""
    return {"steps": preprocess_steps(req.text), "lexical_features": lexical_features(req.text)}


# --------------------------------------------------------------- prediction
@app.post("/api/predict", response_model=PredictResponse, tags=["detector"])
def predict(req: PredictRequest):
    if not store.ready:
        raise HTTPException(503, "Models are not trained yet. Run `python -m scripts.train`.")
    t_pre = time.perf_counter()
    steps = preprocess_steps(req.text)
    clean = clean_text(req.text)
    pre_ms = (time.perf_counter() - t_pre) * 1000
    lex = lexical_features(req.text)

    algos = list(ALGORITHMS) if req.model == "both" else [req.model]
    results = []
    for algo in algos:
        t0 = time.perf_counter()
        out = store.predict(req.vectorizer, algo, clean)
        ms = pre_ms + (time.perf_counter() - t0) * 1000
        row = {"model": algo, "model_label": ALGORITHMS[algo], "vectorizer": req.vectorizer,
               "processing_time_ms": round(ms, 3), "warehouse_id": None, **out}
        if req.log:
            row["warehouse_id"] = warehouse.log_prediction(
                text=req.text, model=algo, vectorizer=req.vectorizer, label=out["label"],
                fake_probability=out["fake_probability"], confidence=out["confidence"],
                processing_time_ms=ms, word_count=int(lex["word_count"]),
                topic=req.topic, source=req.source)
        results.append(row)

    warning = None
    if all(r["known_terms"] == 0 for r in results):
        warning = ("None of the words were found in the model vocabulary; the result only "
                   "reflects class priors and is unreliable.")
    return {
        "text_hash": warehouse.text_hash(req.text),
        "results": results,
        "models_agree": (len({r["label"] for r in results}) == 1) if len(results) > 1 else None,
        "lexical_features": lex, "preprocessing_steps": steps, "warning": warning,
    }


# --------------------------------------------------------- model evaluation
@app.get("/api/models/metrics", tags=["evaluation"])
def model_metrics():
    """Accuracy / precision / recall / F1 / confusion matrix for every trained model."""
    return [{k: v for k, v in m.items() if k != "top_features"} for m in store.metrics]


@app.get("/api/models/top-features", tags=["evaluation"])
def top_features(model: Literal["naive_bayes", "svm"] = "naive_bayes",
                 vectorizer: Literal["tfidf", "bow"] = "tfidf", k: int = Query(20, ge=1, le=25)):
    """Global top n-grams pushing predictions towards FAKE or REAL."""
    res = store.top_features(vectorizer, model, k)
    if res is None:
        raise HTTPException(404, "Model not trained")
    return res


# ---------------------------------------------------------------- analytics
@app.get("/api/analytics/catalog", tags=["warehouse"])
def analytics_catalog():
    """All named warehouse queries with their SQL text."""
    return analytics.catalog()


@app.get("/api/analytics/top_terms", tags=["warehouse"])
def analytics_top_terms(model: Literal["naive_bayes", "svm"] = "naive_bayes",
                        vectorizer: Literal["tfidf", "bow"] = "tfidf",
                        label: Literal["FAKE", "REAL"] = "FAKE", limit: int = Query(15, ge=1, le=25)):
    return analytics.run_query("top_terms", model=model, vectorizer=vectorizer, label=label, limit=limit)


@app.get("/api/analytics/{name}", tags=["warehouse"])
def analytics_query(name: str):
    """Run one named query: summary, timeline, by_topic, by_source, model_comparison,
    model_agreement, confidence_buckets, recent."""
    if name not in analytics.QUERIES or analytics.QUERIES[name].get("params"):
        raise HTTPException(404, f"Unknown query '{name}'")
    rows = analytics.run_query(name)
    return rows[0] if name in {"summary", "model_agreement"} else rows


# ---------------------------------------------------------------- frontend
if FRONTEND_DIR.exists():  # must be mounted LAST so it doesn't shadow /api routes
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
