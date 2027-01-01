# 📰 Fake News Detection & Analysis — DMW Mini-Project

A full-stack **Data Mining & Warehousing** project: an NLP pipeline, TF-IDF / Bag-of-Words features,
**Multinomial Naive Bayes** and **Linear SVM** classifiers, and a **star-schema data warehouse** (SQLite)
that logs every prediction and powers an analytics dashboard.

* **Backend:** Python, FastAPI, scikit-learn, SQLite (stdlib)
* **Frontend:** plain HTML/CSS/JS + Chart.js, served by FastAPI → **no Node / npm needed**
* **Runs out-of-the-box:** a synthetic sample dataset is generated automatically if you have not added a real one.

> ⚠️ The bundled sample data is **synthetic** (template-generated) and only exists so the app runs immediately.
> Metrics on it are not meaningful. Plug in a real dataset (below) for real results.

---

## 1. DMW concepts mapped to code

| DMW concept | Where |
|---|---|
| Data integration / selection | `backend/app/data_loader.py` (Kaggle Fake/True, WELFake, LIAR, custom CSV) |
| Data cleaning & pre-processing | `backend/app/preprocessing.py` (lowercase, URL/HTML/punctuation removal, tokenize, stop-words, stemming) |
| Transformation / feature extraction | `backend/app/features.py` (TF-IDF 1-2 grams, BoW 1-2 grams, lexical features) |
| Classification (data mining) | `backend/app/models.py` (MultinomialNB, calibrated LinearSVC) |
| Evaluation | `models.evaluate()` → accuracy, precision, recall, F1, confusion matrix; top n-grams |
| Warehouse design (star schema) | `backend/app/warehouse.py` |
| ETL / load | `warehouse.log_prediction()`, `register_evaluations()` (get-or-create dimensions) |
| OLAP-style queries | `backend/app/analytics.py` (joins, GROUP BY, bucketing, self-join) |
| Presentation | `frontend/` (3 views) |

## 2. Architecture

```mermaid
flowchart LR
    U[Browser UI<br/>Detector · Evaluation · Warehouse] -->|REST/JSON| API[FastAPI<br/>main.py]
    API --> PRE[preprocessing.py]
    PRE --> FEAT[features.py<br/>TF-IDF / BoW]
    FEAT --> MOD[models.py<br/>Naive Bayes · SVM]
    ART[(artifacts/*.joblib)] --> MOD
    API -->|log prediction| WH[(SQLite star schema<br/>warehouse.py)]
    WH --> AN[analytics.py<br/>named SQL queries]
    AN --> API
    DS[(CSV dataset)] --> TR[scripts/train.py] --> PRE
    TR --> ART
    TR -->|metrics + top terms| WH
```

### Star schema

```mermaid
erDiagram
    fact_news_predictions }o--|| dim_date : date_key
    fact_news_predictions }o--|| dim_model : model_key
    fact_news_predictions }o--|| dim_topic : topic_key
    fact_news_predictions }o--|| dim_source : source_key
    fact_model_evaluation ||--|| dim_model : model_key
    fact_term_weights }o--|| dim_model : model_key
```

`fact_news_predictions` grain = one prediction by one model for one article (hash, snippet, label,
fake probability, confidence, latency, word count, timestamp).

## 3. Repository layout

```
fake-news-dmw/
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   ├── sample_news.csv        # synthetic demo data (auto-generated if missing)
│   └── raw/                   # put Fake.csv + True.csv here (git-ignored)
├── warehouse/                 # SQLite DB is created here (git-ignored)
├── backend/
│   ├── app/
│   │   ├── config.py          # paths & constants (env-overridable)
│   │   ├── preprocessing.py   # NLP pipeline
│   │   ├── features.py        # TF-IDF / BoW / lexical features
│   │   ├── models.py          # training, evaluation, persistence, inference
│   │   ├── warehouse.py       # star schema + ETL loads
│   │   ├── analytics.py       # analytical SQL registry
│   │   ├── data_loader.py     # dataset loading/normalisation
│   │   ├── sample_data.py     # synthetic fallback dataset
│   │   ├── pipeline.py        # train + register glue
│   │   ├── schemas.py         # Pydantic models
│   │   └── main.py            # FastAPI app (+ serves frontend)
│   ├── scripts/train.py       # CLI training
│   ├── scripts/seed_warehouse.py  # demo predictions for the dashboard
│   ├── tests/
│   └── artifacts/             # trained models (git-ignored)
└── frontend/
    ├── index.html
    ├── css/style.css
    └── js/app.js
```

## 4. Setup & run

Requires Python 3.10+.

```bash
git clone <your-repo-url> fake-news-dmw && cd fake-news-dmw
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cd backend
python -m scripts.train              # trains 4 models, saves artifacts, fills warehouse metrics
python -m scripts.seed_warehouse --n 400 --days 30 --reset   # optional demo data for the dashboard
uvicorn app.main:app --reload
```

Open **http://localhost:8000** (UI) and **http://localhost:8000/docs** (Swagger).
If you skip `scripts.train`, the API trains on the sample data automatically at first start.

Run tests: `cd backend && pytest -q`

## 5. Using a real dataset

| Dataset | How |
|---|---|
| **Kaggle "Fake and Real News"** | Put `Fake.csv` and `True.csv` in `data/raw/`, then `python -m scripts.train` |
| **WELFake** | Save as `data/news.csv`. Its `label` meaning is documented inconsistently — check a few rows; if 1 = real, add `--invert-labels` |
| **FakeNewsNet** | Export title/text + label to `data/news.csv` (`title`, `text`, `label`; optional `topic`, `source`) |
| **LIAR** | CSV with `statement` + `label`; text labels are binarised (pants-fire/false/barely-true → FAKE; half-true/mostly-true/true → REAL) |
| **Any CSV** | Needs a text column (`text`/`title`/`content`/`statement`) and `label` (0/1, fake/real, false/true) |

```bash
python -m scripts.train --data ../data/raw
python -m scripts.train --data ../data/WELFake_Dataset.csv --invert-labels --max-rows 30000
```

Internal convention everywhere: **1 = FAKE, 0 = REAL**. Delete `warehouse/dmw.sqlite` after switching datasets
if you want a clean dashboard.

## 6. API examples

```bash
# Predict with both models and log to the warehouse
curl -X POST http://localhost:8000/api/predict -H "Content-Type: application/json" -d '{
  "text": "SHOCKING: secret memo EXPOSES the truth they hide from you!!!",
  "model": "both", "vectorizer": "tfidf", "topic": "politics", "source": "example.com"}'

curl -X POST http://localhost:8000/api/preprocess -H "Content-Type: application/json" -d '{"text":"Hello <b>World</b>!"}'
curl http://localhost:8000/api/models/metrics
curl "http://localhost:8000/api/models/top-features?model=svm&vectorizer=tfidf&k=10"
curl http://localhost:8000/api/analytics/summary
curl http://localhost:8000/api/analytics/timeline
curl http://localhost:8000/api/analytics/by_topic
curl "http://localhost:8000/api/analytics/top_terms?model=svm&label=FAKE&limit=10"
curl http://localhost:8000/api/analytics/catalog      # all queries + SQL
```

Direct SQL: `sqlite3 warehouse/dmw.sqlite "SELECT * FROM fact_news_predictions LIMIT 5;"`

## 7. Design notes (good viva answers)

* **No data leakage:** the vectorizer is fitted on the training split only.
* **SVM probabilities:** `LinearSVC` has no probabilities, so it is wrapped in `CalibratedClassifierCV` (sigmoid/Platt).
* **Explanations:** per-article term contribution = feature value × model weight (NB: log-ratio of class
  likelihoods; SVM: hyperplane coefficient). Positive pushes to FAKE, negative to REAL.
* **Positive class = FAKE** for precision/recall/F1.
* **Lexical features** (caps ratio, `!`/`?` counts, sensational words) are displayed as stylometric
  insight; the classifiers use n-gram features only. Extending them to feed the model is a nice exercise.
* **Limits:** models learn dataset style, not truth. They are not fact-checkers.

## 8. Screenshots / demo notes

Add screenshots under `docs/` (Detector, Evaluation, Warehouse dashboard) and link them here.
Suggested demo flow: analyze a fake-style and a real-style sample → open Evaluation (compare NB vs SVM,
confusion matrices, top n-grams) → refresh Warehouse dashboard and expand the SQL catalog.

## Consensus update
Retrain: `cd backend && python -m scripts.train`. Test: `python -m pytest tests` (needs pytest, httpx).
Naive Bayes counts words as independent evidence; SVM learns a margin, so they can disagree. The verdict is UNCERTAIN on disagreement, low confidence (threshold picked on validation data), under 20 words, or under 50% known words. It is not fact-checking. The random split likely overstates real-world accuracy.

Temporal check: `cd backend && python -m scripts.temporal_eval` (results in `artifacts/temporal_metrics.json`).
