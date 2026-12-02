"""Analytical layer: named OLAP-style SQL queries over the star schema.

Keeping the SQL in one registry lets the API execute them AND lets the dashboard
display the exact query behind every chart (good for a DMW viva).
"""
from __future__ import annotations

from typing import Any, Dict, List

from .warehouse import get_conn

QUERIES: Dict[str, Dict[str, Any]] = {
    "summary": {
        "description": "Headline KPIs over the whole fact table.",
        "sql": """
SELECT COUNT(*)                                  AS total_predictions,
       COUNT(DISTINCT text_hash)                 AS unique_articles,
       COALESCE(SUM(is_fake), 0)                 AS fake_predictions,
       COALESCE(SUM(1 - is_fake), 0)             AS real_predictions,
       COALESCE(ROUND(AVG(is_fake) * 100, 2), 0) AS fake_rate_pct,
       COALESCE(ROUND(AVG(confidence), 4), 0)    AS avg_confidence,
       COALESCE(ROUND(AVG(processing_time_ms), 3), 0) AS avg_latency_ms
FROM fact_news_predictions;""",
    },
    "timeline": {
        "description": "Prediction distribution over time (fact JOIN dim_date, GROUP BY day).",
        "sql": """
SELECT d.full_date,
       COUNT(*)                         AS total,
       SUM(f.is_fake)                   AS fake,
       COUNT(*) - SUM(f.is_fake)        AS real,
       ROUND(AVG(f.is_fake) * 100, 2)   AS fake_rate_pct
FROM fact_news_predictions f
JOIN dim_date d USING (date_key)
GROUP BY d.full_date
ORDER BY d.full_date;""",
    },
    "by_topic": {
        "description": "Fake vs real rate per topic (fact JOIN dim_topic).",
        "sql": """
SELECT t.topic_name              AS topic,
       COUNT(*)                  AS total,
       SUM(f.is_fake)            AS fake,
       COUNT(*) - SUM(f.is_fake) AS real,
       ROUND(AVG(f.is_fake) * 100, 2) AS fake_rate_pct
FROM fact_news_predictions f
JOIN dim_topic t USING (topic_key)
GROUP BY t.topic_name
ORDER BY fake_rate_pct DESC, total DESC;""",
    },
    "by_source": {
        "description": "Fake vs real rate per source (fact JOIN dim_source).",
        "sql": """
SELECT s.source_name             AS source,
       COUNT(*)                  AS total,
       SUM(f.is_fake)            AS fake,
       COUNT(*) - SUM(f.is_fake) AS real,
       ROUND(AVG(f.is_fake) * 100, 2) AS fake_rate_pct
FROM fact_news_predictions f
JOIN dim_source s USING (source_key)
GROUP BY s.source_name
ORDER BY fake_rate_pct DESC, total DESC;""",
    },
    "model_comparison": {
        "description": "Offline test metrics (fact_model_evaluation) next to live usage stats from the warehouse.",
        "sql": """
SELECT m.algorithm, m.model_name, m.vectorizer,
       e.accuracy, e.precision_fake, e.recall_fake, e.f1_fake,
       COALESCE(p.n, 0)               AS predictions_logged,
       ROUND(COALESCE(p.fake_rate, 0) * 100, 2) AS live_fake_rate_pct,
       ROUND(COALESCE(p.avg_conf, 0), 4)        AS live_avg_confidence,
       ROUND(COALESCE(p.avg_ms, 0), 3)          AS live_avg_latency_ms
FROM dim_model m
LEFT JOIN fact_model_evaluation e USING (model_key)
LEFT JOIN (SELECT model_key, COUNT(*) AS n, AVG(is_fake) AS fake_rate,
                  AVG(confidence) AS avg_conf, AVG(processing_time_ms) AS avg_ms
           FROM fact_news_predictions GROUP BY model_key) p USING (model_key)
ORDER BY e.f1_fake DESC;""",
    },
    "model_agreement": {
        "description": "Share of articles on which two different models gave the same label (self-join on text_hash).",
        "sql": """
SELECT COUNT(DISTINCT a.text_hash) AS articles_compared,
       COALESCE(SUM(a.is_fake = b.is_fake), 0) AS agreeing_pairs,
       COUNT(*)                                 AS total_pairs,
       COALESCE(ROUND(100.0 * SUM(a.is_fake = b.is_fake) / NULLIF(COUNT(*), 0), 2), 0) AS agreement_pct
FROM fact_news_predictions a
JOIN fact_news_predictions b
  ON a.text_hash = b.text_hash AND a.model_key < b.model_key;""",
    },
    "confidence_buckets": {
        "description": "Histogram of model confidence (CASE bucketing).",
        "sql": """
SELECT CASE WHEN confidence < 0.6 THEN '50-60%'
            WHEN confidence < 0.7 THEN '60-70%'
            WHEN confidence < 0.8 THEN '70-80%'
            WHEN confidence < 0.9 THEN '80-90%'
            ELSE '90-100%' END AS bucket,
       COUNT(*)               AS predictions,
       SUM(is_fake)           AS fake
FROM fact_news_predictions
GROUP BY bucket
ORDER BY bucket;""",
    },
    "top_terms": {
        "description": "Top n-grams associated with a class for one model (fact_term_weights JOIN dim_model).",
        "params": ["model", "vectorizer", "label", "limit"],
        "sql": """
SELECT t.term_rank AS rank, t.term, t.weight
FROM fact_term_weights t
JOIN dim_model m USING (model_key)
WHERE m.model_name = :model AND m.vectorizer = :vectorizer AND t.label = :label
ORDER BY t.term_rank
LIMIT :limit;""",
    },
    "recent": {
        "description": "Latest logged predictions (star join across all four dimensions).",
        "sql": """
SELECT f.prediction_id, f.created_at, f.text_snippet, f.predicted_label,
       ROUND(f.confidence, 3) AS confidence, m.algorithm, m.vectorizer,
       t.topic_name AS topic, s.source_name AS source
FROM fact_news_predictions f
JOIN dim_model  m USING (model_key)
JOIN dim_topic  t USING (topic_key)
JOIN dim_source s USING (source_key)
ORDER BY f.prediction_id DESC
LIMIT 15;""",
    },
}


def catalog() -> List[Dict[str, str]]:
    return [{"name": k, "description": v["description"], "sql": v["sql"].strip()} for k, v in QUERIES.items()]


def run_query(name: str, **params) -> List[Dict[str, Any]]:
    if name not in QUERIES:
        raise KeyError(name)
    wanted = QUERIES[name].get("params", [])
    bound = {k: params[k] for k in wanted}            # only whitelisted, always bound (no string SQL)
    with get_conn() as c:
        return [dict(r) for r in c.execute(QUERIES[name]["sql"], bound).fetchall()]
