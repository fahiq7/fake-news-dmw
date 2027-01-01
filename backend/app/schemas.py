"""Pydantic request/response models (validation + automatic OpenAPI docs)."""
from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from .config import MAX_TEXT_CHARS


class PreprocessRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_TEXT_CHARS)


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=10, max_length=MAX_TEXT_CHARS,
                      description="Headline or full article text")
    model: Literal["naive_bayes", "svm", "both"] = "both"
    vectorizer: Literal["tfidf", "bow", "all"] = "tfidf"
    topic: Optional[str] = Field(None, max_length=80, examples=["politics"])
    source: Optional[str] = Field(None, max_length=80, examples=["example-news.com"])
    log: bool = Field(True, description="Store the prediction in the data warehouse")


class Term(BaseModel):
    term: str
    weight: float


class ModelPrediction(BaseModel):
    model_config = ConfigDict(protected_namespaces=())
    model: str
    model_label: str
    vectorizer: str
    label: Literal["FAKE", "REAL"]
    fake_probability: float
    real_probability: float
    confidence: float
    processing_time_ms: float
    top_fake_terms: List[Term]
    top_real_terms: List[Term]
    known_terms: int
    warehouse_id: Optional[int] = None


class PredictResponse(BaseModel):
    text_hash: str
    consensus: Dict
    results: List[ModelPrediction]
    models_agree: Optional[bool] = None
    lexical_features: Dict[str, float]
    preprocessing_steps: List[Dict]
    warning: Optional[str] = None
