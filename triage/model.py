"""Training, evaluation, persistence and inference."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from .data import generate_tickets
from .text import clean_text, detect_priority

CONFIDENCE_THRESHOLD = 0.5


def build_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2), min_df=1, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=1000, C=5.0)),
    ])


@dataclass
class TrainResult:
    pipeline: Pipeline
    metrics: dict


def train(texts: list[str] | None = None, labels: list[str] | None = None,
          test_size: float = 0.2, seed: int = 0) -> TrainResult:
    if texts is None or labels is None:
        texts, labels = generate_tickets()
    if len(texts) != len(labels):
        raise ValueError("texts and labels must have the same length")
    if len(set(labels)) < 2:
        raise ValueError("need at least two classes to train")
    x_tr, x_te, y_tr, y_te = train_test_split(texts, labels, test_size=test_size, random_state=seed, stratify=labels)
    pipe = build_pipeline().fit(x_tr, y_tr)
    pred = pipe.predict(x_te)
    metrics = {
        "accuracy": round(float(accuracy_score(y_te, pred)), 4),
        "n_train": len(x_tr),
        "n_test": len(x_te),
        "per_class": classification_report(y_te, pred, output_dict=True, zero_division=0),
    }
    return TrainResult(pipe, metrics)


def save(result: TrainResult, directory: str | Path) -> None:
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    joblib.dump(result.pipeline, d / "model.joblib")
    (d / "metrics.json").write_text(json.dumps(result.metrics, indent=2))


def load(directory: str | Path) -> Pipeline:
    p = Path(directory) / "model.joblib"
    if not p.exists():
        raise FileNotFoundError(f"no trained model at {p}; run `python -m triage.train`")
    return joblib.load(p)


def predict(pipe: Pipeline, text: str) -> dict:
    return predict_batch(pipe, [text])[0]


def predict_batch(pipe: Pipeline, texts: list[str]) -> list[dict]:
    proba = pipe.predict_proba(texts)
    classes = list(pipe.classes_)
    out = []
    for text, row in zip(texts, proba):
        i = int(row.argmax())
        conf = float(row[i])
        out.append({
            "category": classes[i],
            "confidence": round(conf, 4),
            "priority": detect_priority(text),
            "needs_review": conf < CONFIDENCE_THRESHOLD,
            "scores": {c: round(float(p), 4) for c, p in zip(classes, row)},
        })
    return out
