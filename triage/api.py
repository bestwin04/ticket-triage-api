"""FastAPI service. Model dir is read from TRIAGE_MODEL_DIR (default: models)."""
from __future__ import annotations

import json
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

from . import model as M

MAX_BATCH = 50
MAX_CHARS = 2000


class Ticket(BaseModel):
    text: str = Field(..., max_length=MAX_CHARS)

    @field_validator("text")
    @classmethod
    def not_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("text must not be blank")
        return v


class Batch(BaseModel):
    tickets: list[Ticket] = Field(..., min_length=1, max_length=MAX_BATCH)


def create_app(model_dir: str | None = None) -> FastAPI:
    app = FastAPI(title="Ticket Triage API", version="0.1.0")
    directory = Path(model_dir or os.environ.get("TRIAGE_MODEL_DIR", "models"))
    state: dict = {"pipe": None}

    def pipe():
        if state["pipe"] is None:
            try:
                state["pipe"] = M.load(directory)
            except FileNotFoundError as e:
                raise HTTPException(status_code=503, detail=str(e))
        return state["pipe"]

    @app.get("/health")
    def health():
        return {"status": "ok", "model_loaded": (directory / "model.joblib").exists()}

    @app.post("/predict")
    def predict(t: Ticket):
        return M.predict(pipe(), t.text)

    @app.post("/predict/batch")
    def predict_batch(b: Batch):
        return {"results": M.predict_batch(pipe(), [t.text for t in b.tickets])}

    @app.get("/model/info")
    def info():
        p = pipe()
        mp = directory / "metrics.json"
        metrics = json.loads(mp.read_text()) if mp.exists() else None
        return {"classes": list(p.classes_), "accuracy": metrics and metrics["accuracy"]}

    return app


app = create_app()
