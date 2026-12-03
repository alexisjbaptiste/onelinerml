"""Prediction API: GET /health, POST /predict. Needs: pip install onelinerml[serve]"""
import os
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Union

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel


class PredictRequest(BaseModel):
    data: Union[List[Dict[str, Any]], Dict[str, Any]]


def create_app(model=None):
    """FastAPI app for a Model. With no model, loads $ONELINERML_MODEL_PATH (default model.joblib)."""
    state = {"model": model}

    @asynccontextmanager
    async def lifespan(app):
        if state["model"] is None:
            from onelinerml.core import load
            state["model"] = load(os.getenv("ONELINERML_MODEL_PATH", "model.joblib"))
        yield

    app = FastAPI(title="OneLinerML", lifespan=lifespan)

    @app.get("/health")
    async def health():
        m = state["model"]
        return {"status": "ok", "model": type(m.estimator).__name__ if m else None}

    @app.post("/predict")
    async def predict(req: PredictRequest):
        m = state["model"]
        if m is None:
            raise HTTPException(status_code=503, detail="No model loaded")
        rows = [req.data] if isinstance(req.data, dict) else req.data
        try:
            return {"predictions": m.predict(rows).tolist()}
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e))

    return app


# For `uvicorn onelinerml.api:app` with ONELINERML_MODEL_PATH set
app = create_app()
