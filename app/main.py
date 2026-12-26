"""OIP v2 HTTP-эндпоинты для сервиса fraud-детекции (ансамбль 4 ONNX-моделей)."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import List

import numpy as np
from fastapi import FastAPI, HTTPException

from .schemas import (
    InferenceRequest, InferenceResponse, OutputTensor,
    ModelMetadata, TensorSpec,
)
from .model import FraudModel



import math
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse



import pg8000.native

def load_features_from_db(tx_id: str):
    conn = pg8000.native.Connection(
        user=os.getenv("user"),
        password=os.getenv("password"),
        host=os.getenv("host"),
        port=int(os.getenv("port", "5432")),
        database=os.getenv("dbname"),
    )
    try:
        rows = conn.run(
            "SELECT * FROM transactions WHERE id = :id", id=tx_id
        )
        if not rows:
            return None
        row = rows[0]
        # порядок колонок = порядок feature_names.json (21 признак)
        return [float(x) for x in row[1:22]]
    finally:
        conn.close()


MODEL_NAME = os.getenv("MODEL_NAME", "fraud-ensemble")
MODEL_VERSION = os.getenv("MODEL_VERSION", "1.0.0")
MODEL_PATH = os.getenv("MODEL_PATH", "models")

N_RAW_FEATURES = 21
MAX_BATCH = 1

OUTPUT_SPECS = [
    {"name": "label", "datatype": "INT64", "shape": [-1]},
    {"name": "probabilities", "datatype": "FP32", "shape": [-1, 2]},
]


class _State:
    model: FraudModel | None = None
    ready: bool = False


state = _State()


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        state.model = FraudModel(MODEL_PATH)
        state.ready = True
        print(f"[startup] model '{MODEL_NAME}' v{MODEL_VERSION} loaded from {MODEL_PATH}")
        print(f"[startup] ensemble: {[f for f, _, _ in state.model.model_sessions]}")
    except Exception as e:
        state.ready = False
        print(f"[startup] model load failed: {e}")
    yield


app = FastAPI(title="Fraud Inference Service (OIP v2)", lifespan=lifespan)

@app.get("/v2")
def server_metadata():
    return {"name": "fraud-inference-service", "version": "1.0.0", "extensions": []}


@app.get("/v2/models/{model_name}/ready")
def model_ready(model_name: str):
    if model_name != MODEL_NAME:
        raise HTTPException(status_code=404, detail=f"model '{model_name}' not found")
    if not state.ready:
        raise HTTPException(status_code=503, detail="model not ready")
    return {"name": MODEL_NAME, "ready": True}


@app.get("/v2/health/live")
def health_live():
    return {"status": "ok"}


@app.get("/v2/health/ready")
def health_ready():
    if not state.ready:
        raise HTTPException(status_code=503, detail="model not loaded")
    return {"status": "ready"}


@app.get("/v2/models/{model_name}")
def model_metadata(model_name: str):
    if model_name != MODEL_NAME:
        raise HTTPException(status_code=404, detail=f"model '{model_name}' not found")
    return ModelMetadata(
        name=MODEL_NAME,
        versions=[MODEL_VERSION],
        platform="onnx",
        inputs=[TensorSpec(name="input", datatype="FP32", shape=[1, N_RAW_FEATURES])],
        outputs=[TensorSpec(**spec) for spec in OUTPUT_SPECS],
    )


@app.post("/v2/models/{model_name}/infer")
def infer(model_name: str, req: InferenceRequest):
    if model_name != MODEL_NAME:
        raise HTTPException(status_code=404, detail=f"model '{model_name}' not found")
    if not state.ready or state.model is None:
        raise HTTPException(status_code=503, detail="model not ready")

    if len(req.inputs) != 1:
        raise HTTPException(status_code=400, detail="exactly one input tensor required")

    t = req.inputs[0]

    if t.name != "input":
        raise HTTPException(
            status_code=400,
            detail=f"unknown input name '{t.name}', expected 'input'",
        )

    if len(t.shape) != 2:
        raise HTTPException(
            status_code=400,
            detail=f"shape must be 2D [batch, {N_RAW_FEATURES}], got {t.shape}",
        )

    if t.shape[-1] != N_RAW_FEATURES:
        raise HTTPException(
            status_code=400,
            detail=f"last dimension must be {N_RAW_FEATURES}, got {t.shape}",
        )

    batch = t.shape[0]
    if batch <= 0:
        raise HTTPException(status_code=400, detail="batch size must be positive")
    if batch > MAX_BATCH:
        raise HTTPException(
            status_code=400,
            detail=f"batch size {batch} exceeds maximum {MAX_BATCH}",
        )

    if req.id:
        feats = load_features_from_db(req.id)
        if feats is None:
            raise HTTPException(status_code=404, detail=f"transaction '{req.id}' not found")
        x = np.asarray(feats, dtype=np.float32).reshape(1, N_RAW_FEATURES)
    else:
        try:
            x = np.asarray(t.data, dtype=np.float32).reshape(batch, N_RAW_FEATURES)
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"invalid input data: {e}")

    if not np.all(np.isfinite(x)):
        raise HTTPException(status_code=422, detail="input contains NaN or Inf")

    try:
        result = state.model.predict(x)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"inference failed: {e}")

    label = np.asarray(result["label"], dtype=np.int64).ravel()
    probs = np.asarray(result["probabilities"], dtype=np.float32)
    if probs.ndim == 1:
        probs = probs.reshape(-1, 1)

    out_tensors = [
        OutputTensor(
            name="label",
            shape=list(label.shape),
            datatype="INT64",
            data=label.tolist(),
        ),
        OutputTensor(
            name="probabilities",
            shape=list(probs.shape),
            datatype="FP32",
            data=probs.ravel().tolist(),
        ),
    ]

    return InferenceResponse(
        model_name=MODEL_NAME,
        model_version=MODEL_VERSION,
        id=req.id,
        outputs=out_tensors,
    )

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request, exc):
    safe_errors = []
    for err in exc.errors():
        safe_err = {
            "loc": list(err.get("loc", [])),
            "msg": str(err.get("msg", "")),
            "type": str(err.get("type", "")),
        }
        safe_errors.append(safe_err)
    return JSONResponse(status_code=422, content={"detail": safe_errors})