from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.model_service import ModelService
from app.schemas import BatchPredictRequest, CompareRequest, PredictRequest


ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "app" / "static"
service = ModelService(ROOT)

app = FastAPI(
    title="ViHOS Contextual API",
    version="2.0.0",
    description="Phat hien va dinh vi cum tu thu ghet/xuc pham tieng Viet.",
)
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(STATIC / "index.html")


@app.get("/api/health")
def health():
    available = service.available_models()
    return {"status": "ok", "available_models": available, "ready": bool(available)}


@app.get("/api/model-info")
def model_info():
    metrics_path = ROOT / "outputs" / "model_comparison.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else None
    return {"available_models": service.available_models(), "metrics": metrics}


@app.post("/api/predict")
def predict(request: PredictRequest):
    try:
        return service.predict(request.text, request.model)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/predict-batch")
def predict_batch(request: BatchPredictRequest):
    try:
        return {
            "model": request.model,
            "results": service.predict_batch(request.texts, request.model),
        }
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/compare")
def compare(request: CompareRequest):
    return {"text": request.text, "results": service.compare(request.text)}
