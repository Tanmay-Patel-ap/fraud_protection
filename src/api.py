import json
import math
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from src.config import MODEL_PATH, MODEL_VERSION, NUMERIC_COLS, TEXT_MODEL_PATH
from src.file_parser import parse_uploaded_file

UI_PATH = Path(__file__).resolve().parent / "ui" / "index.html"
STATE: dict[str, Any] = {}
MAX_BATCH_ROWS = 100


class FeatureContribution(BaseModel):
    feature: str
    contribution: float


class AnalyzeRequest(BaseModel):
    input: str | dict[str, Any]


class FileAnalyzeRequest(BaseModel):
    filename: str
    content_base64: str


class AnalyzeResponse(BaseModel):
    verdict: str
    is_fraud: bool
    fraud_probability: float
    confidence: float
    risk_level: str
    fraud_type: str
    closest_type: str
    fraud_type_confidence: float
    type_breakdown: dict[str, float]
    threshold: float
    dim_reduction: str
    top_reasons: list[FeatureContribution]


def classify_risk(probability: float, threshold: float) -> str:
    if probability >= threshold:
        return "high"
    if probability >= threshold * 0.6:
        return "medium"
    return "low"


def type_probs_to_dict(probs: np.ndarray, classes: list[str]) -> tuple[str, float, dict[str, float]]:
    row = np.asarray(probs, dtype=float).reshape(-1)
    best_idx = int(np.argmax(row))
    breakdown = {cls: round(float(row[i]), 5) for i, cls in enumerate(classes)}
    return classes[best_idx], round(float(row[best_idx]), 5), breakdown


def parse_record_input(raw_input: str | dict[str, Any]) -> dict[str, Any] | None:
    if isinstance(raw_input, dict):
        return raw_input
    stripped = raw_input.strip()
    if stripped.startswith("{") and stripped.endswith("}"):
        try:
            parsed = json.loads(stripped)
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def normalize_record(payload: dict[str, Any], base_features: list[str]) -> dict[str, Any]:
    numeric_set = set(NUMERIC_COLS)
    cleaned: dict[str, Any] = {}
    for col in base_features:
        val = payload[col]
        if col in numeric_set:
            if val is None or val == "":
                cleaned[col] = float("nan")
                continue
            try:
                num = float(val)
            except (TypeError, ValueError) as exc:
                raise HTTPException(status_code=422, detail=f"Field '{col}' must be numeric.") from exc
            if not math.isfinite(num):
                raise HTTPException(status_code=422, detail=f"Field '{col}' must be finite.")
            cleaned[col] = num
        else:
            cleaned[col] = None if val is None else str(val)
    return cleaned


def build_response(
    probability: float,
    threshold: float,
    closest_type: str,
    type_conf: float,
    breakdown: dict[str, float],
    dim_reduction: str,
    reasons: list[dict],
) -> AnalyzeResponse:
    if not math.isfinite(probability):
        raise HTTPException(status_code=422, detail="Non-finite fraud probability.")
    is_fraud = probability >= threshold
    confidence = probability if is_fraud else (1.0 - probability)
    return AnalyzeResponse(
        verdict="FRAUD" if is_fraud else "SAFE",
        is_fraud=is_fraud,
        fraud_probability=round(probability, 6),
        confidence=round(float(confidence), 6),
        risk_level=classify_risk(probability, threshold),
        fraud_type=closest_type if is_fraud else "none",
        closest_type=closest_type,
        fraud_type_confidence=type_conf,
        type_breakdown=breakdown,
        threshold=threshold,
        dim_reduction=dim_reduction,
        top_reasons=[FeatureContribution(**item) for item in reasons],
    )


def analyze_text(text: str) -> AnalyzeResponse:
    artifact = STATE.get("text_artifact")
    if not artifact:
        raise HTTPException(status_code=503, detail="Text model not ready. Run python build.py.")
    cleaned = text.strip()
    if not cleaned:
        raise HTTPException(status_code=422, detail="Input cannot be empty.")

    vectorizer, svd = artifact["vectorizer"], artifact["svd"]
    tfidf_vec = vectorizer.transform([cleaned])
    reduced = svd.transform(tfidf_vec)
    probability = float(artifact["model"].predict_proba(reduced)[0, 1])

    type_classes = artifact["type_classes"]
    type_model = artifact.get("type_model")
    if type_model is not None and len(type_classes) >= 2:
        closest_type, type_conf, breakdown = type_probs_to_dict(type_model.predict_proba(reduced)[0], type_classes)
    else:
        closest_type, type_conf, breakdown = type_classes[0], 1.0, {type_classes[0]: 1.0}

    raw_reasons = artifact["model"].explain_row(
        reduced[0],
        list(vectorizer.get_feature_names_out()),
        top_k=8,
        raw_input=tfidf_vec.toarray()[0],
        projection=svd.components_,
    )
    present_reasons = [item for item in raw_reasons if abs(item["contribution"]) > 0.0][:6]
    var_pct = artifact.get("svd_variance", 0.0) * 100
    dim_info = f"TruncatedSVD: {tfidf_vec.shape[1]} -> {reduced.shape[1]} dims ({var_pct:.1f}% variance)"
    return build_response(probability, float(artifact["threshold"]), closest_type, type_conf, breakdown, dim_info, present_reasons)


def analyze_record(payload: dict[str, Any]) -> AnalyzeResponse:
    artifact = STATE.get("artifact")
    if not artifact:
        raise HTTPException(status_code=503, detail="Tabular model not ready. Run python build.py.")

    required = artifact["features"]
    base_features = [col for col in required if col != "domain"]
    missing = [col for col in base_features if col not in payload]
    if missing:
        raise HTTPException(status_code=422, detail=f"Missing required record fields: {missing}.")
    row_dict = normalize_record(payload, base_features)

    type_classes = artifact["type_classes"]
    type_model, type_prep = artifact.get("type_model"), artifact.get("type_preprocessor")
    try:
        if type_model is not None and type_prep is not None:
            base_frame = pd.DataFrame([{col: row_dict[col] for col in base_features}])
            type_vec = type_prep.transform(base_frame)
            closest_type, type_conf, breakdown = type_probs_to_dict(type_model.predict_proba(type_vec)[0], type_classes)
            inferred_domain = closest_type.replace("_fraud", "")
        else:
            inferred_domain = str(payload.get("domain", artifact["domains"][0]))
            closest_type, type_conf, breakdown = f"{inferred_domain}_fraud", 1.0, {f"{inferred_domain}_fraud": 1.0}

        row_dict["domain"] = inferred_domain
        frame = pd.DataFrame([{col: row_dict[col] for col in required}])
        preprocessor = artifact["preprocessor"]
        transformed = preprocessor.transform(frame)
        probability = float(artifact["model"].predict_proba(transformed)[0, 1])
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"Invalid record values: {exc}") from exc

    threshold = float(artifact.get("thresholds", {}).get(inferred_domain, artifact["threshold"]))
    reasons = artifact["model"].explain_row(transformed[0], list(preprocessor.get_feature_names_out()), top_k=5)
    return build_response(probability, threshold, closest_type, type_conf, breakdown, "PCA (V1-V28 pre-reduced) + StandardScaler", reasons)


def run_item(item: str | dict[str, Any]) -> AnalyzeResponse:
    return analyze_record(item) if isinstance(item, dict) else analyze_text(item)


@asynccontextmanager
async def lifespan(_: FastAPI):
    STATE.clear()
    if MODEL_PATH.exists():
        STATE["artifact"] = joblib.load(MODEL_PATH)
    if TEXT_MODEL_PATH.exists():
        STATE["text_artifact"] = joblib.load(TEXT_MODEL_PATH)
    yield


app = FastAPI(title="Unified Fraud Detection System", version=MODEL_VERSION, lifespan=lifespan)


@app.get("/")
def serve_ui() -> FileResponse:
    return FileResponse(UI_PATH)


@app.get("/health")
def health() -> dict[str, Any]:
    artifact, text_artifact = STATE.get("artifact"), STATE.get("text_artifact")
    return {
        "status": "ok" if (artifact or text_artifact) else "model_missing",
        "version": MODEL_VERSION,
        "tabular_ready": bool(artifact),
        "text_ready": bool(text_artifact),
    }


@app.get("/info")
def info() -> dict[str, Any]:
    artifact, text_artifact = STATE.get("artifact"), STATE.get("text_artifact")
    return {
        "version": MODEL_VERSION,
        "tabular": {
            "algorithm": artifact["algorithm"],
            "domains": artifact["domains"],
            "type_accuracy": artifact.get("type_accuracy"),
            "thresholds": artifact.get("thresholds", {}),
            "metrics": artifact["metrics"],
        } if artifact else None,
        "text": {
            "algorithm": text_artifact["algorithm"],
            "sources": text_artifact["sources"],
            "svd_variance": text_artifact.get("svd_variance"),
            "type_accuracy": text_artifact.get("type_accuracy"),
            "threshold": text_artifact["threshold"],
            "metrics": text_artifact["metrics"],
        } if text_artifact else None,
    }


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(request: AnalyzeRequest) -> AnalyzeResponse:
    record = parse_record_input(request.input)
    if record is not None:
        return analyze_record(record)
    if not isinstance(request.input, str):
        raise HTTPException(status_code=422, detail="Input must be text or a JSON record.")
    return analyze_text(request.input)


@app.post("/analyze/file")
def analyze_file(request: FileAnalyzeRequest) -> dict[str, Any]:
    try:
        items = parse_uploaded_file(request.filename, request.content_base64)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if not items:
        raise HTTPException(status_code=422, detail="No valid items found in file.")
    truncated = len(items) > MAX_BATCH_ROWS
    sliced = items[:MAX_BATCH_ROWS]
    if len(sliced) == 1:
        return {"mode": "single", "filename": request.filename, "result": run_item(sliced[0]).model_dump()}
    results = [{**run_item(item).model_dump(), "row": idx} for idx, item in enumerate(sliced, start=1)]
    fraud_count = sum(1 for r in results if r["is_fraud"])
    return {
        "mode": "batch",
        "filename": request.filename,
        "total": len(results),
        "truncated": truncated,
        "fraud_count": fraud_count,
        "safe_count": len(results) - fraud_count,
        "results": results,
    }
