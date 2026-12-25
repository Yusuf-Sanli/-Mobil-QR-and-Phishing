from contextlib import asynccontextmanager
import os
import sys
import time
from typing import Dict, List

import joblib
import numpy as np
import pandas as pd
import shap
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from oznitelik_cikarici import FEATURE_META_TR, extract_url_features

MODEL_PATH = os.path.join(BASE_DIR, "kayitli_modeller", "oltalama_modeli.joblib")
DECISION_THRESHOLD = 0.50


class AnalyzeRequest(BaseModel):
    url: str = Field(..., min_length=1, max_length=2048, description="Analiz edilecek URL")
    check_redirects: bool = Field(
        default=False,
        description="Varsayılan False (baseline model redirect_count=0 ile eğitildi).",
    )

    @field_validator("url")
    @classmethod
    def validate_non_empty_url(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("URL boş olamaz.")
        return cleaned


class ShapReason(BaseModel):
    feature: str
    value: float
    value_display: str
    shap_contribution: float
    effect: str
    explanation_tr: str


class AnalyzeResponse(BaseModel):
    url: str
    prediction: int
    label_tr: str
    risk_level_tr: str
    risk_percent: float
    threshold: float
    check_redirects_used: bool
    top_risk_factors: List[ShapReason]
    top_safe_factors: List[ShapReason]
    features: Dict[str, float]
    latency_ms: float


def get_positive_shap_values(explainer: shap.TreeExplainer, X_sample: pd.DataFrame) -> np.ndarray:
    shap_vals = explainer.shap_values(X_sample)
    if isinstance(shap_vals, list):
        return np.asarray(shap_vals[1])[0]
    shap_arr = np.asarray(shap_vals)
    if shap_arr.ndim == 3:
        return shap_arr[0, :, 1]
    if shap_arr.ndim == 2:
        return shap_arr[0]
    return shap_arr


def format_shap_reason(feature_name: str, feature_value: float, shap_val: float) -> ShapReason:
    label, val_fmt = FEATURE_META_TR.get(feature_name, (feature_name, lambda v: f"{v:.4f}"))
    val_display = val_fmt(feature_value)
    effect = "risk_artirdi" if shap_val > 0 else "risk_azaltti"
    effect_tr = "Riski artırdı" if shap_val > 0 else "Riski azalttı"
    return ShapReason(
        feature=feature_name,
        value=round(float(feature_value), 4),
        value_display=val_display,
        shap_contribution=round(float(shap_val), 4),
        effect=effect,
        explanation_tr=f"{label} ({val_display}) — {effect_tr}",
    )


def get_risk_level_tr(risk_prob: float) -> str:
    if risk_prob >= 0.75:
        return "YÜKSEK RİSK"
    if risk_prob >= 0.50:
        return "ORTA-YÜKSEK RİSK"
    if risk_prob >= 0.30:
        return "ORTA RİSK (DİKKAT)"
    return "DÜŞÜK RİSK"


def load_model_bundle(model_path: str) -> dict:
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model dosyası bulunamadı: {model_path}. Önce model_egitimi.py dosyasını çalıştırın."
        )
    bundle = joblib.load(model_path)
    if not isinstance(bundle, dict) or "model" not in bundle or "feature_names" not in bundle:
        raise ValueError("Model paketi beklenen {'model', 'feature_names'} yapısında değil.")
    model = bundle["model"]
    feature_names = list(bundle["feature_names"])
    explainer = shap.TreeExplainer(model)
    return {"model": model, "feature_names": feature_names, "explainer": explainer}


@asynccontextmanager
async def lifespan(app: FastAPI):
    bundle = load_model_bundle(MODEL_PATH)
    app.state.model = bundle["model"]
    app.state.feature_names = bundle["feature_names"]
    app.state.explainer = bundle["explainer"]
    yield


app = FastAPI(
    title="QR Phishing Shield API",
    description="Oltalama URL tespiti ve SHAP tabanlı açıklanabilir risk analizi servisi.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health_check():
    model = getattr(app.state, "model", None)
    feature_names = getattr(app.state, "feature_names", None)
    if model is None or not feature_names:
        raise HTTPException(status_code=503, detail="Model henüz yüklenmedi.")
    return {
        "status": "ok",
        "model_loaded": True,
        "model_type": type(model).__name__,
        "feature_count": len(feature_names),
        "threshold": DECISION_THRESHOLD,
    }


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze_url(payload: AnalyzeRequest):
    model = getattr(app.state, "model", None)
    feature_names = getattr(app.state, "feature_names", None)
    explainer = getattr(app.state, "explainer", None)
    if model is None or not feature_names or explainer is None:
        raise HTTPException(status_code=503, detail="Model servisi hazır değil.")

    start_time = time.perf_counter()

    features = extract_url_features(payload.url, check_redirects=payload.check_redirects)
    ordered_row = {fn: float(features[fn]) for fn in feature_names}
    X_sample = pd.DataFrame([ordered_row], columns=feature_names)

    risk_prob = float(model.predict_proba(X_sample)[0][1])
    pred = int(risk_prob >= DECISION_THRESHOLD)
    shap_values = get_positive_shap_values(explainer, X_sample)

    contribs = [(fn, float(ordered_row[fn]), float(sv)) for fn, sv in zip(feature_names, shap_values)]
    top_pos = [c for c in sorted(contribs, key=lambda x: x[2], reverse=True) if c[2] > 0.005][:3]
    top_neg = [c for c in sorted(contribs, key=lambda x: x[2]) if c[2] < -0.005][:2]

    latency_ms = round((time.perf_counter() - start_time) * 1000, 2)

    return AnalyzeResponse(
        url=payload.url,
        prediction=pred,
        label_tr="Oltalama/Zararlı" if pred == 1 else "Güvenli",
        risk_level_tr=get_risk_level_tr(risk_prob),
        risk_percent=round(risk_prob * 100, 2),
        threshold=DECISION_THRESHOLD,
        check_redirects_used=payload.check_redirects,
        top_risk_factors=[format_shap_reason(fn, val, sv) for fn, val, sv in top_pos],
        top_safe_factors=[format_shap_reason(fn, val, sv) for fn, val, sv in top_neg],
        features=ordered_row,
        latency_ms=latency_ms,
    )


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8000)
