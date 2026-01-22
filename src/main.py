from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field, validator
from typing import List, Optional
import joblib
import numpy as np
import pandas as pd
import shap
import io
import json
from datetime import datetime
from collections import defaultdict
import os

app = FastAPI(
    title="Churn Prediction API",
    description="Enterprise-grade customer churn prediction with explainability",
    version="2.0.0"
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = joblib.load('models/model.pkl')
scaler = joblib.load('models/scaler.pkl')
features = joblib.load('models/features.pkl')

prediction_history = []
api_stats = defaultdict(int)

class Customer(BaseModel):
    gender: int = Field(..., ge=0, le=1)
    SeniorCitizen: int = Field(..., ge=0, le=1)
    Partner: int = Field(..., ge=0, le=1)
    Dependents: int = Field(..., ge=0, le=1)
    tenure: int = Field(..., ge=0)
    PhoneService: int = Field(..., ge=0, le=1)
    MultipleLines: int = Field(..., ge=0, le=2)
    InternetService: int = Field(..., ge=0, le=2)
    OnlineSecurity: int = Field(..., ge=0, le=2)
    OnlineBackup: int = Field(..., ge=0, le=2)
    DeviceProtection: int = Field(..., ge=0, le=2)
    TechSupport: int = Field(..., ge=0, le=2)
    StreamingTV: int = Field(..., ge=0, le=2)
    StreamingMovies: int = Field(..., ge=0, le=2)
    Contract: int = Field(..., ge=0, le=2)
    PaperlessBilling: int = Field(..., ge=0, le=1)
    PaymentMethod: int = Field(..., ge=0, le=3)
    MonthlyCharges: float = Field(..., gt=0)
    TotalCharges: float = Field(..., ge=0)

@app.get("/")
async def root():
    with open('static/index.html', 'r') as f:
        return HTMLResponse(content=f.read())

@app.get("/health")
def health():
    api_stats["health_checks"] += 1
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "total_predictions": len(prediction_history),
        "api_calls": dict(api_stats)
    }

@app.post("/predict-churn")
def predict(customer: Customer):
    api_stats["predictions"] += 1
    data = np.array([[
        customer.gender, customer.SeniorCitizen, customer.Partner, customer.Dependents,
        customer.tenure, customer.PhoneService, customer.MultipleLines, customer.InternetService,
        customer.OnlineSecurity, customer.OnlineBackup, customer.DeviceProtection,
        customer.TechSupport, customer.StreamingTV, customer.StreamingMovies,
        customer.Contract, customer.PaperlessBilling, customer.PaymentMethod,
        customer.MonthlyCharges, customer.TotalCharges
    ]])
    data_scaled = scaler.transform(data)
    proba = float(model.predict_proba(data_scaled)[0][1])
    prediction = int(model.predict(data_scaled)[0])
    
    risk = "HIGH" if proba > 0.7 else "MEDIUM" if proba > 0.4 else "LOW"
    
    recommendations = []
    if customer.Contract == 0:
        recommendations.append("Offer 1-year contract with 15% discount")
    if customer.tenure < 12:
        recommendations.append("Provide loyalty bonus after 6 months")
    if customer.TechSupport == 0:
        recommendations.append("Offer 3 months free premium tech support")
    if customer.MonthlyCharges > 70:
        recommendations.append("Review pricing plan for cost optimization")
    if customer.InternetService == 2:
        recommendations.append("Upgrade to fiber optic for better service")
    
    result = {
        "churn_probability": round(proba, 3),
        "will_churn": bool(prediction),
        "risk_level": risk,
        "confidence": round(max(proba, 1-proba), 3),
        "recommendations": recommendations,
        "timestamp": datetime.now().isoformat()
    }
    
    prediction_history.append(result)
    
    return result

@app.post("/predict-batch")
async def predict_batch(file: UploadFile = File(...)):
    api_stats["batch_predictions"] += 1
    if not file.filename.endswith('.csv'):
        raise HTTPException(400, "Only CSV files accepted")
    
    contents = await file.read()
    df = pd.read_csv(io.BytesIO(contents))
    
    required_cols = ['gender', 'SeniorCitizen', 'Partner', 'Dependents', 'tenure',
                     'PhoneService', 'MultipleLines', 'InternetService', 'OnlineSecurity',
                     'OnlineBackup', 'DeviceProtection', 'TechSupport', 'StreamingTV',
                     'StreamingMovies', 'Contract', 'PaperlessBilling', 'PaymentMethod',
                     'MonthlyCharges', 'TotalCharges']
    
    missing = set(required_cols) - set(df.columns)
    if missing:
        raise HTTPException(400, f"Missing columns: {missing}")
    
    data_scaled = scaler.transform(df[required_cols].values)
    probabilities = model.predict_proba(data_scaled)[:, 1]
    predictions = model.predict(data_scaled)
    
    df['churn_probability'] = probabilities
    df['will_churn'] = predictions
    df['risk_level'] = pd.cut(probabilities, bins=[0, 0.4, 0.7, 1], labels=['LOW', 'MEDIUM', 'HIGH'])
    
    output = io.StringIO()
    df.to_csv(output, index=False)
    output.seek(0)
    
    return StreamingResponse(
        io.BytesIO(output.getvalue().encode()),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename=predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"}
    )

@app.post("/explain")
def explain(customer: Customer):
    api_stats["explanations"] += 1
    data = np.array([[
        customer.gender, customer.SeniorCitizen, customer.Partner, customer.Dependents,
        customer.tenure, customer.PhoneService, customer.MultipleLines, customer.InternetService,
        customer.OnlineSecurity, customer.OnlineBackup, customer.DeviceProtection,
        customer.TechSupport, customer.StreamingTV, customer.StreamingMovies,
        customer.Contract, customer.PaperlessBilling, customer.PaymentMethod,
        customer.MonthlyCharges, customer.TotalCharges
    ]])
    data_scaled = scaler.transform(data)
    
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(data_scaled)
    
    feature_impact = []
    for i, feat in enumerate(features):
        feature_impact.append({
            "feature": feat,
            "value": float(data[0][i]),
            "impact": round(float(shap_values[0][i]), 4),
            "impact_direction": "increases_churn" if shap_values[0][i] > 0 else "decreases_churn"
        })
    
    feature_impact.sort(key=lambda x: abs(x['impact']), reverse=True)
    
    return {
        "top_factors": feature_impact[:5],
        "all_factors": feature_impact,
        "base_value": float(explainer.expected_value)
    }

@app.get("/model-info")
def model_info():
    return {
        "model_type": "XGBoost Classifier",
        "features": features,
        "feature_count": len(features),
        "training_date": "2026-01-21",
        "version": "1.0.0"
    }

@app.get("/metrics")
def get_metrics():
    if not prediction_history:
        return {"message": "No predictions yet"}
    
    df = pd.DataFrame(prediction_history)
    
    return {
        "total_predictions": len(prediction_history),
        "average_churn_probability": float(df['churn_probability'].mean()),
        "risk_distribution": df['risk_level'].value_counts().to_dict(),
        "churn_rate": float(df['will_churn'].mean()) if 'will_churn' in df else 0,
        "recent_predictions": prediction_history[-10:]
    }

@app.get("/analytics")
def analytics():
    if not prediction_history:
        return {"message": "No data yet"}
    
    df = pd.DataFrame(prediction_history)
    
    mean_prob = float(df['churn_probability'].mean())
    median_prob = float(df['churn_probability'].median())
    std_prob = float(df['churn_probability'].std())
    
    if pd.isna(std_prob):
        std_prob = 0.0
    
    return {
        "summary": {
            "total": len(df),
            "high_risk": int((df['risk_level'] == 'HIGH').sum()),
            "medium_risk": int((df['risk_level'] == 'MEDIUM').sum()),
            "low_risk": int((df['risk_level'] == 'LOW').sum())
        },
        "statistics": {
            "mean_probability": round(mean_prob, 3),
            "median_probability": round(median_prob, 3),
            "std_probability": round(std_prob, 3)
        },
        "api_usage": dict(api_stats)
    }

@app.delete("/history")
def clear_history():
    global prediction_history
    count = len(prediction_history)
    prediction_history = []
    return {"message": f"Cleared {count} predictions"}

@app.get("/export-history")
def export_history():
    if not prediction_history:
        raise HTTPException(404, "No history to export")
    
    df = pd.DataFrame(prediction_history)
    output = io.StringIO()
    df.to_csv(output, index=False)
    output.seek(0)
    
    return StreamingResponse(
        io.BytesIO(output.getvalue().encode()),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=prediction_history.csv"}
    )