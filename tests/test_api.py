from fastapi.testclient import TestClient
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.main import app
import io

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"

def test_predict_churn():
    data = {
        "gender": 0,
        "SeniorCitizen": 0,
        "Partner": 1,
        "Dependents": 0,
        "tenure": 12,
        "PhoneService": 1,
        "MultipleLines": 0,
        "InternetService": 1,
        "OnlineSecurity": 0,
        "OnlineBackup": 0,
        "DeviceProtection": 0,
        "TechSupport": 0,
        "StreamingTV": 0,
        "StreamingMovies": 0,
        "Contract": 0,
        "PaperlessBilling": 1,
        "PaymentMethod": 2,
        "MonthlyCharges": 70.5,
        "TotalCharges": 840.0
    }
    response = client.post("/predict-churn", json=data)
    assert response.status_code == 200
    result = response.json()
    assert "churn_probability" in result
    assert "risk_level" in result
    assert result["risk_level"] in ["LOW", "MEDIUM", "HIGH"]
    assert 0 <= result["churn_probability"] <= 1

def test_explain():
    data = {
        "gender": 0,
        "SeniorCitizen": 0,
        "Partner": 1,
        "Dependents": 0,
        "tenure": 12,
        "PhoneService": 1,
        "MultipleLines": 0,
        "InternetService": 1,
        "OnlineSecurity": 0,
        "OnlineBackup": 0,
        "DeviceProtection": 0,
        "TechSupport": 0,
        "StreamingTV": 0,
        "StreamingMovies": 0,
        "Contract": 0,
        "PaperlessBilling": 1,
        "PaymentMethod": 2,
        "MonthlyCharges": 70.5,
        "TotalCharges": 840.0
    }
    response = client.post("/explain", json=data)
    assert response.status_code == 200
    result = response.json()
    assert "top_factors" in result
    assert len(result["top_factors"]) == 5

def test_model_info():
    response = client.get("/model-info")
    assert response.status_code == 200
    result = response.json()
    assert "model_type" in result
    assert "features" in result

def test_metrics():
    response = client.get("/metrics")
    assert response.status_code == 200

def test_analytics():
    response = client.get("/analytics")
    assert response.status_code == 200

def test_invalid_input():
    data = {
        "gender": 5,
        "SeniorCitizen": 0
    }
    response = client.post("/predict-churn", json=data)
    assert response.status_code == 422

def test_batch_prediction():
    csv_content = """gender,SeniorCitizen,Partner,Dependents,tenure,PhoneService,MultipleLines,InternetService,OnlineSecurity,OnlineBackup,DeviceProtection,TechSupport,StreamingTV,StreamingMovies,Contract,PaperlessBilling,PaymentMethod,MonthlyCharges,TotalCharges
0,0,1,0,12,1,0,1,0,0,0,0,0,0,0,1,2,70.5,840.0
1,1,0,0,24,1,1,2,1,1,1,1,1,1,2,0,3,85.0,2040.0"""
    
    files = {"file": ("test.csv", io.BytesIO(csv_content.encode()), "text/csv")}
    response = client.post("/predict-batch", files=files)
    assert response.status_code == 200
    assert response.headers["content-type"] == "text/csv; charset=utf-8"

print("All tests passed!")