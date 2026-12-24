# 🎯 Customer Churn Prediction API
Machine learning API for predicting customer churn with explainability and interactive dashboard.
Interactive Dashboard

Real-time churn predictions
Risk level visualization
Feature importance analysis
Batch processing

API Documentation

Auto-generated Swagger UI at /docs
Complete endpoint documentation

## 🚀 Features
Core ML Capabilities

XGBoost classifier, 79.4% accuracy in the reported evaluation
SHAP Explainability - understand why customers churn
Risk Stratification - LOW/MEDIUM/HIGH risk levels
Confidence Scoring - prediction reliability

API Endpoints

POST /predict-churn - Single customer prediction
POST /predict-batch - Bulk CSV processing
POST /explain - Feature importance analysis
GET /metrics - Model performance metrics
GET /analytics - Usage statistics
GET /health - System health check

Web Interface

Interactive form for predictions
Real-time visualization with Chart.js
Batch file upload
Analytics dashboard

Production Features

Input validation with Pydantic
Error handling and logging
CORS middleware
Prediction history tracking
CSV export functionality

## 📊 Model Performance

Accuracy: 79.4%
Features: 19 customer attributes
Algorithm: XGBoost with StandardScaler preprocessing
Explainability: SHAP TreeExplainer

## 🛠️ Tech Stack

Framework: FastAPI
ML: XGBoost, scikit-learn, SHAP
Data: Pandas, NumPy
Frontend: HTML/CSS/JavaScript, TailwindCSS, Chart.js
Deployment: Docker, Uvicorn

## 📦 Installation
Local Setup
```bash
# Clone repository
git clone https://github.com/louatiaminn/churn-api.git
cd churn-api

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Train model
python notebooks/train.py

# Run API
uvicorn src.main:app --reload
```

Docker Setup
```bash
# Build image
docker build -t churn-api .

# Run container
docker run -p 8000:8000 churn-api
```

Access at http://localhost:8000
## 📖 API Usage
Single Prediction
```python
import requests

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

response = requests.post("http://localhost:8000/predict-churn", json=data)
print(response.json())
```

Response:
```json
{
  "churn_probability": 0.613,
  "will_churn": true,
  "risk_level": "MEDIUM",
  "confidence": 0.613,
  "recommendations": [
    "Offer 1-year contract with 15% discount",
    "Provide loyalty bonus after 6 months",
    "Offer 3 months free premium tech support"
  ],
  "timestamp": "2026-01-21T14:30:00"
}
```

Batch Prediction
```bash
curl -X POST "http://localhost:8000/predict-batch" \
  -F "file=@customers.csv" \
  -o predictions.csv
```

Explainability
```python
response = requests.post("http://localhost:8000/explain", json=data)
print(response.json()["top_factors"])
```
## 🧪 Testing
```bash
# Run tests
pytest tests/test_api.py -v

# Expected output
test_health PASSED
test_predict_churn PASSED
test_explain PASSED
test_model_info PASSED
test_metrics PASSED
test_analytics PASSED
test_invalid_input PASSED
test_batch_prediction PASSED
```

## 📁 Project Structure
```text
churn-api/
├── data/
│   └── telco.csv              # Dataset
├── models/
│   ├── model.pkl              # Trained XGBoost
│   ├── scaler.pkl             # StandardScaler
│   └── features.pkl           # Feature names
├── notebooks/
│   └── train.py               # Model training
├── src/
│   └── main.py                # FastAPI app
├── static/
│   └── index.html             # Frontend
├── tests/
│   └── test_api.py            # Unit tests
├── Dockerfile
├── requirements.txt
└── README.md
```

## 🔧 Configuration
Environment Variables
```bash
MODEL_PATH=models/model.pkl
SCALER_PATH=models/scaler.pkl
LOG_LEVEL=INFO
```

## 🚀 Deployment
Render
```bash
# Connect GitHub repo to Render
# Auto-deploys on push
```

Railway
```bash
railway init
railway up
```

Heroku
```bash
heroku create churn-api
git push heroku main
```
## 📊 Feature Encoding
FeatureValuesDescriptiongender0-10=Female, 1=MaleContract0-20=Month-to-month, 1=One year, 2=Two yearInternetService0-20=No, 1=DSL, 2=Fiber opticPaymentMethod0-3Payment type
## 🤝 Contributing

Fork repository
Create feature branch (git checkout -b feature/AmazingFeature)
Commit changes (git commit -m 'Add AmazingFeature')
Push to branch (git push origin feature/AmazingFeature)
Open Pull Request

## 📝 License
MIT License. A LICENSE file still needs to be added to this repository.
## 👨‍💻 Author
Mohamed Amine Loueti

GitHub: @louatiaminn
LinkedIn: https://www.linkedin.com/in/mohamed-amine-loueti/
Email: louetimohamedamine@gmail.com

## 🙏 Acknowledgments

Dataset: IBM Telco Customer Churn
Framework: FastAPI
ML Library: XGBoost
Explainability: SHAP


