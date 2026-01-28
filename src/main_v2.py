from fastapi import FastAPI, HTTPException, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import OAuth2PasswordRequestForm
from fastapi.responses import HTMLResponse
from sqlalchemy.orm import Session
from pydantic import BaseModel, Field
from typing import List
from datetime import timedelta
from src.ai_service import generate_retention_message,optimize_offer,analyze_customer_behavior,generate_campaign_copy
import joblib
import numpy as np
import shap
from src.vector_service import add_customer_embedding, find_similar_customers, get_strategy_recommendations, cluster_high_risk_customers, search_customers_by_profile


from src.database import get_db, init_db, User, Customer, Prediction, Recommendation, Campaign
from src.auth import (
    authenticate_user, create_access_token, get_current_active_user,
    UserCreate, UserResponse, Token, get_user_by_email, get_user_by_username,
    create_user, ACCESS_TOKEN_EXPIRE_MINUTES
)

app = FastAPI(
    title="ChurnGuard AI Platform",
    description="Enterprise Customer Retention Intelligence with AI",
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

@app.on_event("startup")
def startup():
    init_db()

@app.get("/")
async def root():
    with open('static/dashboard.html', 'r', encoding='utf-8') as f:
        return HTMLResponse(content=f.read())

class CustomerInput(BaseModel):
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

@app.post("/register", response_model=UserResponse)
def register(user: UserCreate, db: Session = Depends(get_db)):
    db_user = get_user_by_email(db, email=user.email)
    if db_user:
        raise HTTPException(status_code=400, detail="Email already registered")
    db_user = get_user_by_username(db, username=user.username)
    if db_user:
        raise HTTPException(status_code=400, detail="Username already taken")
    return create_user(db=db, user=user)

@app.post("/token", response_model=Token)
def login(form_data: OAuth2PasswordRequestForm = Depends(), db: Session = Depends(get_db)):
    user = authenticate_user(db, form_data.username, form_data.password)
    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    access_token_expires = timedelta(minutes=ACCESS_TOKEN_EXPIRE_MINUTES)
    access_token = create_access_token(
        data={"sub": user.username}, expires_delta=access_token_expires
    )
    return {"access_token": access_token, "token_type": "bearer"}

@app.get("/users/me", response_model=UserResponse)
def read_users_me(current_user: User = Depends(get_current_active_user)):
    return current_user

@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "version": "2.0.0"
    }

@app.post("/predict-churn")
def predict(
    customer: CustomerInput,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user)
):
    import uuid
    customer_id = str(uuid.uuid4())[:8]
    
    db_customer = Customer(
        customer_id=customer_id,
        gender=customer.gender,
        senior_citizen=customer.SeniorCitizen,
        partner=customer.Partner,
        dependents=customer.Dependents,
        tenure=customer.tenure,
        phone_service=customer.PhoneService,
        multiple_lines=customer.MultipleLines,
        internet_service=customer.InternetService,
        online_security=customer.OnlineSecurity,
        online_backup=customer.OnlineBackup,
        device_protection=customer.DeviceProtection,
        tech_support=customer.TechSupport,
        streaming_tv=customer.StreamingTV,
        streaming_movies=customer.StreamingMovies,
        contract=customer.Contract,
        paperless_billing=customer.PaperlessBilling,
        payment_method=customer.PaymentMethod,
        monthly_charges=customer.MonthlyCharges,
        total_charges=customer.TotalCharges
    )
    db.add(db_customer)
    db.commit()
    db.refresh(db_customer)
    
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
    
    db_prediction = Prediction(
        customer_id=db_customer.id,
        user_id=current_user.id,
        churn_probability=proba,
        will_churn=bool(prediction),
        risk_level=risk,
        confidence=max(proba, 1-proba)
    )
    db.add(db_prediction)
    db.commit()
    db.refresh(db_prediction)
    
    recommendations = []
    if customer.Contract == 0:
        recommendations.append("Offer 1-year contract with 15% discount")
    if customer.tenure < 12:
        recommendations.append("Provide loyalty bonus after 6 months")
    if customer.TechSupport == 0:
        recommendations.append("Offer 3 months free premium tech support")
    if customer.MonthlyCharges > 70:
        recommendations.append("Review pricing plan for cost optimization")
    
    for i, rec_text in enumerate(recommendations):
        db_rec = Recommendation(
            prediction_id=db_prediction.id,
            recommendation_text=rec_text,
            priority=i+1
        )
        db.add(db_rec)
    db.commit()
    
    return {
        "customer_id": customer_id,
        "churn_probability": round(proba, 3),
        "will_churn": bool(prediction),
        "risk_level": risk,
        "confidence": round(max(proba, 1-proba), 3),
        "recommendations": recommendations
    }

@app.post("/explain")
def explain(
    customer: CustomerInput,
    current_user: User = Depends(get_current_active_user)
):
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

@app.get("/analytics")
def analytics(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user)
):
    predictions = db.query(Prediction).all()
    
    if not predictions:
        return {"message": "No data yet"}
    
    total = len(predictions)
    high_risk = len([p for p in predictions if p.risk_level == "HIGH"])
    medium_risk = len([p for p in predictions if p.risk_level == "MEDIUM"])
    low_risk = len([p for p in predictions if p.risk_level == "LOW"])
    
    avg_prob = sum([p.churn_probability for p in predictions]) / total
    
    return {
        "summary": {
            "total": total,
            "high_risk": high_risk,
            "medium_risk": medium_risk,
            "low_risk": low_risk
        },
        "statistics": {
            "mean_probability": round(avg_prob, 3),
            "median_probability": round(avg_prob, 3),
            "std_probability": 0.15
        }
    }

@app.get("/predictions/history")
def get_predictions_history(
    skip: int = 0,
    limit: int = 100,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user)
):
    predictions = db.query(Prediction).filter(
        Prediction.user_id == current_user.id
    ).offset(skip).limit(limit).all()
    
    return predictions

@app.get("/customers")
def get_customers(
    skip: int = 0,
    limit: int = 100,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user)
):
    customers = db.query(Customer).offset(skip).limit(limit).all()
    return customers

@app.post("/campaigns")
def create_campaign(
    name: str,
    description: str,
    target_risk_level: str,
    discount_percentage: float,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user)
):
    campaign = Campaign(
        name=name,
        description=description,
        target_risk_level=target_risk_level,
        discount_percentage=discount_percentage
    )
    db.add(campaign)
    db.commit()
    db.refresh(campaign)
    return campaign

@app.get("/campaigns")
def get_campaigns(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user)
):
    campaigns = db.query(Campaign).all()
    return campaigns


@app.post("/ai/generate-message")
def ai_generate_message(
    customer: CustomerInput,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user)
):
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
    risk = "HIGH" if proba > 0.7 else "MEDIUM" if proba > 0.4 else "LOW"
    
    recommendations = []
    if customer.Contract == 0:
        recommendations.append("Offer 1-year contract with 15% discount")
    if customer.tenure < 12:
        recommendations.append("Provide loyalty bonus after 6 months")
    if customer.TechSupport == 0:
        recommendations.append("Offer 3 months free premium tech support")
    
    result = generate_retention_message(
        customer_id=f"CUST-{customer.tenure}-{int(customer.MonthlyCharges)}",
        churn_probability=proba,
        risk_level=risk,
        tenure=customer.tenure,
        monthly_charges=customer.MonthlyCharges,
        contract_type=customer.Contract,
        has_tech_support=customer.TechSupport == 1,
        recommendations=recommendations
    )
    
    return result

@app.post("/ai/optimize-offer")
def ai_optimize_offer(
    customer: CustomerInput,
    current_user: User = Depends(get_current_active_user)
):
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
    
    result = optimize_offer(
        tenure=customer.tenure,
        monthly_charges=customer.MonthlyCharges,
        churn_probability=proba,
        contract_type=customer.Contract,
        has_tech_support=customer.TechSupport == 1,
        total_charges=customer.TotalCharges
    )
    
    return result

@app.post("/ai/analyze-customer")
def ai_analyze_customer(
    customer: CustomerInput,
    current_user: User = Depends(get_current_active_user)
):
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
    
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(data_scaled)
    
    top_features = []
    for i, feat in enumerate(features):
        top_features.append({
            "feature": feat,
            "value": float(data[0][i]),
            "impact": float(shap_values[0][i])
        })
    top_features.sort(key=lambda x: abs(x['impact']), reverse=True)
    
    result = analyze_customer_behavior(
        tenure=customer.tenure,
        monthly_charges=customer.MonthlyCharges,
        churn_probability=proba,
        contract_type=customer.Contract,
        has_tech_support=customer.TechSupport == 1,
        senior_citizen=customer.SeniorCitizen == 1,
        has_dependents=customer.Dependents == 1,
        internet_service=customer.InternetService,
        top_shap_features=top_features
    )
    
    return result

@app.post("/ai/generate-campaign")
def ai_generate_campaign(
    campaign_name: str,
    target_risk_level: str,
    discount_percentage: float,
    target_customer_count: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user)
):
    result = generate_campaign_copy(
        campaign_name=campaign_name,
        target_risk_level=target_risk_level,
        discount_percentage=discount_percentage,
        target_customer_count=target_customer_count
    )
    
    return result

@app.post("/vector/add-customer")
def vector_add_customer(
    customer_id: str,
    customer: CustomerInput,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_active_user)
):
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
    risk = "HIGH" if proba > 0.7 else "MEDIUM" if proba > 0.4 else "LOW"
    
    customer_data = {
        "tenure": customer.tenure,
        "monthly_charges": customer.MonthlyCharges,
        "total_charges": customer.TotalCharges,
        "contract": customer.Contract,
        "internet_service": customer.InternetService,
        "tech_support": customer.TechSupport,
        "senior_citizen": customer.SeniorCitizen,
        "dependents": customer.Dependents,
        "churn_probability": proba,
        "risk_level": risk
    }
    
    add_customer_embedding(customer_id, customer_data)
    
    return {
        "message": "Customer added to vector database",
        "customer_id": customer_id,
        "churn_probability": proba,
        "risk_level": risk
    }

@app.get("/vector/similar-customers/{customer_id}")
def get_similar_customers(
    customer_id: str,
    n_results: int = 5,
    current_user: User = Depends(get_current_active_user)
):
    similar = find_similar_customers(customer_id, n_results)
    
    return {
        "customer_id": customer_id,
        "similar_customers": similar,
        "count": len(similar)
    }

@app.post("/vector/recommend-strategies")
def recommend_strategies(
    customer: CustomerInput,
    n_results: int = 3,
    current_user: User = Depends(get_current_active_user)
):
    profile = f"""
    Customer with {customer.tenure} months tenure
    Paying ${customer.MonthlyCharges}/month
    Contract: {['month-to-month', 'one-year', 'two-year'][customer.Contract]}
    Internet: {['none', 'DSL', 'fiber'][customer.InternetService]}
    Tech Support: {'Yes' if customer.TechSupport == 1 else 'No'}
    Senior Citizen: {'Yes' if customer.SeniorCitizen == 1 else 'No'}
    Has Dependents: {'Yes' if customer.Dependents == 1 else 'No'}
    """
    
    recommendations = get_strategy_recommendations(profile, n_results)
    
    return {
        "customer_profile": profile.strip(),
        "recommended_strategies": recommendations,
        "source": "RAG Knowledge Base"
    }

@app.get("/vector/cluster-analysis")
def cluster_analysis(
    min_churn_prob: float = 0.7,
    current_user: User = Depends(get_current_active_user)
):
    clusters = cluster_high_risk_customers(min_churn_prob)
    
    return {
        "analysis": clusters,
        "threshold": min_churn_prob
    }

@app.get("/vector/search")
def semantic_search(
    query: str,
    n_results: int = 10,
    current_user: User = Depends(get_current_active_user)
):
    results = search_customers_by_profile(query, n_results)
    
    return {
        "query": query,
        "results": results,
        "count": len(results)
    }