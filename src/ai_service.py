from google import genai 
import os
from dotenv import load_dotenv
from typing import Dict, List

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

def generate_retention_message(
    customer_id: str,
    churn_probability: float,
    risk_level: str,
    tenure: int,
    monthly_charges: float,
    contract_type: str,
    has_tech_support: bool,
    recommendations: List[str]
) -> Dict[str, str]:
    
    contract_names = {0: "month-to-month", 1: "one-year", 2: "two-year"}
    contract = contract_names.get(contract_type, "month-to-month")
    
    prompt = f"""You are a customer retention specialist for a telecommunications company.

Customer Profile:
- Customer ID: {customer_id}
- Time with us: {tenure} months
- Current plan: ${monthly_charges}/month
- Contract type: {contract}
- Tech support: {'Yes' if has_tech_support else 'No'}
- Churn risk: {risk_level} ({int(churn_probability * 100)}% probability)

Recommended actions:
{chr(10).join(f"- {rec}" for rec in recommendations)}

Write a warm, personalized retention message (2-3 paragraphs) that:
1. Acknowledges their loyalty
2. Addresses their specific situation
3. Makes a compelling offer based on the recommendations
4. Creates urgency without being pushy
5. Sounds human and empathetic (not corporate)

Keep it under 150 words. Don't use customer ID in the message."""

    response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=prompt
    )
    
    return {
        "message": response.text,
        "customer_id": customer_id,
        "risk_level": risk_level,
        "generated_by": "Gemini 2.0 Flash"
    }

def optimize_offer(
    tenure: int,
    monthly_charges: float,
    churn_probability: float,
    contract_type: int,
    has_tech_support: bool,
    total_charges: float
) -> Dict:
    
    contract_names = {0: "month-to-month", 1: "one-year", 2: "two-year"}
    contract = contract_names.get(contract_type, "month-to-month")
    
    prompt = f"""You are a data-driven pricing strategist for a telecom company.

Customer Data:
- Tenure: {tenure} months
- Monthly charges: ${monthly_charges}
- Total lifetime value: ${total_charges}
- Current contract: {contract}
- Tech support: {'Yes' if has_tech_support else 'No'}
- Churn probability: {int(churn_probability * 100)}%

Task: Design the OPTIMAL retention offer that maximizes retention while minimizing cost.

Provide your response in this EXACT format:

DISCOUNT_PERCENTAGE: [number only, e.g., 15]
CONTRACT_LENGTH: [monthly/yearly/2-year]
ADDITIONAL_PERKS: [comma-separated list, e.g., free tech support, premium streaming]
ESTIMATED_RETENTION_PROBABILITY: [number only, e.g., 75]
REASONING: [2-3 sentences explaining why this offer works]

Be specific and data-driven."""

    response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=prompt
    )
    text = response.text
    
    result = {
        "discount_percentage": 0,
        "contract_length": "yearly",
        "additional_perks": [],
        "estimated_retention_probability": 0,
        "reasoning": ""
    }
    
    for line in text.split('\n'):
        if 'DISCOUNT_PERCENTAGE:' in line:
            try:
                result['discount_percentage'] = int(''.join(filter(str.isdigit, line)))
            except:
                result['discount_percentage'] = 15
        elif 'CONTRACT_LENGTH:' in line:
            result['contract_length'] = line.split(':')[1].strip()
        elif 'ADDITIONAL_PERKS:' in line:
            perks = line.split(':')[1].strip()
            result['additional_perks'] = [p.strip() for p in perks.split(',')]
        elif 'ESTIMATED_RETENTION_PROBABILITY:' in line:
            try:
                result['estimated_retention_probability'] = int(''.join(filter(str.isdigit, line)))
            except:
                result['estimated_retention_probability'] = 70
        elif 'REASONING:' in line:
            result['reasoning'] = line.split(':', 1)[1].strip()
    
    result['original_monthly_cost'] = monthly_charges
    result['new_monthly_cost'] = round(monthly_charges * (1 - result['discount_percentage'] / 100), 2)
    result['annual_savings'] = round((monthly_charges - result['new_monthly_cost']) * 12, 2)
    
    return result

def analyze_customer_behavior(
    tenure: int,
    monthly_charges: float,
    churn_probability: float,
    contract_type: int,
    has_tech_support: bool,
    senior_citizen: bool,
    has_dependents: bool,
    internet_service: int,
    top_shap_features: List[Dict]
) -> Dict:
    
    contract_names = {0: "month-to-month", 1: "one-year", 2: "two-year"}
    internet_names = {0: "No internet", 1: "DSL", 2: "Fiber optic"}
    
    prompt = f"""You are a customer behavior analyst using machine learning insights.

Customer Profile:
- Tenure: {tenure} months
- Monthly charges: ${monthly_charges}
- Contract: {contract_names.get(contract_type, 'month-to-month')}
- Internet: {internet_names.get(internet_service, 'unknown')}
- Tech support: {'Yes' if has_tech_support else 'No'}
- Senior citizen: {'Yes' if senior_citizen else 'No'}
- Has dependents: {'Yes' if has_dependents else 'No'}
- Churn probability: {int(churn_probability * 100)}%

ML Model Top Factors (SHAP values):
{chr(10).join(f"- {f['feature']}: {f['impact']:.3f} ({'increases' if f['impact'] > 0 else 'decreases'} churn)" for f in top_shap_features[:5])}

Provide a concise behavioral analysis with:

1. RISK_ASSESSMENT: [One sentence on overall risk]
2. KEY_CONCERNS: [3 bullet points of main issues]
3. BEHAVIORAL_PATTERNS: [2-3 insights about customer behavior]
4. RECOMMENDED_STRATEGY: [Specific action plan, 3 steps]
5. SUCCESS_PROBABILITY: [Percentage if we act now vs if we wait]

Be direct, actionable, and data-driven."""

    response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=prompt
    )
    
    sections = {}
    current_section = None
    current_content = []
    
    for line in response.text.split('\n'):
        line = line.strip()
        if any(section in line for section in ['RISK_ASSESSMENT:', 'KEY_CONCERNS:', 'BEHAVIORAL_PATTERNS:', 
                                                 'RECOMMENDED_STRATEGY:', 'SUCCESS_PROBABILITY:']):
            if current_section:
                sections[current_section] = '\n'.join(current_content).strip()
            current_section = line.split(':')[0].strip().lower().replace('_', ' ')
            current_content = [line.split(':', 1)[1].strip() if ':' in line else '']
        elif current_section and line:
            current_content.append(line)
    
    if current_section:
        sections[current_section] = '\n'.join(current_content).strip()
    
    return {
        "churn_probability": churn_probability,
        "risk_level": "HIGH" if churn_probability > 0.7 else "MEDIUM" if churn_probability > 0.4 else "LOW",
        "analysis": sections,
        "top_features": top_shap_features[:5],
        "generated_by": "Gemini 2.0 Flash"
    }

def generate_campaign_copy(
    campaign_name: str,
    target_risk_level: str,
    discount_percentage: float,
    target_customer_count: int
) -> Dict:
    
    prompt = f"""You are a marketing copywriter creating a retention campaign.

Campaign Details:
- Name: {campaign_name}
- Target: {target_risk_level} risk customers
- Offer: {discount_percentage}% discount
- Audience size: {target_customer_count} customers

Create compelling campaign copy:

1. EMAIL_SUBJECT: [Attention-grabbing subject line under 50 chars]
2. EMAIL_BODY: [3-4 paragraph email, warm and personal]
3. SMS_MESSAGE: [Under 160 characters, includes clear CTA]
4. EXPECTED_RESPONSE_RATE: [Percentage]

Make it feel exclusive and time-sensitive."""

    response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=prompt
    )
    
    return {
        "campaign_name": campaign_name,
        "copy": response.text,
        "target_risk_level": target_risk_level,
        "generated_by": "Gemini 2.0 Flash"
    }