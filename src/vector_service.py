import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List, Dict
import json

model = SentenceTransformer('all-MiniLM-L6-v2')

client = chromadb.PersistentClient(path="./chroma_db")

customers_collection = client.get_or_create_collection(
    name="customers",
    metadata={"description": "Customer embeddings for similarity search"}
)

strategies_collection = client.get_or_create_collection(
    name="retention_strategies",
    metadata={"description": "Successful retention strategies knowledge base"}
)

def initialize_strategy_knowledge_base():
    """Populate knowledge base with proven retention strategies"""
    strategies = [
        {
            "id": "strategy_1",
            "scenario": "Month-to-month contract, high charges, fiber optic, no tech support",
            "strategy": "Offer annual contract with 15% discount + 6 months free premium tech support. Lock them in before they switch to competitor.",
            "success_rate": 0.78,
            "avg_retention_months": 18
        },
        {
            "id": "strategy_2",
            "scenario": "New customer (< 6 months), medium charges, no add-ons",
            "strategy": "Early intervention package: 10% loyalty discount + add one free service (streaming or security). Build commitment early.",
            "success_rate": 0.82,
            "avg_retention_months": 24
        },
        {
            "id": "strategy_3",
            "scenario": "Long tenure (2+ years), high charges, considering cheaper plans",
            "strategy": "VIP treatment: Personal account manager + price match guarantee + exclusive upgrade offers. Recognize loyalty.",
            "success_rate": 0.85,
            "avg_retention_months": 36
        },
        {
            "id": "strategy_4",
            "scenario": "Senior citizen, basic plan, price sensitive",
            "strategy": "Senior discount program: 20% off for 2-year contract + simplified billing + free tech support hotline.",
            "success_rate": 0.79,
            "avg_retention_months": 30
        },
        {
            "id": "strategy_5",
            "scenario": "Family plan, multiple services, moderate risk",
            "strategy": "Family bundle upgrade: Consolidate services for 25% total savings + free device protection for all lines.",
            "success_rate": 0.88,
            "avg_retention_months": 28
        },
        {
            "id": "strategy_6",
            "scenario": "Electronic check payment, month-to-month, frequent service calls",
            "strategy": "Auto-pay incentive: Switch to automatic payment for 5% discount + priority customer service + free service upgrade.",
            "success_rate": 0.76,
            "avg_retention_months": 20
        },
        {
            "id": "strategy_7",
            "scenario": "No internet service, phone only, considering cancellation",
            "strategy": "Internet bundle offer: Add DSL for only $10/month extra + free installation + 3-month trial period.",
            "success_rate": 0.71,
            "avg_retention_months": 22
        },
        {
            "id": "strategy_8",
            "scenario": "High-value customer, multiple complaints, frustrated",
            "strategy": "Executive intervention: Direct line to senior management + immediate service credits + guaranteed resolution within 48 hours.",
            "success_rate": 0.83,
            "avg_retention_months": 24
        },
        {
            "id": "strategy_9",
            "scenario": "Young professional, high usage, competitive offers available",
            "strategy": "Performance plan: Upgrade to fastest speed tier + streaming perks + flexible contract with upgrade options.",
            "success_rate": 0.80,
            "avg_retention_months": 16
        },
        {
            "id": "strategy_10",
            "scenario": "Budget-conscious, basic services, cost is main concern",
            "strategy": "Budget saver plan: Reduce monthly cost by 30% with 2-year commitment + maintain core services + price lock guarantee.",
            "success_rate": 0.84,
            "avg_retention_months": 26
        }
    ]
    
    try:
        existing = strategies_collection.get()
        if len(existing['ids']) > 0:
            return
    except:
        pass
    
    for strategy in strategies:
        text = f"{strategy['scenario']} - {strategy['strategy']}"
        embedding = model.encode(text).tolist()
        
        strategies_collection.add(
            ids=[strategy['id']],
            embeddings=[embedding],
            documents=[text],
            metadatas=[{
                "scenario": strategy['scenario'],
                "strategy": strategy['strategy'],
                "success_rate": strategy['success_rate'],
                "avg_retention_months": strategy['avg_retention_months']
            }]
        )

def add_customer_embedding(customer_id: str, customer_data: Dict):
    """Add customer to vector database for similarity search"""
    profile_text = f"""
    Tenure: {customer_data['tenure']} months
    Monthly Charges: ${customer_data['monthly_charges']}
    Contract: {['month-to-month', 'one-year', 'two-year'][customer_data.get('contract', 0)]}
    Internet: {['none', 'DSL', 'fiber'][customer_data.get('internet_service', 0)]}
    Tech Support: {customer_data.get('tech_support', 0) == 1}
    Senior: {customer_data.get('senior_citizen', 0) == 1}
    Dependents: {customer_data.get('dependents', 0) == 1}
    """
    
    embedding = model.encode(profile_text).tolist()
    
    customers_collection.upsert(
        ids=[customer_id],
        embeddings=[embedding],
        documents=[profile_text],
        metadatas=[{
            "customer_id": customer_id,
            "churn_probability": customer_data.get('churn_probability', 0),
            "risk_level": customer_data.get('risk_level', 'UNKNOWN'),
            **customer_data
        }]
    )

def find_similar_customers(customer_id: str, n_results: int = 5) -> List[Dict]:
    """Find customers similar to given customer"""
    try:
        customer = customers_collection.get(ids=[customer_id])
        if not customer['embeddings']:
            return []
        
        results = customers_collection.query(
            query_embeddings=[customer['embeddings'][0]],
            n_results=n_results + 1
        )
        
        similar = []
        for i, (id, metadata, distance) in enumerate(zip(
            results['ids'][0],
            results['metadatas'][0],
            results['distances'][0]
        )):
            if id != customer_id:
                similar.append({
                    "customer_id": id,
                    "similarity_score": round(1 - distance, 3),
                    "metadata": metadata
                })
        
        return similar[:n_results]
    except:
        return []

def get_strategy_recommendations(customer_profile: str, n_results: int = 3) -> List[Dict]:
    """RAG: Get relevant retention strategies based on customer profile"""
    embedding = model.encode(customer_profile).tolist()
    
    results = strategies_collection.query(
        query_embeddings=[embedding],
        n_results=n_results
    )
    
    recommendations = []
    for i in range(len(results['ids'][0])):
        recommendations.append({
            "scenario": results['metadatas'][0][i]['scenario'],
            "strategy": results['metadatas'][0][i]['strategy'],
            "success_rate": results['metadatas'][0][i]['success_rate'],
            "avg_retention_months": results['metadatas'][0][i]['avg_retention_months'],
            "relevance_score": round(1 - results['distances'][0][i], 3)
        })
    
    return recommendations

def cluster_high_risk_customers(min_churn_prob: float = 0.7) -> Dict:
    """Find patterns among high-risk customers"""
    try:
        all_customers = customers_collection.get(
            where={"churn_probability": {"$gte": min_churn_prob}}
        )
        
        if not all_customers['ids']:
            return {"message": "No high-risk customers found"}
        
        clusters = {
            "month_to_month": [],
            "fiber_optic": [],
            "no_tech_support": [],
            "high_charges": [],
            "new_customers": []
        }
        
        for metadata in all_customers['metadatas']:
            if metadata.get('contract') == 0:
                clusters['month_to_month'].append(metadata['customer_id'])
            if metadata.get('internet_service') == 2:
                clusters['fiber_optic'].append(metadata['customer_id'])
            if metadata.get('tech_support') == 0:
                clusters['no_tech_support'].append(metadata['customer_id'])
            if metadata.get('monthly_charges', 0) > 70:
                clusters['high_charges'].append(metadata['customer_id'])
            if metadata.get('tenure', 0) < 12:
                clusters['new_customers'].append(metadata['customer_id'])
        
        return {
            "total_high_risk": len(all_customers['ids']),
            "clusters": {k: len(v) for k, v in clusters.items()},
            "top_patterns": sorted(
                clusters.items(),
                key=lambda x: len(x[1]),
                reverse=True
            )[:3]
        }
    except:
        return {"message": "Error clustering customers"}

def search_customers_by_profile(query: str, n_results: int = 10) -> List[Dict]:
    """Semantic search: Find customers matching natural language query"""
    embedding = model.encode(query).tolist()
    
    results = customers_collection.query(
        query_embeddings=[embedding],
        n_results=n_results
    )
    
    matches = []
    for i in range(len(results['ids'][0])):
        matches.append({
            "customer_id": results['ids'][0][i],
            "relevance": round(1 - results['distances'][0][i], 3),
            "profile": results['documents'][0][i],
            "metadata": results['metadatas'][0][i]
        })
    
    return matches

initialize_strategy_knowledge_base()