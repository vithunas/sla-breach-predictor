import os
import sys
import subprocess
import json
import logging
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import pandas as pd
import numpy as np
import joblib

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("sla_breach_server")

app = FastAPI(
    title="SLA Breach Predictor API",
    description="Backend API for real-time SLA breach predictions and pipeline orchestration.",
    version="1.0.0"
)

# Enable CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables to hold model pipeline
MODEL_PATH = os.path.join("models", "random_forest_model.pkl")
METRICS_PATH = os.path.join("models", "metrics.json")
IMPORTANCE_PATH = os.path.join("outputs", "tableau_feature_importance.csv")
PREDICTIONS_PATH = os.path.join("outputs", "tableau_predictions.csv")

model_pipeline = None

def load_saved_model():
    global model_pipeline
    if os.path.exists(MODEL_PATH):
        try:
            model_pipeline = joblib.load(MODEL_PATH)
            logger.info("Successfully loaded trained machine learning model.")
        except Exception as e:
            logger.error(f"Error loading model: {str(e)}")
            model_pipeline = None
    else:
        logger.warning("No saved model found. Please train the model first.")
        model_pipeline = None

# Load model on startup
@app.on_event("startup")
async def startup_event():
    load_saved_model()

# Pydantic schema for real-time prediction
class TicketPredictionRequest(BaseModel):
    priority: str = Field(..., description="Ticket Priority (Low, Medium, High, Critical)")
    team: str = Field(..., description="Assigned Support Team (Network, Application, Hardware, Cloud, Database)")
    history_breach_rate: float = Field(..., ge=0.0, le=1.0, description="Historical breach rate of the assigned team/agent")
    ticket_age_hours: float = Field(..., ge=0.0, description="Current open age of the ticket in hours")

class TicketPredictionResponse(BaseModel):
    is_breached_prediction: int = Field(..., description="Binary prediction: 1 for breached, 0 for on-time")
    breach_probability: float = Field(..., description="SLA breach probability score between 0 and 1")
    risk_level: str = Field(..., description="Risk categorization: Low, Medium, High, or Critical")

@app.get("/api/metrics")
async def get_metrics():
    """Retrieve evaluation metrics and feature importances."""
    metrics_data = {}
    
    # Read metrics JSON
    if os.path.exists(METRICS_PATH):
        try:
            with open(METRICS_PATH, "r") as f:
                metrics_data = json.load(f)
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to read metrics file: {str(e)}")
    else:
        # If files are missing, we indicate that pipeline has not run yet
        return {
            "pipeline_status": "not_trained",
            "message": "Model has not been trained yet. Please trigger data generation and model training."
        }
    
    # Read feature importances CSV
    features_data = []
    if os.path.exists(IMPORTANCE_PATH):
        try:
            df_feat = pd.read_csv(IMPORTANCE_PATH)
            features_data = df_feat.to_dict(orient="records")
        except Exception as e:
            logger.error(f"Error reading feature importances: {str(e)}")
            
    return {
        "pipeline_status": "ready",
        "metrics": metrics_data,
        "feature_importances": features_data
    }

@app.get("/api/predictions")
async def get_predictions(limit: int = 100):
    """Retrieve a sample of test predictions with actual outcomes for visualization."""
    if not os.path.exists(PREDICTIONS_PATH):
        raise HTTPException(status_code=404, detail="Predictions file not found. Please train the model.")
        
    try:
        df_pred = pd.read_csv(PREDICTIONS_PATH)
        # Limit rows to avoid huge response payloads
        df_sample = df_pred.head(limit)
        return df_sample.to_dict(orient="records")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error reading predictions: {str(e)}")

@app.post("/api/predict", response_model=TicketPredictionResponse)
async def predict_breach(request: TicketPredictionRequest):
    """Run real-time inference on a ticket's features."""
    global model_pipeline
    if model_pipeline is None:
        load_saved_model()
        if model_pipeline is None:
            raise HTTPException(status_code=400, detail="Model is not trained. Please trigger training first.")
            
    try:
        # Create input DataFrame matching scikit-learn training format
        input_data = pd.DataFrame([{
            'priority': request.priority,
            'team': request.team,
            'history_breach_rate': request.history_breach_rate,
            'ticket_age_hours': request.ticket_age_hours
        }])
        
        # Predict binary breach outcome (0 or 1)
        pred = int(model_pipeline.predict(input_data)[0])
        
        # Calculate probability score
        prob = float(model_pipeline.predict_proba(input_data)[0][1])
        
        # Map probability to risk level
        if prob < 0.3:
            risk_level = "Low"
        elif prob < 0.6:
            risk_level = "Medium"
        elif prob < 0.85:
            risk_level = "High"
        else:
            risk_level = "Critical"
            
        return TicketPredictionResponse(
            is_breached_prediction=pred,
            breach_probability=round(prob, 4),
            risk_level=risk_level
        )
    except Exception as e:
        logger.error(f"Prediction failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

def run_script(script_name: str):
    """Utility to run a python script as a separate process."""
    script_path = os.path.join("src", script_name)
    logger.info(f"Running script: {script_path}")
    result = subprocess.run([sys.executable, script_path], capture_output=True, text=True)
    if result.returncode != 0:
        logger.error(f"Script {script_name} failed. Error:\n{result.stderr}")
        raise Exception(result.stderr)
    logger.info(f"Script {script_name} completed successfully.")
    return result.stdout

@app.post("/api/generate")
async def generate_data():
    """Trigger mock data generation."""
    try:
        output = run_script("generate_data.py")
        return {"status": "success", "message": "Mock data generated successfully.", "output": output}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Data generation failed: {str(e)}")

@app.post("/api/train")
async def train_model():
    """Trigger model training and update the in-memory predictor."""
    try:
        output = run_script("train.py")
        load_saved_model() # Reload the freshly trained model in memory
        return {"status": "success", "message": "Model trained and loaded successfully.", "output": output}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model training failed: {str(e)}")

# Mount static files folder to serve the frontend UI
static_dir = os.path.join("src", "static")
os.makedirs(static_dir, exist_ok=True)
app.mount("/", StaticFiles(directory=static_dir, html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
