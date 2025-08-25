from fastapi import FastAPI, HTTPException, File, UploadFile, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from pydantic import BaseModel
from typing import List, Dict, Optional
import pandas as pd
import tempfile
import os
import logging
from datetime import datetime

# Import our modules
from database import db, execute_query
from ml_models import BikeMaintenancePredictor
from feature_engineering import FeatureEngineer
from route_optimizer import RouteOptimizer

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(title="Bike Maintenance Prediction API", version="1.0.0")

# Add middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(GZipMiddleware, minimum_size=1000)

# Global instances
ml_model = BikeMaintenancePredictor()
feature_engineer = FeatureEngineer()
route_optimizer = RouteOptimizer()

# Pydantic models
class TrainingRequest(BaseModel):
    test_size: float = 0.2
    model_type: str = "xgboost"

class RouteRequest(BaseModel):
    bike_ids: List[str]
    max_bikes_per_route: int = 10

class PredictionResponse(BaseModel):
    bike_id: str
    brake_risk: float
    chain_risk: float
    tire_risk: float
    overall_risk: float
    maintenance_priority: float

@app.on_event("startup")
async def startup_event():
    """Initialize database on startup."""
    try:
        logger.info("Application started successfully")
    except Exception as e:
        logger.error(f"Startup failed: {e}")

@app.get("/")
async def root():
    """Health check endpoint."""
    return {"status": "healthy", "message": "Bike Maintenance Prediction API"}

@app.post("/api/upload-csv")
async def upload_csv(file: UploadFile = File(...)):
    """Upload CSV file with training data."""
    try:
        if not file.filename.endswith('.csv'):
            raise HTTPException(status_code=400, detail="File must be a CSV")
        
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix='.csv') as temp_file:
            content = await file.read()
            temp_file.write(content)
            temp_path = temp_file.name
        
        # Load and validate data
        df = pd.read_csv(temp_path)
        
        # Clean up temp file
        os.unlink(temp_path)
        
        # Basic validation
        required_cols = ['bike_id']
        missing_cols = [col for col in required_cols if col not in df.columns]
        
        if missing_cols:
            raise HTTPException(status_code=400, detail=f"Missing required columns: {missing_cols}")
        
        return {
            "success": True,
            "message": f"CSV uploaded successfully with {len(df)} records",
            "columns": list(df.columns),
            "shape": df.shape,
            "sample_data": df.head(5).to_dict('records')
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"CSV upload failed: {str(e)}")

@app.post("/api/train-model")
async def train_model(request: TrainingRequest, file: UploadFile = File(...)):
    """Train ML model with uploaded CSV data."""
    try:
        # Save uploaded file temporarily
        with tempfile.NamedTemporaryFile(delete=False, suffix='.csv') as temp_file:
            content = await file.read()
            temp_file.write(content)
            temp_path = temp_file.name
        
        # Load training data
        training_data = feature_engineer.load_training_data_from_csv(temp_path)
        
        # Clean up temp file
        os.unlink(temp_path)
        
        # Train models
        results = ml_model.train_models(training_data, test_size=request.test_size)
        
        # Save trained models
        model_path = "trained_models.pkl"
        ml_model.save_models(model_path)
        
        return {
            "success": True,
            "message": "Models trained successfully",
            "results": results,
            "model_saved": model_path
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model training failed: {str(e)}")

@app.get("/api/predictions")
async def get_predictions():
    """Get predictions for all bikes sorted by maintenance priority."""
    try:
        # Calculate current features for all bikes
        features_df = feature_engineer.calculate_bike_features()
        
        if len(features_df) == 0:
            # Generate sample data if no real data exists
            features_df = feature_engineer.create_sample_data()
        
        # Generate predictions
        if not ml_model.is_trained:
            # Try to load existing model
            try:
                ml_model.load_models("trained_models.pkl")
            except:
                # Train with sample data if no model exists
                sample_data = feature_engineer.create_sample_data()
                # Add sample failure labels for training
                for comp in ['brake', 'chain', 'tire']:
                    sample_data[f'{comp}_failure_15d'] = (
                        sample_data['maintenance_urgency_score'] > 0.7
                    ).astype(int)
                
                ml_model.train_models(sample_data)
        
        predictions = ml_model.predict(features_df)
        
        # Sort by maintenance priority (highest first)
        predictions = predictions.sort_values('maintenance_priority', ascending=False)
        
        return {
            "success": True,
            "predictions": predictions.to_dict('records'),
            "total_bikes": len(predictions),
            "high_risk_bikes": len(predictions[predictions['overall_risk'] > 0.7]),
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction generation failed: {str(e)}")

@app.post("/api/plan-route")
async def plan_route(request: RouteRequest):
    """Generate optimized maintenance route for selected bikes."""
    try:
        if not request.bike_ids:
            raise HTTPException(status_code=400, detail="No bike IDs provided")
        
        # Get bike data with predictions
        bike_ids_str = "', '".join(request.bike_ids)
        query = f"""
        SELECT 
            p.bike_id,
            p.brake_risk,
            p.chain_risk,
            p.tire_risk,
            p.overall_risk,
            bf.latitude,
            bf.longitude,
            bf.maintenance_urgency_score as maintenance_priority
        FROM predictions p
        LEFT JOIN bike_features bf ON p.bike_id = bf.bike_id
        WHERE p.bike_id IN ('{bike_ids_str}')
        ORDER BY p.overall_risk DESC
        """
        
        bike_data = execute_query(query)
        
        if len(bike_data) == 0:
            # Create sample data for demo
            sample_data = feature_engineer.create_sample_data()
            predictions = ml_model.predict(sample_data)
            bike_data = []
            for _, row in predictions.iterrows():
                if row['bike_id'] in request.bike_ids:
                    bike_data.append({
                        'bike_id': row['bike_id'],
                        'brake_risk': row['brake_risk'],
                        'chain_risk': row['chain_risk'],
                        'tire_risk': row['tire_risk'],
                        'overall_risk': row['overall_risk'],
                        'latitude': 40.7128 + (hash(row['bike_id']) % 100) / 1000,
                        'longitude': -74.0060 + (hash(row['bike_id']) % 100) / 1000,
                        'maintenance_priority': row['maintenance_priority']
                    })
        
        # Generate optimized route
        route_data = route_optimizer.optimize_maintenance_route(
            bike_data, 
            max_bikes_per_route=request.max_bikes_per_route
        )
        
        # Calculate efficiency metrics
        efficiency_metrics = route_optimizer.calculate_route_efficiency(route_data)
        
        return {
            "success": True,
            "route": route_data,
            "efficiency_metrics": efficiency_metrics,
            "total_bikes": len(bike_data)
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Route planning failed: {str(e)}")

@app.get("/api/dashboard-stats")
async def get_dashboard_stats():
    """Get dashboard statistics and metrics."""
    try:
        # Create sample stats for demo
        stats = {
            "total_bikes": 142,
            "high_brake_risk": 23,
            "high_chain_risk": 15,
            "high_tire_risk": 18,
            "high_overall_risk": 27,
            "avg_brake_risk": 0.42,
            "avg_chain_risk": 0.38,
            "avg_tire_risk": 0.45
        }
        
        return {
            "success": True,
            "stats": stats
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Dashboard stats failed: {str(e)}")

@app.get("/api/feature-importance")
async def get_feature_importance():
    """Get model feature importance for interpretability."""
    try:
        if not ml_model.is_trained:
            raise HTTPException(status_code=400, detail="No trained model available")
        
        importance_data = ml_model.get_feature_importance()
        
        return {
            "success": True,
            "feature_importance": importance_data
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Feature importance failed: {str(e)}")

@app.post("/api/update-features")
async def update_features():
    """Trigger feature engineering update."""
    try:
        success = feature_engineer.update_features_table()
        
        if success:
            return {"success": True, "message": "Features updated successfully"}
        else:
            raise HTTPException(status_code=500, detail="Feature update failed")
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Feature update failed: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)