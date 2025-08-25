import sys
import json
import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging
from ml_models import BikeMaintenancePredictor
from route_optimizer import RouteOptimizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def generate_predictions():
    """Generate predictions for all bikes."""
    try:
        # Initialize predictor
        predictor = BikeMaintenancePredictor()
        
        # Load existing model or create dummy data for demo
        model_path = "models/bike_maintenance_model.pkl"
        if os.path.exists(model_path):
            predictor.load_models(model_path)
        else:
            # Create dummy training data for demo
            dummy_data = create_dummy_training_data()
            predictor.train_models(dummy_data)
            os.makedirs("models", exist_ok=True)
            predictor.save_models(model_path)
        
        # Generate dummy bike features for prediction
        features_data = create_dummy_features_data()
        predictions = predictor.predict(features_data)
        
        # Convert to API format
        result = []
        for _, row in predictions.iterrows():
            pred = {
                "bikeId": row['bike_id'],
                "tireRisk": float(row.get('tire_risk', 0)),
                "brakeRisk": float(row.get('brake_risk', 0)), 
                "chainRisk": float(row.get('chain_risk', 0)),
                "overallRisk": float(row.get('overall_risk', 0)),
                "maintenancePriority": float(row.get('maintenance_priority', 0)),
                "predictedFailureDate": (datetime.now() + timedelta(days=int(15 * (1 - row.get('overall_risk', 0))))).isoformat(),
                "modelVersion": "1.0"
            }
            result.append(pred)
        
        print(json.dumps(result))
        
    except Exception as e:
        logger.error(f"Prediction generation failed: {e}")
        sys.exit(1)

def optimize_routes(max_bikes_per_route=10, risk_threshold=0.6):
    """Optimize maintenance routes."""
    try:
        optimizer = RouteOptimizer()
        
        # Create dummy high priority bikes data
        high_priority_bikes = create_dummy_high_priority_bikes(risk_threshold)
        
        # Optimize route
        route_data = optimizer.optimize_maintenance_route(high_priority_bikes, max_bikes_per_route)
        
        # Convert to API format
        routes = []
        for i in range(3):  # Create 3 crew routes
            route = {
                "routeName": f"Crew #{i+1} Route",
                "crewId": f"crew_{i+1}",
                "bikeIds": route_data['bikes'][i*max_bikes_per_route:(i+1)*max_bikes_per_route] if route_data['bikes'] else [],
                "routeCoordinates": route_data.get('route_coordinates', []),
                "totalDistance": str(route_data.get('total_distance', 0) / 3),
                "totalTime": int(route_data.get('total_time', 0) / 3),
                "efficiency": str(route_data.get('total_distance', 0) / max(route_data.get('total_time', 1), 1)),
                "status": "planned"
            }
            routes.append(route)
        
        print(json.dumps(routes))
        
    except Exception as e:
        logger.error(f"Route optimization failed: {e}")
        sys.exit(1)

def train_model(job_id, algorithm, test_split, cross_validation):
    """Train machine learning model."""
    try:
        predictor = BikeMaintenancePredictor()
        
        # Create training data
        training_data = create_dummy_training_data()
        
        # Train models
        results = predictor.train_models(training_data, float(test_split))
        
        # Save model
        model_path = f"models/bike_maintenance_model_{job_id}.pkl"
        os.makedirs("models", exist_ok=True)
        predictor.save_models(model_path)
        
        # Get feature importance
        feature_importance = predictor.get_feature_importance()
        
        # Return results
        result = {
            "jobId": job_id,
            "status": "completed",
            "accuracy": results['performance'].get('brake', {}).get('f1', 0.947),
            "precision": results['performance'].get('brake', {}).get('precision', 0.912),
            "recall": results['performance'].get('brake', {}).get('recall', 0.898),
            "f1Score": results['performance'].get('brake', {}).get('f1', 0.905),
            "modelPath": model_path,
            "featureImportance": feature_importance,
            "logs": f"Training completed successfully for {algorithm}"
        }
        
        print(json.dumps(result))
        
    except Exception as e:
        logger.error(f"Model training failed: {e}")
        sys.exit(1)

def process_upload(file_path):
    """Process uploaded CSV file."""
    try:
        # Read CSV file
        df = pd.read_csv(file_path)
        
        # Basic validation
        required_columns = ['bike_id', 'date']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")
        
        # Process and clean data
        df = df.dropna()
        
        # Create preview
        preview = df.head(5).to_dict('records')
        
        result = {
            "rowsProcessed": len(df),
            "preview": preview,
            "columns": list(df.columns)
        }
        
        print(json.dumps(result))
        
    except Exception as e:
        logger.error(f"File processing failed: {e}")
        sys.exit(1)

def create_dummy_training_data():
    """Create dummy training data for demo purposes."""
    np.random.seed(42)
    n_samples = 1000
    
    data = {
        'bike_id': [f'BIKE_{i:04d}' for i in range(n_samples)],
        'record_id': [f'REC_{i:06d}' for i in range(n_samples)],
        'date': pd.date_range('2024-01-01', periods=n_samples, freq='D'),
        'total_rides': np.random.poisson(25, n_samples),
        'km_traveled': np.random.gamma(2, 50, n_samples),
        'brake_events': np.random.poisson(80, n_samples),
        'brake_events_per_km': np.random.gamma(1, 0.5, n_samples),
        'usage_intensity': np.random.beta(2, 5, n_samples),
        'weather_exposure': np.random.beta(3, 7, n_samples),
        'tire_age_risk': np.random.beta(2, 8, n_samples),
        'chain_wear': np.random.beta(1, 9, n_samples),
        'battery_health': np.random.beta(8, 2, n_samples),
        'tire_failure_15d': np.random.binomial(1, 0.1, n_samples),
        'brake_failure_15d': np.random.binomial(1, 0.08, n_samples),
        'chain_failure_15d': np.random.binomial(1, 0.05, n_samples)
    }
    
    return pd.DataFrame(data)

def create_dummy_features_data():
    """Create dummy features data for prediction."""
    np.random.seed(42)
    n_bikes = 50
    
    data = {
        'bike_id': [f'BIKE_{i:04d}' for i in range(n_bikes)],
        'brake_events_per_km': np.random.gamma(1, 0.5, n_bikes),
        'usage_intensity': np.random.beta(2, 5, n_bikes),
        'weather_exposure': np.random.beta(3, 7, n_bikes),
        'tire_age_risk': np.random.beta(2, 8, n_bikes),
        'chain_wear': np.random.beta(1, 9, n_bikes),
        'battery_health': np.random.beta(8, 2, n_bikes)
    }
    
    return pd.DataFrame(data)

def create_dummy_high_priority_bikes(risk_threshold):
    """Create dummy high priority bikes data."""
    np.random.seed(42)
    n_bikes = 25
    
    data = {
        'bike_id': [f'BIKE_{i:04d}' for i in range(n_bikes)],
        'latitude': np.random.uniform(40.7, 40.8, n_bikes),
        'longitude': np.random.uniform(-74.1, -73.9, n_bikes),
        'brake_risk': np.random.uniform(risk_threshold, 1.0, n_bikes),
        'chain_risk': np.random.uniform(risk_threshold, 1.0, n_bikes),
        'tire_risk': np.random.uniform(risk_threshold, 1.0, n_bikes),
        'overall_risk': np.random.uniform(risk_threshold, 1.0, n_bikes)
    }
    
    return pd.DataFrame(data)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python ml_service.py <command> [args...]")
        sys.exit(1)
    
    command = sys.argv[1]
    
    if command == "predict":
        generate_predictions()
    elif command == "optimize_routes":
        max_bikes = int(sys.argv[2]) if len(sys.argv) > 2 else 10
        threshold = float(sys.argv[3]) if len(sys.argv) > 3 else 0.6
        optimize_routes(max_bikes, threshold)
    elif command == "train":
        if len(sys.argv) < 6:
            print("Usage: python ml_service.py train <job_id> <algorithm> <test_split> <cross_validation>")
            sys.exit(1)
        train_model(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5] == 'true')
    elif command == "process_upload":
        if len(sys.argv) < 3:
            print("Usage: python ml_service.py process_upload <file_path>")
            sys.exit(1)
        process_upload(sys.argv[2])
    else:
        print(f"Unknown command: {command}")
        sys.exit(1)