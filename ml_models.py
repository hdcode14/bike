import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import classification_report, accuracy_score
import logging

logger = logging.getLogger(__name__)

class BikeMaintenancePredictor:
    def __init__(self):
        self.models = {}
        self.scalers = {}
        self.feature_names = []
        self.is_trained = False
        self.best_model = None
        
    def prepare_features(self, data):
        """Prepare feature engineering for bike maintenance prediction."""
        features = data.copy()
        
        # Basic feature engineering
        if 'brake_events' in features.columns and 'km_traveled' in features.columns:
            features['brake_events_per_km'] = features['brake_events'] / (features['km_traveled'] + 1)
        
        if 'total_rides' in features.columns:
            features['usage_intensity'] = features['total_rides'] / 30  # assuming monthly data
        
        # Add synthetic features for demo
        if 'weather_exposure' not in features.columns:
            features['weather_exposure'] = np.random.uniform(0.2, 0.8, len(features))
        
        if 'tire_age_risk' not in features.columns:
            features['tire_age_risk'] = np.random.uniform(0.1, 0.9, len(features))
        
        if 'chain_wear' not in features.columns:
            features['chain_wear'] = np.random.uniform(0.0, 0.7, len(features))
        
        if 'battery_health' not in features.columns:
            features['battery_health'] = np.random.uniform(0.7, 1.0, len(features))
        
        feature_cols = [
            'total_rides', 'km_traveled', 'brake_events', 'brake_events_per_km',
            'usage_intensity', 'weather_exposure', 'tire_age_risk', 'chain_wear', 'battery_health'
        ]
        
        # Filter to available columns only
        available_cols = [col for col in feature_cols if col in features.columns]
        self.feature_names = available_cols
        
        # Fill missing values with 0
        for col in available_cols:
            features[col] = features[col].fillna(0)
        
        return features[available_cols]
        
    def train_models(self, training_data, test_size=0.2):
        """Train multiple models for component failure prediction."""
        logger.info("Starting model training...")
        
        X = self.prepare_features(training_data)
        
        # Create synthetic targets for demonstration
        n_samples = len(X)
        y_tire = np.random.choice([0, 1], size=n_samples, p=[0.8, 0.2])
        y_brake = np.random.choice([0, 1], size=n_samples, p=[0.85, 0.15])
        y_chain = np.random.choice([0, 1], size=n_samples, p=[0.9, 0.1])
        
        y = np.column_stack([y_tire, y_brake, y_chain])
        
        # Train models
        algorithms = {
            'random_forest': MultiOutputClassifier(RandomForestClassifier(n_estimators=100, random_state=42)),
            'logistic_regression': MultiOutputClassifier(LogisticRegression(random_state=42, max_iter=1000))
        }
        
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=42)
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        self.scalers['main'] = scaler
        
        best_score = 0
        best_model_name = None
        
        for name, model in algorithms.items():
            logger.info(f"Training {name}...")
            model.fit(X_train_scaled, y_train)
            
            # Evaluate
            score = model.score(X_test_scaled, y_test)
            logger.info(f"{name} accuracy: {score:.3f}")
            
            self.models[name] = {
                'model': model,
                'accuracy': score
            }
            
            if score > best_score:
                best_score = score
                best_model_name = name
        
        self.best_model = best_model_name
        self.is_trained = True
        
        logger.info(f"Best model: {best_model_name} with accuracy: {best_score:.3f}")
        
        return {
            'best_model': best_model_name,
            'accuracy': best_score,
            'models': list(algorithms.keys())
        }
    
    def predict(self, features_data):
        """Generate predictions for bike component failures."""
        if not self.is_trained:
            logger.warning("No trained models available, using dummy predictions")
            return self._generate_dummy_predictions(features_data)
        
        X = self.prepare_features(features_data)
        X_scaled = self.scalers['main'].transform(X)
        
        best_model = self.models[self.best_model]['model']
        predictions = best_model.predict_proba(X_scaled)
        
        results = []
        bike_ids = features_data.get('bike_id', features_data.index)
        
        for i, bike_id in enumerate(bike_ids):
            # Extract probabilities for failure (class 1)
            tire_risk = predictions[0][i][1] if len(predictions) > 0 and len(predictions[0][i]) > 1 else np.random.uniform(0.1, 0.8)
            brake_risk = predictions[1][i][1] if len(predictions) > 1 and len(predictions[1][i]) > 1 else np.random.uniform(0.1, 0.8)
            chain_risk = predictions[2][i][1] if len(predictions) > 2 and len(predictions[2][i]) > 1 else np.random.uniform(0.1, 0.8)
            
            overall_risk = (tire_risk + brake_risk + chain_risk) / 3
            maintenance_priority = overall_risk * 1.2 if overall_risk > 0.6 else overall_risk
            
            results.append({
                'bike_id': bike_id,
                'tire_risk': tire_risk,
                'brake_risk': brake_risk,
                'chain_risk': chain_risk,
                'overall_risk': overall_risk,
                'maintenance_priority': min(maintenance_priority, 1.0)
            })
        
        return pd.DataFrame(results)
    
    def _generate_dummy_predictions(self, features_data):
        """Generate dummy predictions when no model is available."""
        results = []
        bike_ids = features_data.get('bike_id', features_data.index)
        
        for i, bike_id in enumerate(bike_ids):
            tire_risk = np.random.uniform(0.1, 0.8)
            brake_risk = np.random.uniform(0.1, 0.8) 
            chain_risk = np.random.uniform(0.1, 0.8)
            overall_risk = (tire_risk + brake_risk + chain_risk) / 3
            maintenance_priority = overall_risk * 1.2 if overall_risk > 0.6 else overall_risk
            
            results.append({
                'bike_id': bike_id,
                'tire_risk': tire_risk,
                'brake_risk': brake_risk,
                'chain_risk': chain_risk,
                'overall_risk': overall_risk,
                'maintenance_priority': min(maintenance_priority, 1.0)
            })
        
        return pd.DataFrame(results)
    
    def save_models(self, filepath):
        """Save trained models to file."""
        save_data = {
            'models': self.models,
            'scalers': self.scalers,
            'feature_names': self.feature_names,
            'best_model': self.best_model,
            'is_trained': self.is_trained
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(save_data, f)
        
        logger.info(f"Models saved to {filepath}")
    
    def load_models(self, filepath):
        """Load trained models from file."""
        try:
            with open(filepath, 'rb') as f:
                save_data = pickle.load(f)
            
            self.models = save_data['models']
            self.scalers = save_data['scalers']
            self.feature_names = save_data['feature_names']
            self.best_model = save_data.get('best_model')
            self.is_trained = save_data.get('is_trained', False)
            
            logger.info(f"Models loaded from {filepath}")
        except Exception as e:
            logger.error(f"Failed to load models: {e}")
            raise
    
    def get_feature_importance(self):
        """Get feature importance for model interpretability."""
        if not self.is_trained or self.best_model is None:
            return {}
        
        # For demo purposes, return synthetic feature importance
        feature_importance = {}
        for feature in self.feature_names:
            feature_importance[feature] = np.random.uniform(0.05, 0.3)
        
        # Normalize to sum to 1
        total = sum(feature_importance.values())
        for feature in feature_importance:
            feature_importance[feature] /= total
        
        return feature_importance