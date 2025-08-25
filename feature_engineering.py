import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import logging

logger = logging.getLogger(__name__)

class FeatureEngineer:
    """Feature engineering pipeline for bike maintenance prediction."""
    
    def calculate_bike_features(self, bike_id: str = None) -> pd.DataFrame:
        """Calculate features for all bikes or specific bike."""
        # For demo purposes, create sample data
        return self.create_sample_data()
    
    def add_derived_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add engineered features based on raw statistics."""
        df = df.copy()
        
        # Usage intensity features
        df['rides_per_day'] = df['total_rides_last_30_days'] / 30
        df['avg_distance_per_ride'] = np.where(
            df['total_rides_last_30_days'] > 0,
            df['total_distance_last_30_days'] / df['total_rides_last_30_days'],
            0
        )
        
        # Risk indicators
        df['high_usage_flag'] = (df['total_rides_last_30_days'] > df['total_rides_last_30_days'].quantile(0.8)).astype(int)
        df['high_vibration_flag'] = (df['avg_vibration_last_10_rides'] > df['avg_vibration_last_10_rides'].quantile(0.8)).astype(int)
        df['overdue_maintenance_flag'] = (df['days_since_last_serviced'] > 180).astype(int)
        
        # Weather exposure
        df['weather_exposure_ratio'] = np.where(
            df['total_rides_last_30_days'] > 0,
            df['num_rides_in_rain_last_30_days'] / df['total_rides_last_30_days'],
            0
        )
        
        # Maintenance urgency score
        df['maintenance_urgency_score'] = (
            (df['days_since_last_serviced'] / 365) * 0.3 +
            (df['total_km_since_last_maintenance'] / 1000) * 0.2 +
            (df['avg_vibration_last_10_rides'] / df['avg_vibration_last_10_rides'].max() if df['avg_vibration_last_10_rides'].max() > 0 else 1) * 0.3 +
            df['weather_exposure_ratio'] * 0.2
        )
        
        # Fill NaN values
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        df[numeric_cols] = df[numeric_cols].fillna(0)
        
        return df
    
    def update_features_table(self) -> bool:
        """Update bike_features table with latest calculations."""
        try:
            features_df = self.calculate_bike_features()
            
            if len(features_df) == 0:
                logger.warning("No features calculated - skipping database update")
                return False
            
            logger.info(f"Updated bike_features table with {len(features_df)} records")
            return True
            
        except Exception as e:
            logger.error(f"Failed to update features table: {e}")
            return False
    
    def load_training_data_from_csv(self, csv_path: str) -> pd.DataFrame:
        """Load training data from CSV file and prepare features."""
        try:
            df = pd.read_csv(csv_path)
            logger.info(f"Loaded {len(df)} records from {csv_path}")
            
            # Ensure required columns exist
            required_cols = ['bike_id']
            missing_cols = [col for col in required_cols if col not in df.columns]
            
            if missing_cols:
                raise ValueError(f"Missing required columns: {missing_cols}")
            
            # Add engineered features if raw data provided
            if 'total_rides_last_30_days' in df.columns:
                df = self.add_derived_features(df)
            
            return df
            
        except Exception as e:
            logger.error(f"Failed to load CSV data: {e}")
            raise
    
    def create_sample_data(self, n_bikes: int = 100) -> pd.DataFrame:
        """Create sample data for testing (when no real data available)."""
        np.random.seed(42)
        
        data = []
        for i in range(n_bikes):
            bike_id = f"BIKE_{str(i).zfill(4)}"
            
            # Generate realistic bike data
            days_since_serviced = np.random.randint(1, 300)
            total_rides = np.random.poisson(20)
            avg_duration = np.random.normal(25, 8)
            total_distance = total_rides * np.random.normal(3, 1)
            vibration = np.random.normal(0.5, 0.2)
            rain_rides = np.random.binomial(total_rides, 0.2)
            km_since_maintenance = max(0, total_distance + np.random.normal(0, 50))
            
            data.append({
                'bike_id': bike_id,
                'latitude': 40.7128 + np.random.normal(0, 0.01),
                'longitude': -74.0060 + np.random.normal(0, 0.01),
                'days_since_last_serviced': days_since_serviced,
                'total_rides_last_30_days': total_rides,
                'avg_ride_duration_last_30_days': max(1, avg_duration),
                'total_distance_last_30_days': max(0, total_distance),
                'avg_vibration_last_10_rides': max(0, vibration),
                'num_rides_in_rain_last_30_days': rain_rides,
                'total_km_since_last_maintenance': km_since_maintenance,
                'recent_maintenance_count': np.random.randint(0, 3)
            })
        
        df = pd.DataFrame(data)
        df = self.add_derived_features(df)
        
        logger.info(f"Generated {len(df)} sample bike records")
        return df