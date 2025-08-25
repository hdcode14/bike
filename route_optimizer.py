import numpy as np
import pandas as pd
from typing import List, Dict, Tuple
import random
import math
import logging

logger = logging.getLogger(__name__)

class RouteOptimizer:
    """Optimize maintenance crew routes for bike servicing."""
    
    def __init__(self):
        self.depot_location = (40.7589, -73.9851)  # NYC central point
        
    def optimize_maintenance_route(self, high_priority_bikes: List[Dict], max_bikes_per_route: int = 10) -> Dict:
        """
        Optimize routes for maintenance crews using a simple clustering approach.
        """
        try:
            if not high_priority_bikes:
                return self._create_empty_route_data()
            
            # Extract coordinates
            bikes_with_coords = []
            for bike in high_priority_bikes:
                lat = bike.get('latitude', self.depot_location[0] + random.uniform(-0.1, 0.1))
                lon = bike.get('longitude', self.depot_location[1] + random.uniform(-0.1, 0.1))
                
                if isinstance(lat, str):
                    lat = float(lat) if lat else self.depot_location[0]
                if isinstance(lon, str):
                    lon = float(lon) if lon else self.depot_location[1]
                    
                bikes_with_coords.append({
                    **bike,
                    'latitude': lat,
                    'longitude': lon
                })
            
            # Cluster bikes for route optimization
            clusters = self._create_geographic_clusters(bikes_with_coords, max_bikes_per_route)
            
            # Calculate route metrics
            total_distance = 0
            all_bikes = []
            route_coordinates = []
            
            for cluster in clusters:
                if cluster:
                    cluster_distance = self._calculate_cluster_distance(cluster)
                    total_distance += cluster_distance
                    
                    for bike in cluster:
                        all_bikes.append(bike['bike_id'])
                        route_coordinates.append([bike['longitude'], bike['latitude']])
            
            # Calculate efficiency score (bikes per km)
            efficiency = len(all_bikes) / max(total_distance, 1)
            
            return {
                'bikes': all_bikes,
                'route_coordinates': route_coordinates,
                'total_distance': total_distance,
                'total_time': int(total_distance * 3), # Assume 3 minutes per km
                'efficiency': efficiency,
                'clusters': len(clusters)
            }
            
        except Exception as e:
            logger.error(f"Route optimization failed: {e}")
            return self._create_empty_route_data()
    
    def _create_geographic_clusters(self, bikes: List[Dict], max_bikes_per_cluster: int) -> List[List[Dict]]:
        """Create geographic clusters of bikes for efficient routing."""
        if not bikes:
            return []
        
        # Simple clustering by geographic proximity
        clusters = []
        remaining_bikes = bikes.copy()
        
        while remaining_bikes:
            # Start new cluster with first remaining bike
            seed_bike = remaining_bikes.pop(0)
            cluster = [seed_bike]
            
            # Find nearby bikes to add to cluster
            while len(cluster) < max_bikes_per_cluster and remaining_bikes:
                seed_location = (seed_bike['latitude'], seed_bike['longitude'])
                
                # Find closest bike to seed
                closest_bike = None
                min_distance = float('inf')
                
                for bike in remaining_bikes:
                    bike_location = (bike['latitude'], bike['longitude'])
                    distance = self._calculate_distance(seed_location, bike_location)
                    
                    if distance < min_distance:
                        min_distance = distance
                        closest_bike = bike
                
                if closest_bike and min_distance < 5.0:  # Within 5km radius
                    cluster.append(closest_bike)
                    remaining_bikes.remove(closest_bike)
                else:
                    break
            
            clusters.append(cluster)
        
        return clusters
    
    def _calculate_cluster_distance(self, cluster: List[Dict]) -> float:
        """Calculate total distance for visiting all bikes in a cluster."""
        if len(cluster) <= 1:
            return 0.0
        
        total_distance = 0.0
        
        # Start from depot
        prev_location = self.depot_location
        
        # Visit each bike in cluster
        for bike in cluster:
            bike_location = (bike['latitude'], bike['longitude'])
            distance = self._calculate_distance(prev_location, bike_location)
            total_distance += distance
            prev_location = bike_location
        
        # Return to depot
        total_distance += self._calculate_distance(prev_location, self.depot_location)
        
        return total_distance
    
    def _calculate_distance(self, location1: Tuple[float, float], location2: Tuple[float, float]) -> float:
        """Calculate distance between two geographic coordinates."""
        # Simple euclidean distance approximation
        lat_diff = location1[0] - location2[0]
        lon_diff = location1[1] - location2[1]
        return math.sqrt(lat_diff**2 + lon_diff**2) * 111  # Rough km conversion
    
    def _create_empty_route_data(self) -> Dict:
        """Create empty route data structure."""
        return {
            'bikes': [],
            'route_coordinates': [],
            'total_distance': 0.0,
            'total_time': 0,
            'efficiency': 0.0,
            'clusters': 0
        }
    
    def calculate_route_efficiency(self, route_data: Dict) -> Dict:
        """Calculate efficiency metrics for a route."""
        return {
            'bikes_per_km': len(route_data['bikes']) / max(route_data['total_distance'], 0.1),
            'estimated_fuel_savings': route_data['total_distance'] * 0.15,  # Assuming 0.15L/km
            'time_efficiency': len(route_data['bikes']) / max(route_data['total_time'] / 60, 0.1)  # bikes per hour
        }