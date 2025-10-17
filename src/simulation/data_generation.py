# File: src/data_generation.py

import numpy as np
import pandas as pd
from scipy import stats # Keep scipy if needed, though not used in this version
import random
import json

def generate_realistic_parameter_data(num_samples=10000):
    """
    Generate realistic time-series data for different parameter types,
    including parameters from DECISION_RECIPES.
    """
    parameters_data = {}
    
    # Time component (hours of the day)
    hours = np.tile(np.arange(24), num_samples // 24 + 1)[:num_samples]
    
    # --- Parameters from DECISION_RECIPES ---

    # road_segment_length: Mostly static, assume a few predefined lengths
    segment_lengths = [100, 150, 200, 250, 300] # Example lengths in meters
    parameters_data['road_segment_length'] = np.random.choice(segment_lengths, num_samples, p=[0.1, 0.2, 0.4, 0.2, 0.1])

    # road_closure: Binary, rare events
    # Assume a very low probability (e.g., 0.5% chance at any given time)
    parameters_data['road_closure'] = np.random.binomial(1, 0.005, num_samples)

    # traffic_congestion: follows daily patterns with noise (As you defined)
    traffic_base = 30 + 40 * np.sin(2 * np.pi * (hours - 7) / 24) # Peak at 7 AM/PM
    traffic_noise = np.random.normal(0, 10, num_samples)
    parameters_data['traffic_congestion'] = np.clip(traffic_base + traffic_noise, 0, 100) # Scale 0-100

    # average_speed: Inversely related to traffic congestion, with some noise
    # Base speed inversely proportional to congestion
    speed_base = 60 - parameters_data['traffic_congestion'] * 0.4 
    speed_noise = np.random.normal(0, 5, num_samples)
    parameters_data['average_speed'] = np.clip(speed_base + speed_noise, 5, 80) # Speed in km/h

    # parking_slot_availability: binary with temporal patterns (As you defined)
    parking_prob = 0.3 + 0.4 * np.sin(2 * np.pi * (hours - 12) / 24) # More available around noon
    parameters_data['parking_slot_availability'] = np.random.binomial(1, np.clip(parking_prob, 0.1, 0.9), num_samples) # Ensure prob is valid

    # shop_footfall_count: follows business patterns (As you defined)
    footfall_base = 50 + 30 * np.sin(2 * np.pi * (hours - 14) / 24) # Peak around 2 PM
    weekend_effect = np.where((hours >= 22) | (hours <= 6), 0.5, 1.0) # Lower at night
    parameters_data['shop_footfall_count'] = np.clip(footfall_base * weekend_effect + np.random.normal(0, 15, num_samples), 0, 200)

    # accident_data: rare events, slightly higher during rush hour (As you defined)
    accident_prob = 0.01 + 0.01 * np.sin(2 * np.pi * (hours - 17) / 24)**2 # Higher probability around 5 PM
    parameters_data['accident_data'] = np.random.binomial(1, np.clip(accident_prob, 0.001, 0.05), num_samples) # Binary: 0=No Accident, 1=Accident

    # road_water_level: Mostly zero, with occasional increases (e.g., rain events)
    rain_prob = 0.02 # Chance of rain starting
    dry_prob = 0.3   # Chance of rain stopping
    water_level = 0
    water_levels = []
    is_raining = False
    for i in range(num_samples):
        if is_raining:
            water_level = min(water_level + random.uniform(0.5, 2.0), 15) # Increase during rain, max 15cm
            if random.random() < dry_prob:
                is_raining = False
        else:
            water_level = max(water_level - random.uniform(0.1, 0.5), 0) # Decrease when not raining
            if random.random() < rain_prob:
                is_raining = True
        water_levels.append(water_level)
    parameters_data['road_water_level'] = np.array(water_levels)


    # pothole_severity_score: Starts low, occasional increases, slow decay
    severity = 1.0
    severities = []
    increase_prob = 0.01 # Chance of severity increasing
    decrease_rate = 0.005 # Slow natural repair/smoothing
    for i in range(num_samples):
        if random.random() < increase_prob:
            severity += random.uniform(1, 5) # Pothole gets worse
        severity = max(0, severity - decrease_rate * severity) # Natural decay
        severities.append(severity)
    parameters_data['pothole_severity_score'] = np.clip(np.array(severities), 0, 50) # Scale 0-50

    return pd.DataFrame(parameters_data)


def calculate_parameter_statistics(df):
    """
    Calculate meaningful statistics for MDP state definition or analysis.
    (Note: This might be an alternative way to get volatility/criticality)
    """
    stats_dict = {}
    for column in df.columns:
        # Ensure data is numeric before calculating stats
        numeric_data = pd.to_numeric(df[column], errors='coerce').dropna()
        if numeric_data.empty:
            stats_dict[column] = {
                'mean': 0, 'std': 0, 'volatility': 0,
                'criticality': 0, 'update_frequency': 0
            }
            continue

        diff_std = numeric_data.diff().std()
        val_range = numeric_data.max() - numeric_data.min()
        update_freq = (numeric_data.diff().fillna(0) != 0).mean() if len(numeric_data) > 1 else 0

        stats_dict[column] = {
            'mean': numeric_data.mean(),
            'std': numeric_data.std(),
            # Volatility: Standard deviation of the *changes* in the value
            'volatility': diff_std if pd.notna(diff_std) else 0,
            # Criticality: Range of observed values
            'criticality': val_range if pd.notna(val_range) else 0,
            # Update Frequency: How often the value changes
            'update_frequency': update_freq
        }
    return stats_dict

# --- Example Usage (Optional - for testing this file directly) ---
if __name__ == '__main__':
    realistic_data = generate_realistic_parameter_data(num_samples=2000)
    print("Generated Realistic Data Sample:")
    print(realistic_data.head())
    print("\nCalculated Statistics:")
    parameter_stats = calculate_parameter_statistics(realistic_data)
    print(json.dumps(parameter_stats, indent=2))

    # Check if all required parameters from config are present
    from simulation.config import DECISION_RECIPES
    all_required_params = {param for recipe in DECISION_RECIPES.values() for param in recipe['parameters']}
    generated_params = set(realistic_data.columns)
    missing_params = all_required_params - generated_params
    if missing_params:
        print(f"\nWarning: The following parameters required by DECISION_RECIPES were not generated:")
        print(missing_params)
    else:
        print("\nAll parameters required by DECISION_RECIPES are present in the generated data.")