import numpy as np
import pandas as pd
import random
from typing import Dict, List, Tuple
import os
import json

# --- Import config to get parameter names ---
try:
    from src.simulation.config import DECISION_RECIPES
except ImportError:
    print("Warning: Could not import DECISION_RECIPES. Using a default list for testing.")
    DECISION_RECIPES = {
        "find_fastest_path": {"parameters": ["traffic_congestion", "average_speed", "road_closure"]},
        "safest_road": {"parameters": ["accident_data", "road_water_level", "pothole_severity_score"]},
        "find_parking": {"parameters": ["parking_slot_availability"]},
        "find_grocessary_shop": {"parameters": ["shop_footfall_count"]},
        "find_medical_shop": {"parameters": ["shop_footfall_count"]},
        "find_shortest_path": {"parameters": ["road_segment_length", "road_closure"]},
    }

# ====================================================================
# Controlled time series generator
def generate_controlled_series(num_samples: int, base_value: float, min_val: float,
                               max_val: float, max_variation: float = 0.10,
                               param_name: str = "parameter") -> np.ndarray:
    series = np.zeros(num_samples)
    series[0] = base_value
    current_value = base_value
    hike_active = False
    hike_peak = 0
    hike_duration = 0
    hike_counter = 0

    for i in range(1, num_samples):
        if hike_active:
            hike_counter += 1
            if hike_counter <= hike_duration // 2:
                rise_duration = hike_duration // 2
                if rise_duration == 0:
                    rise_duration = 1
                increment = (hike_peak - current_value) / rise_duration
                new_value = current_value + increment
            else:
                remaining_steps = hike_duration - hike_counter
                if remaining_steps > 0:
                    decrement = (current_value - base_value) / remaining_steps
                    new_value = current_value - decrement
                else:
                    hike_active = False
                    new_value = base_value + random.uniform(-max_variation * base_value, max_variation * base_value)

            max_change = abs(current_value) * max_variation
            actual_change = new_value - current_value
            if abs(actual_change) > max_change:
                scale_factor = max_change / (abs(actual_change) + 1e-9)
                new_value = current_value + (actual_change * scale_factor)

        else:
            variation = random.uniform(-max_variation, max_variation)
            new_value = current_value * (1 + variation)

            if random.random() < 0.01 and not hike_active:
                hike_active = True
                hike_peak = current_value * (1 + random.uniform(0.15, 0.30))
                hike_peak = min(hike_peak, max_val * 0.9)
                hike_duration = random.randint(20, 50)
                hike_counter = 0

        new_value = max(min(new_value, max_val), min_val)

        if not hike_active:
            actual_variation = abs(new_value - current_value) / (abs(current_value) + 1e-9)
            if actual_variation > max_variation * 1.01:
                direction = 1 if new_value > current_value else -1
                new_value = current_value * (1 + direction * max_variation * 0.99)

        series[i] = new_value
        current_value = new_value

    noise = np.random.normal(0, base_value * 0.005, num_samples)
    series = np.clip(series + noise, min_val, max_val)

    return series

# ====================================================================
# Variation statistics
def calculate_variation_statistics(series: np.ndarray) -> Dict:
    differences = np.diff(series)
    relative_changes = np.abs(differences) / (np.abs(series[:-1]) + 1e-9)

    return {
        'max_variation_pct': np.max(relative_changes) * 100,
        'mean_variation_pct': np.mean(relative_changes) * 100,
        'std_variation_pct': np.std(relative_changes) * 100,
        'violations_10pct': np.sum(relative_changes > 0.101)
    }

def print_dataset_statistics(df: pd.DataFrame, param_configs: List[Dict]):
    print("\n📊 DATASET VARIATION STATISTICS")
    print("=" * 80)
    print(f"{'Parameter':<25} {'Max % Change':<12} {'Mean % Change':<12} {'Std % Change':<12} {'>10% Violations':<15}")
    print("-" * 80)

    total_violations = 0
    param_names_in_df = [config["name"] for config in param_configs if config["name"] in df.columns]

    for param_name in param_names_in_df:
        series = df[param_name].values
        stats = calculate_variation_statistics(series)
        violations = stats['violations_10pct']
        total_violations += violations

        print(f"{param_name:<25} {stats['max_variation_pct']:>10.2f}% {stats['mean_variation_pct']:>10.2f}% "
              f"{stats['std_variation_pct']:>10.2f}% {violations:>14}")

    print("-" * 80)
    total_changes = (len(df) - 1) * len(param_names_in_df)
    if total_changes > 0:
        violation_percentage = (total_violations / total_changes) * 100
        print(f"{'TOTAL/AVERAGE':<25} {'':<12} {'':<12} {'':<12} {total_violations:>14} ({violation_percentage:.3f}%)")

        if violation_percentage > 1.0:
            print(f"⚠️  Warning: {violation_percentage:.2f}% of changes may exceed 10% (due to hikes/noise)")
        else:
            print(f"✅ Excellent: Only {violation_percentage:.3f}% of changes exceed 10% variation")
    else:
        print("No variation statistics to report.")

def calculate_parameter_statistics(df: pd.DataFrame, param_configs: List[Dict]) -> Dict:
    print("\nCalculating statistics (Alpha & Beta) for MDP Solver...")
    stats_dict = {}

    param_names = [config["name"] for config in param_configs if config["name"] in df.columns]

    for param_name in param_names:
        series = df[param_name].values
        config = next((item for item in param_configs if item["name"] == param_name), None)
        if not config:
            print(f"Warning: No config for {param_name}, skipping stats.")
            continue

        if len(series) < 2:
            alpha_volatility = 0.0
        else:
            percent_change = np.abs(np.diff(series)) / (np.abs(series[:-1]) + 1e-9)
            alpha_volatility = np.mean(percent_change)

        min_val = config.get("min", 0)
        max_val = config.get("max", 1)
        data_min = np.min(series)
        data_max = np.max(series)

        full_possible_range = max_val - min_val
        actual_data_range = data_max - data_min

        if full_possible_range == 0:
            beta_criticality = 0.5
        else:
            beta_criticality = actual_data_range / full_possible_range

        stats_dict[param_name] = {
            'mean': float(np.mean(series)),
            'std': float(np.std(series)),
            'min': float(data_min),
            'max': float(data_max),
            'alpha_volatility': float(alpha_volatility),
            'beta_criticality': float(np.clip(beta_criticality, 0, 1))
        }
    print("✅ Statistics calculated.")
    return stats_dict

# ====================================================================
# Parameter configurations (your param_types_dict)
param_types_dict = {
    "traffic_congestion": {"min": 20, "max": 100, "base": 60, "unit": "vehicles/km"},
    "parking_slot_availability": {"min": 0, "max": 1, "base": 0.4, "unit": "bool"},
    "pothole_severity_score": {"min": 1, "max": 10, "base": 7, "unit": "score"},
    "average_speed": {"min": 5, "max": 120, "base": 45, "unit": "km/h"},
    "shop_footfall_count": {"min": 0, "max": 500, "base": 150, "unit": "people"},
    "accident_data": {"min": 0, "max": 1, "base": 0.05, "unit": "bool"},
    "road_closure": {"min": 0, "max": 1, "base": 0.01, "unit": "bool"},
    "road_water_level": {"min": 0, "max": 50, "base": 5, "unit": "cm"},
    "road_segment_length": {"min": 50, "max": 2000, "base": 700, "unit": "meters"},
}

# ====================================================================
# Main data generator function
def generate_realistic_data_for_solver(num_samples: int = 10000) -> Tuple[pd.DataFrame, Dict]:
    all_required_params = list(set(
        param for recipe in DECISION_RECIPES.values()
        for param in recipe['parameters']
    ))
    num_params = len(all_required_params)
    
    print(f"🎯 Generating {num_samples} samples for {num_params} required parameters...")
    
    parameters_data = {}
    parameter_configs = []
    
    for param_name in all_required_params:
        if param_name not in param_types_dict:
            param_config = {"name": param_name, "min": 0, "max": 100, "base": 50, "unit": "unknown"}
        else:
            param_config = dict(param_types_dict[param_name])  # Make a copy of dict to avoid mutation
            param_config["name"] = param_name
        
        parameter_configs.append(param_config)
        base_value = param_config["base"]
        min_val = param_config["min"]
        max_val = param_config["max"]
        
        print(f"  🔄 Generating {param_name} (range: {min_val}-{max_val})")
        
        if param_name in ["accident_data", "road_closure"]:
            # Boolean parameters with binomial distribution
            series = np.random.binomial(1, base_value, num_samples)
        elif param_name == "parking_slot_availability":
            # Simulate parking availability varying over 24 hours with sinusoidal pattern
            hours = np.tile(np.arange(24), num_samples // 24 + 1)[:num_samples]
            parking_prob = 0.3 + 0.4 * np.sin(2 * np.pi * (hours - 12) / 24)
            series = np.random.binomial(1, np.clip(parking_prob, 0.05, 0.95), num_samples)
        elif param_name == "road_segment_length":
            # Constant value for road segment length
            series = np.full(num_samples, base_value)
        else:
            # For continuous parameters, generate controlled series
            series = generate_controlled_series(
                num_samples=num_samples,
                base_value=base_value,
                min_val=min_val,
                max_val=max_val,
                max_variation=0.10,
                param_name=param_name
            )
        
        parameters_data[param_name] = series
    
    df = pd.DataFrame(parameters_data)
    
    # Add timestamp and time features
    df['timestamp'] = pd.date_range(start='2024-01-01', periods=num_samples, freq='H')
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.dayofweek
    
    print(f"\n✅ Generated dataset with {len(df)} samples")
    
    print_dataset_statistics(df, parameter_configs)
    
    param_stats = calculate_parameter_statistics(df, parameter_configs)
    
    return df, param_stats

# ====================================================================
# Main execution block
if __name__ == "__main__":
    num_samples = 1000
    test_df, test_stats = generate_realistic_data_for_solver(num_samples=num_samples)
    
    # Save dataset for inspection if needed
    output_dir = "output_data"
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, "generated_dataset.csv")
    test_df.to_csv(csv_path, index=False)
    print(f"\n💾 Dataset saved to {csv_path}")

    # Optionally save stats as json
    stats_path = os.path.join(output_dir, "parameter_stats.json")
    with open(stats_path, "w") as f:
        json.dump(test_stats, f, indent=4)
    print(f"💾 Parameter stats saved to {stats_path}")
