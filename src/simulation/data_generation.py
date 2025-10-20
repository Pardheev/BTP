# File: src/simulation/data_generation.py

import numpy as np
import pandas as pd
import random
from typing import Dict, List, Tuple
import os
import json

# --- Import config to get parameter names ---
try:
    # Use relative import since this file is in the same 'simulation' folder
    from .config import DECISION_RECIPES
except ImportError:
    # Fallback for running this file directly
    print("Warning: Could not import DECISION_RECIPES. Using a default list for testing.")
    DECISION_RECIPES = {
        "find_fastest_path": {"parameters": ["traffic_congestion", "average_speed", "road_closure"]},
        "safest_road": {"parameters": ["accident_data", "road_water_level", "pothole_severity_score"]},
        "find_parking": {"parameters": ["parking_slot_availability"]},
        "find_grocessary_shop": {"parameters": ["shop_footfall_count"]},
        "find_medical_shop": {"parameters": ["shop_footfall_count"]},
        "find_shortest_path": {"parameters": ["road_segment_length", "road_closure"]},
    }

# ==============================================================================
# INDIVIDUAL SERIES GENERATOR (Your controlled_series function)
# ==============================================================================

def generate_controlled_series(num_samples: int, base_value: float, min_val: float, 
                             max_val: float, max_variation: float = 0.10, 
                             param_name: str = "parameter") -> np.ndarray:
    """
    Generate a single time series with maximum 10% variation between consecutive points,
    with occasional controlled hikes and gradual falls.
    """
    
    series = np.zeros(num_samples)
    series[0] = base_value
    current_value = base_value
    hike_active = False
    hike_peak = 0
    hike_duration = 0
    hike_counter = 0
    
    for i in range(1, num_samples):
        if hike_active:
            # We're in a hike phase
            hike_counter += 1
            if hike_counter <= hike_duration // 2: # Rising phase
                rise_duration = hike_duration // 2
                if rise_duration == 0: rise_duration = 1
                increment = (hike_peak - current_value) / rise_duration
                new_value = current_value + increment
            else: # Falling phase
                remaining_steps = hike_duration - hike_counter
                if remaining_steps > 0:
                    decrement = (current_value - base_value) / remaining_steps
                    new_value = current_value - decrement
                else:
                    hike_active = False
                    new_value = base_value + random.uniform(-max_variation * base_value, max_variation * base_value)
            
            # Ensure we don't exceed 10% variation
            max_change = abs(current_value) * max_variation
            actual_change = new_value - current_value
            if abs(actual_change) > max_change:
                scale_factor = max_change / (abs(actual_change) + 1e-9)
                new_value = current_value + (actual_change * scale_factor)
                
        else:
            # Normal variation
            variation = random.uniform(-max_variation, max_variation)
            new_value = current_value * (1 + variation)
            
            # Occasionally trigger a hike (1% chance)
            if random.random() < 0.01 and not hike_active:
                hike_active = True
                hike_peak = current_value * (1 + random.uniform(0.15, 0.30)) # 15-30% hike
                hike_peak = min(hike_peak, max_val * 0.9) # Don't exceed 90% of max
                hike_duration = random.randint(20, 50)
                hike_counter = 0
        
        # Apply bounds
        new_value = max(min(new_value, max_val), min_val)
        
        # Ensure strict 10% variation in normal mode
        if not hike_active:
            actual_variation = abs(new_value - current_value) / (abs(current_value) + 1e-9)
            if actual_variation > max_variation * 1.01: # 1% tolerance
                direction = 1 if new_value > current_value else -1
                new_value = current_value * (1 + direction * max_variation * 0.99)
                
        series[i] = new_value
        current_value = new_value
    
    # Add small final noise
    noise = np.random.normal(0, base_value * 0.005, num_samples)
    series = np.clip(series + noise, min_val, max_val)
    
    return series

# ==============================================================================
# STATISTICS CALCULATORS (From your file, plus one for the solver)
# ==============================================================================

def calculate_variation_statistics(series: np.ndarray) -> Dict:
    """Calculate variation statistics for a time series."""
    differences = np.diff(series)
    # Use relative change: change / previous_value
    relative_changes = np.abs(differences) / (np.abs(series[:-1]) + 1e-9)
    
    return {
        'max_variation_pct': np.max(relative_changes) * 100, # as percentage
        'mean_variation_pct': np.mean(relative_changes) * 100,
        'std_variation_pct': np.std(relative_changes) * 100,
        'violations_10pct': np.sum(relative_changes > 0.101) # Count violations > 10.1%
    }

def print_dataset_statistics(df: pd.DataFrame, param_configs: List[Dict]):
    """Print detailed statistics about the generated dataset."""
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
    """
    Calculate statistics in the 'alpha' (volatility) & 'beta' (criticality)
    format required by the MDP solver.
    """
    print("\nCalculating statistics (Alpha & Beta) for MDP Solver...")
    stats_dict = {}
    
    param_names = [config["name"] for config in param_configs if config["name"] in df.columns]

    for param_name in param_names:
        series = df[param_name].values
        # Find the matching config
        config = next((item for item in param_configs if item["name"] == param_name), None)
        if not config: 
            print(f"Warning: No config for {param_name}, skipping stats.")
            continue
        
        # 1. Calculate Alpha (Volatility)
        # Use Mean Absolute Percentage Change (from your stats function)
        if len(series) < 2:
            alpha_volatility = 0.0
        else:
            percent_change = np.abs(np.diff(series)) / (np.abs(series[:-1]) + 1e-9)
            alpha_volatility = np.mean(percent_change)
            
        # 2. Calculate Beta (Criticality)
        # Normalized range: How much of the *possible* range does the data *actually* cover?
        min_val = config.get("min", 0)
        max_val = config.get("max", 1)
        data_min = np.min(series)
        data_max = np.max(series)
        
        full_possible_range = max_val - min_val
        actual_data_range = data_max - data_min
        
        if full_possible_range == 0:
            beta_criticality = 0.5 # Assign a medium criticality for static/binary data
        else:
            beta_criticality = actual_data_range / full_possible_range
            
        stats_dict[param_name] = {
            'mean': float(np.mean(series)),
            'std': float(np.std(series)),
            'min': float(data_min),
            'max': float(data_max),
            'alpha_volatility': float(alpha_volatility), # This is ALPHA
            'beta_criticality': float(np.clip(beta_criticality, 0, 1)) # This is BETA
        }
    print("✅ Statistics calculated.")
    return stats_dict

# ==============================================================================
# MAIN DATA GENERATION FUNCTION
# ==============================================================================
param_types_dict = {
        "traffic_congestion": {"min": 20, "max": 100, "base": 60, "unit": "vehicles/km"},
        "parking_slot_availability": {"min": 0, "max": 1, "base": 0.4, "unit": "bool"}, # Binary
        "pothole_severity_score": {"min": 1, "max": 10, "base": 7, "unit": "score"},
        "average_speed": {"min": 5, "max": 120, "base": 45, "unit": "km/h"},
        "shop_footfall_count": {"min": 0, "max": 500, "base": 150, "unit": "people"},
        "accident_data": {"min": 0, "max": 1, "base": 0.05, "unit": "bool"}, # Binary
        "road_closure": {"min": 0, "max": 1, "base": 0.01, "unit": "bool"}, # Binary
        "road_water_level": {"min": 0, "max": 50, "base": 5, "unit": "cm"},
        "road_segment_length": {"min": 50, "max": 500, "base": 150, "unit": "m"}
        # --- Add any other parameters from config.py here ---
        # e.g., "visibility": {"min": 0, "max": 100, "base": 80, "unit": "%"}
    }
def generate_realistic_data_for_solver(num_samples: int = 10000) -> Tuple[pd.DataFrame, Dict]:
    """
    Generates the dataset and the statistics dictionary needed by the solver.
    This is the main function to be imported by solver.py.
    """
    
    # Get all unique parameter names from config
    all_required_params = list(set(
        param for recipe in DECISION_RECIPES.values() 
        for param in recipe['parameters']
    ))
    num_params = len(all_required_params)
    
    print(f"🎯 Generating {num_samples} samples for {num_params} required parameters...")
    
    parameters_data = {}
    parameter_configs = []
    
    # --- THIS IS THE KEY ---
    # This list maps your config.py parameter names to generator settings
    
    
    for param_name in all_required_params:
        if param_name not in param_types_dict:
            print(f"⚠️ Warning: No config found for '{param_name}'. Using default.")
            param_config = {"name": param_name, "min": 0, "max": 100, "base": 50, "unit": "unknown"}
        else:
            param_config = param_types_dict[param_name]

        parameter_configs.append(param_config) # Store config
        base_value = param_config["base"]
        min_val = param_config["min"]
        max_val = param_config["max"]
        
        print(f"  🔄 Generating {param_name} (range: {min_val}-{max_val})")
        
        # Use simpler generator for binary/static data
        if param_name in ["accident_data", "road_closure"]:
            series = np.random.binomial(1, base_value, num_samples) # base_value is prob
        elif param_name == "parking_slot_availability":
            # Binary but with a pattern
            hours = np.tile(np.arange(24), num_samples // 24 + 1)[:num_samples]
            parking_prob = 0.3 + 0.4 * np.sin(2 * np.pi * (hours - 12) / 24)
            series = np.random.binomial(1, np.clip(parking_prob, 0.05, 0.95), num_samples)
        elif param_name == "road_segment_length":
            series = np.full(num_samples, base_value) # Mostly static
        else:
            # Use the controlled 10% variation generator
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
    
    # Add timestamp information
    df['timestamp'] = pd.date_range(start='2024-01-01', periods=num_samples, freq='H')
    df['hour'] = df['timestamp'].dt.hour
    df['day_of_week'] = df['timestamp'].dt.dayofweek
    
    print(f"\n✅ Generated dataset with {len(df)} samples")
    print_dataset_statistics(df, parameter_configs)
    
    # Calculate statistics in the alpha/beta format
    param_stats = calculate_parameter_statistics(df, parameter_configs)
    
    return df, param_stats

# ==============================================================================
# VISUALIZATION (From your file)
# ==============================================================================

def plot_sample_patterns(df: pd.DataFrame, param_configs: List[Dict], sample_size: int = 200):
    """Plot sample patterns to visualize the controlled variation."""
    try:
        import matplotlib.pyplot as plt
        
        # Plot first 3 available parameters
        param_names_in_df = [config["name"] for config in param_configs if config["name"] in df.columns]
        sample_params_configs = [config for config in param_configs if config["name"] in param_names_in_df][:3]
        
        if not sample_params_configs:
            print("⚠️ No parameters to plot.")
            return
            
        fig, axes = plt.subplots(len(sample_params_configs), 1, figsize=(12, 10))
        if len(sample_params_configs) == 1:
            axes = [axes]
        
        for idx, config in enumerate(sample_params_configs):
            param_name = config["name"]
            sample_data = df[param_name].head(sample_size)
            
            axes[idx].plot(sample_data.index, sample_data.values, 
                           linewidth=1.5, color=f'C{idx}', label=param_name)
            axes[idx].set_title(f'{param_name} - Controlled 10% Variation Pattern')
            axes[idx].set_ylabel(config.get('unit', 'value'))
            axes[idx].grid(True, alpha=0.3)
            axes[idx].legend()
            
            stats = calculate_variation_statistics(sample_data.values)
            axes[idx].text(0.02, 0.98, f"Max variation: {stats['max_variation_pct']:.2f}%\n"
                                     f"Mean variation: {stats['mean_variation_pct']:.2f}%", 
                           transform=axes[idx].transAxes, verticalalignment='top',
                           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        output_filename = 'controlled_variation_patterns.png'
        plt.savefig(output_filename, dpi=300, bbox_inches='tight')
        print(f"📊 Sample patterns saved to '{output_filename}'")
        plt.close()
        
    except ImportError:
        print("⚠️  matplotlib not available - skipping pattern visualization")
    except Exception as e:
        print(f"⚠️  Could not generate plots: {e}")

# ==============================================================================
# MAIN EXECUTION (for testing this file directly)
# ==============================================================================

if __name__ == "__main__":
    print("🧪 Testing Controlled Variation Dataset Generator")
    print("=" * 60)
    
    # Add parent directory to path to find 'simulation'
    import sys
    # This assumes the file is in src/simulation/
    # If it's in src/data/, this path needs to be 'src'
    base_dir = os.path.dirname(os.path.abspath(__file__))
    src_dir = os.path.dirname(base_dir) 
    if src_dir not in sys.path:
        sys.path.append(src_dir)
        
    # Re-import config with correct path
    try:
        from simulation.config import DECISION_RECIPES
    except ImportError:
         print("Error: Could not import config.py even with path adjustment.")
         # Use the fallback defined at the top
    
    # Test with a small dataset
    test_df, test_stats = generate_realistic_data_for_solver(num_samples=1000)
    
    print("\n🎉 Dataset Generation Complete!")
    print(f"\n📋 First 5 samples:")
    print(test_df.head(5).round(2))
    
    print(f"\n📊 Generated Statistics for Solver (alpha/beta):")
    print(json.dumps(test_stats, indent=2))
    
    # Find all configs that were actually generated
    all_configs = [config for config in param_types_dict.values() if config['name'] in test_df.columns]
    plot_sample_patterns(test_df, all_configs)