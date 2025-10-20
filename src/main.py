# File: src/main.py

import numpy as np
import json
import os
import pandas as pd 
from collections import defaultdict
import traceback

# --- NEW: Import type hints ---
from typing import Dict, List, Tuple

# --- Import project-specific functions ---
from mdp.solver import get_or_generate_brain
# Import the new data generator
from simulation.data_generation import generate_realistic_data_for_solver
# Import config for the testbed
from simulation.config import DECISION_RECIPES

# ==============================================================================
# NEW TESTBED SIMULATION
# ==============================================================================

def calculate_local_volatility(data_chunk: np.ndarray) -> float:
    """Calculates the mean absolute percentage change for a small chunk of data."""
    if len(data_chunk) < 2:
        return 0.0
    percent_change = np.abs(np.diff(data_chunk)) / (np.abs(data_chunk[:-1]) + 1e-9)
    return np.mean(percent_change)

def select_policy(local_volatility: float, policies: Dict) -> Tuple[np.ndarray, str]:
    """Selects the best pre-trained policy based on current volatility."""
    # These thresholds define the switching points
    if local_volatility < 0.15: # 15%
        policy = policies.get("low_volatility")
        name = "low"
    elif local_volatility < 0.35: # 35%
        policy = policies.get("med_volatility")
        name = "med"
    else:
        policy = policies.get("high_volatility")
        name = "high"
        
    # Fallback if policy is missing
    if policy is None:
        print("  ERROR: Could not find matching policy! Defaulting to 'low_volatility'.")
        policy = policies.get("low_volatility")
        name = "low (fallback)"
        
    return policy, name

def run_testbed_simulation(policies: Dict, dataset: pd.DataFrame, param_name: str, 
                           chunk_size: int = 10, error_threshold_pct: float = 0.30) -> List:
    """
    Runs the full testbed simulation for a single parameter.
    - Calculates volatility every 'chunk_size' steps.
    - Dynamically switches policy.
    - Calculates accuracy based on the 30% error rule.
    
    Returns:
        List of [chunk_start_index, chunk_accuracy] pairs.
    """
    print(f"\n--- Running Testbed for: {param_name} ---")
    
    if param_name not in dataset.columns:
        print(f"  ERROR: {param_name} not in dataset. Skipping.")
        return []
        
    param_data = dataset[param_name].values
    num_samples = len(param_data)
    
    # Simulation state variables
    current_aoi = 0 # Start at 0 (fresh)
    cached_value = param_data[0]
    
    # Policy variables
    current_policy_name = "none"
    current_policy, current_policy_name = select_policy(0, policies) # Start with low-vol policy
    if current_policy is None:
        print("  ERROR: 'low_volatility' policy not found! Aborting.")
        return []
    
    # Get max_aoi from the policy length
    max_aoi = len(current_policy) - 1 
    
    # Accuracy tracking
    results_over_time = []
    chunk_correct_decisions = 0
    chunk_total_decisions = 0

    for t in range(1, num_samples):
        # --- 1. Dynamic Policy Switching (Every 'chunk_size' steps) ---
        if t % chunk_size == 0:
            # End of a chunk, record accuracy
            if chunk_total_decisions > 0:
                chunk_accuracy = chunk_correct_decisions / chunk_total_decisions
                results_over_time.append([t - chunk_size, chunk_accuracy])
                print(f"  Interval {t-chunk_size}-{t}: Policy='{current_policy_name}', Accuracy={chunk_accuracy:.4f}")
            
            # Reset chunk stats
            chunk_correct_decisions = 0
            chunk_total_decisions = 0
            
            # Calculate volatility of the *next* chunk to decide on policy
            next_chunk = param_data[t : t + chunk_size]
            local_volatility = calculate_local_volatility(next_chunk)
            
            # Select the best policy for this new volatility
            current_policy, current_policy_name = select_policy(local_volatility, policies)
            if current_policy is None:
                 print(f"  ERROR: Policy '{current_policy_name}' not found! Using 'low_volatility' as fallback.")
                 current_policy = policies["low_volatility"]

        # --- 2. Make a Decision using the *current* policy ---
        actual_current_value = param_data[t]
        aoi_index = min(current_aoi, max_aoi) # Get policy index (0 to max_aoi)
        
        action = current_policy[aoi_index] # Get action (0=Cache, 1=Fetch)
        
        # --- 3. Evaluate the Decision (Your 30% Rule) ---
        error_pct = abs(actual_current_value - cached_value) / (abs(cached_value) + 1e-9)
        correct = False
        
        if action == 0: # Policy chose CACHE
            if error_pct <= error_threshold_pct:
                correct = True # TRUE NEGATIVE
            # else: FALSE NEGATIVE (Missed a fetch)
            
            current_aoi = min(current_aoi + 1, max_aoi)
            # cached_value remains the same
            
        else: # Policy chose FETCH
            if error_pct > error_threshold_pct:
                correct = True # TRUE POSITIVE
            # else: FALSE POSITIVE (Unnecessary fetch)
            
            current_aoi = 0 # Reset AoI
            cached_value = actual_current_value # Update cache
            
        if correct:
            chunk_correct_decisions += 1
        chunk_total_decisions += 1
        
    # Add the last partial chunk
    if chunk_total_decisions > 0:
        chunk_accuracy = chunk_correct_decisions / chunk_total_decisions
        results_over_time.append([num_samples - (num_samples % chunk_size), chunk_accuracy])
        print(f"  Interval {num_samples - (num_samples % chunk_size)}-{num_samples}: Policy='{current_policy_name}', Accuracy={chunk_accuracy:.4f}")

    return results_over_time

# ==============================================================================
# MAIN FUNCTION
# ==============================================================================

def main():
    """
    Main orchestration script.
    1. Offline Phase: Train specialist policies (Low/Med/High Volatility).
    2. Online Phase (COMMENTED OUT): Run testbed simulation.
    3. Results (COMMENTED OUT): Save accuracy-over-time plots.
    """
    # ==========================================================================
    # PHASE 1: OFFLINE BRAIN GENERATION
    # ==========================================================================
    print("=" * 70)
    print("                    OFFLINE PHASE: POLICY TRAINING")
    print("=" * 70)
    
    master_policies, convergence_hist = get_or_generate_brain(
        force_retrain=True, # Set True to re-train policies
        max_aoi_mdp=50,     # Max AoI for policies
        q_episodes=5000   # Training episodes
    )
    
    print("\n✅ Offline Training Complete")
    print(f"   - Generated/Loaded policies for: {list(master_policies.keys())}")


    # ==========================================================================
    # PHASE 2: TESTBED SIMULATION (COMMENTED OUT)
    # ==========================================================================
    
    print("\n" + "=" * 70)
    print("                    TESTBED SIMULATION PHASE (COMMENTED OUT)")
    print("=" * 70)
    
    # --- THIS ENTIRE SECTION IS COMMENTED OUT AS REQUESTED ---
    
    # print("Loading realistic dataset...")
    # # Generate 10,000 samples for the test
    # dataset, param_stats = generate_realistic_data_for_solver(num_samples=10000)
    
    # # 2. Run the testbed for each parameter
    # all_test_accuracies = {}
    
    # # Get list of parameters to test (all unique params from config)
    # all_params_to_test = list(set(
    #     param for recipe in DECISION_RECIPES.values() 
    #     for param in recipe['parameters']
    # ))
    
    # for param_name in all_params_to_test:
    #     if param_name not in dataset.columns:
    #         print(f"Skipping {param_name}, not in generated dataset.")
    #         continue
            
    #     test_accuracy_pairs = run_testbed_simulation(
    #         policies=master_policies,
    #         dataset=dataset,
    #         param_name=param_name,
    #         chunk_size=10, # Calculate volatility every 10 steps
    #         error_threshold_pct=0.30 # Your 30% error rule
    #     )
    #     all_test_accuracies[param_name] = test_accuracy_pairs
        
    # print(f"\n{'=' * 70}")
    # print("                    ALL SIMULATIONS COMPLETE")
    # print(f"{'=' * 70}")
    
    # ==========================================================================
    # PHASE 3: RESULTS SAVING (COMMENTED OUT)
    # ==========================================================================
    
    # print("\n💾 Saving results...")
    
    # # Save the detailed test accuracy curves
    # test_accuracy_path = "dynamic_test_accuracy.json"
    # try:
    #     with open(test_accuracy_path, 'w') as f:
    #         json.dump(all_test_accuracies, f, indent=2)
    #     print(f"   - Dynamic test accuracy saved to: '{test_accuracy_path}'")
    # except Exception as e:
    #     print(f"   - ERROR saving test accuracy: {e}")
        
    # # Calculate and print overall average accuracy
    # overall_accuracies = []
    # for param, results in all_test_accuracies.items():
    #     avg_acc = np.mean([acc for chunk, acc in results])
    #     print(f"   - Overall Average Accuracy for '{param}': {avg_acc:.4f}")
    #     overall_accuracies.append(avg_acc)
        
    # final_avg = np.mean(overall_accuracies)
    # print(f"\n   - 👑 FINAL MODEL ACCURACY (Avg across all params): {final_avg:.4f}")
    
    # print("\n" + "=" * 70)
    # print("   📈 You can now plot the results from 'dynamic_test_accuracy.json'")
    # print("=" * 70)

    # --- END OF COMMENTED OUT SECTION ---


if __name__ == "__main__":
    print("\n")
    print("╔" + "═" * 68 + "╗")
    print("║" + " " * 11 + "DYNAMIC MDP POLICY SIMULATION (Alpha/Beta Driven)" + " " * 12 + "║")
    print("╚" + "═" * 68 + "╝")
    print("\n")
    
    main()
    
    print("\n✨ Pipeline execution complete! ✨\n")