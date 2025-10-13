import numpy as np
import json
import os
import pandas as pd 
from collections import defaultdict

# --- Import all necessary functions from your project modules ---
from mdp.solver import get_or_generate_brain
from simulation.online_simulator import run_single_online_iteration
from simulation.guass_morkov import run_simulation # Need this to pre-run for request counts

def main():
    """
    Main orchestration script. Runs the entire pipeline:
    1. Offline Phase: Generates or loads the MDP policies ("the brain").
    2. Online Phase: Runs the full simulation experiment using the brain.
    3. Results: Saves the final aggregated data for plotting.
    """
    # ==========================================================================
    # PHASE 1: OFFLINE BRAIN GENERATION (or loading from file)
    # ==========================================================================
    print("--- Running Offline Phase ---")
    # NOTE: Assuming mdp.solver.get_or_generate_brain is correctly implemented
    master_policies, param_classifications = get_or_generate_brain()
    print("--- Offline Phase Complete ---")

    # ==========================================================================
    # PHASE 2: ONLINE SIMULATION EXPERIMENT
    # ==========================================================================
    print("\n--- Running Online Phase ---")
    
    # --- Define the Experiment Parameters ---
    user_counts_to_simulate = [50, 75, 100, 125, 150, 175, 200]
    iterations_per_count = 100
    
    # This dictionary will store all final results, ready for plotting
    experiment_results = {
        "vs_users": {},
        "vs_time": {},
        "vs_time_requests": {}
    }
    # Temporary variable to hold the static parameter count map (G4 data)
    final_category_parameters = defaultdict(lambda: defaultdict(list))
    
    # --- Run the Full Experiment ---
    for num_users in user_counts_to_simulate:
        print(f"\n--- Starting Experiment for {num_users} Users ({iterations_per_count} iterations) ---")
        
        # Lists to store the totals from each of the 100 iterations. 
        # Must track separate metrics for the four methods.
        run_totals = {
            "avg_aoi": [], 
            "accesses_safe_aas": [],
            "accesses_dq_map": [],
            "accesses_dec_safe": [],
            "accesses_aac_safe": [],
            "energy_safe_aas": [],
            "energy_dq_map": [],
            "energy_dec_safe": [],
            "energy_aac_safe": [],
        }
        
        # Dicts to aggregate time-series data across the 100 iterations
        time_series_agg = {
            "accesses": defaultdict(lambda: defaultdict(list)), # Stores: [method][time] -> [list of values]
            "energy": defaultdict(lambda: defaultdict(list)),   # Stores: [method][time] -> [list of values]
            "requests": defaultdict(list) 
        }
        
        for i in range(iterations_per_count):
            # 1. Run low-level simulation to generate spatial/temporal events
            simulation_events = run_simulation(
                num_users=num_users, num_sensors=450, area=(0, 10000, 0, 10000),
                duration=100, mean_speed=50, alpha=0.75
            )
            
            # 2. Run multi-method online simulation
            # Note: max_no_of_stored_decisions is set to a high number to simulate unlimited cache capacity 
            # for the first version, as requested in the previous turn (1,000,000).
            result = run_single_online_iteration(
                num_users, master_policies, param_classifications, 
                simulation_events=simulation_events, max_no_of_stored_decisions=1000000 
            )
            
            # 3. Aggregate Total Metrics for "vs Users" Plot
            run_totals["avg_aoi"].append(result["avg_aoi_for_qos"])
            
            # Aggregate Access and Energy for ALL four methods
            for method in result["sensor_accesses_by_method"].keys():
                run_totals[f"accesses_{method}"].append(result["sensor_accesses_by_method"][method])
                run_totals[f"energy_{method}"].append(result["energy_consumed_by_method"][method])

            # 4. Aggregate Static Category Counts
            # for category_tuple, param_count in result["parameters_per_category"].items():
            #     final_category_parameters[category_tuple][num_users].append(param_count)
            
            # 5. Aggregate Time-Series Data (if implemented in online_simulator)
            # NOTE: Your AAC-Safe method does not return time-series for access/energy, 
            # but the basic template is preserved here if you add it later.
            # for t, val in result.get("accesses_over_time", {}).items():
            #     time_series_agg["accesses"][method][t].append(val)
            # for t, val in result.get("energy_over_time", {}).items():
            #     time_series_agg["energy"][method][t].append(val)
            # for t, val in result.get("requests_over_time", {}).items():
            #     time_series_agg["requests"][t].append(val)
            
        # --- Aggregate and store the FINAL averaged results for this user count ---
        
        # Data for "vs Users" plot (Sensor Access, Energy, AoI)
        # Store individual metrics for comparison plots
        experiment_results["vs_users"][num_users] = {
            "avg_aoi_for_qos": np.mean(run_totals["avg_aoi"]),
            "accesses_safe_aas": np.mean(run_totals["accesses_safe_aas"]),
            "accesses_dq_map": np.mean(run_totals["accesses_dq_map"]),
            "accesses_dec_safe": np.mean(run_totals["accesses_dec_safe"]),
            "accesses_aac_safe": np.mean(run_totals["accesses_aac_safe"]),
            "energy_safe_aas": np.mean(run_totals["energy_safe_aas"]),
            "energy_dq_map": np.mean(run_totals["energy_dq_map"]),
            "energy_dec_safe": np.mean(run_totals["energy_dec_safe"]),
            "energy_aac_safe": np.mean(run_totals["energy_aac_safe"]),
        }
        
        # Data for "vs Time" plot (Placeholder/Future use)
        # Note: This is currently empty since your single-run function didn't return aggregated time-series by method
        # experiment_results["vs_time"][num_users] = {
        #      "time_steps": [],
        #      "avg_sensor_accesses_over_time": [],
        #      "avg_energy_over_time": [],
        # }
        # experiment_results["vs_time_requests"][num_users] = {
        #      "time_steps": [],
        #      "avg_requests_over_time": [],
        # }
        
    # 6. Final processing of Static Category Data
    # category_plot_data = {}
    # for category_tuple, data_by_user in final_category_parameters.items():
    #     category_name = f"{category_tuple[0]}_{category_tuple[1]}"
    #     category_plot_data[category_name] = {}
    #     for user_count, param_count_list in data_by_user.items():
    #         # Average the static parameter count across 100 runs
    #         category_plot_data[category_name][user_count] = np.mean(param_count_list)
            
    # experiment_results["vs_users_by_category_static"] = category_plot_data
    
    print("\n--- All Experiments Complete ---")
    
    # ==========================================================================
    # PHASE 3: RESULTS SAVING
    # ==========================================================================
    
    # Save the final, aggregated results to a file for plotting
    with open('simulation_results_for_plotting.json', 'w') as f:
        json.dump(experiment_results, f, indent=2)
    print("\nFinal results saved to 'simulation_results_for_plotting.json'")
    print("This file contains all the data you need for your comparison graphs. 📈")


if __name__ == "__main__":
    # Ensure necessary modules are imported correctly when running main
    from simulation.guass_morkov import run_simulation # Required by main() for event generation
    main()