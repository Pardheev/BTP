import numpy as np
import json
import os
import pandas as pd 
from collections import defaultdict

# --- Import all necessary functions from your project modules ---
from mdp.solver import get_or_generate_brain
from simulation.online_simulator import run_single_online_iteration
from simulation.guass_morkov import run_simulation

def main():
    """
    Main orchestration script. Runs the entire pipeline:
    1. Offline Phase: Generates or loads the MDP policies ("the brain") with accuracy tracking.
    2. Online Phase: Runs the full simulation experiment using the brain.
    3. Results: Saves the final aggregated data for plotting.
    """
    # ==========================================================================
    # PHASE 1: OFFLINE BRAIN GENERATION (or loading from file)
    # ==========================================================================
    print("=" * 70)
    print("                    OFFLINE PHASE: BRAIN GENERATION")
    print("=" * 70)
    
    # NOTE: Now returns accuracy histories as well
    master_policies, param_classifications, accuracy_histories = get_or_generate_brain()
    
    print("\n✅ Offline Phase Complete")
    print(f"   - Generated policies for {len(master_policies)} categories")
    print(f"   - Tracked accuracy for {len(accuracy_histories)} learning curves")

    # ==========================================================================
    # PHASE 1.5: VISUALIZE ACCURACY (Optional but recommended)
    # ==========================================================================
    print("\n" + "=" * 70)
    print("                    ACCURACY VISUALIZATION")
    print("=" * 70)
    
    try:
        from visualization.plot_results import plot_accuracy_curves, plot_average_accuracy_curve
        print("\n📊 Generating accuracy plots...")
        plot_accuracy_curves()
        plot_average_accuracy_curve()
    except ImportError:
        print("\n⚠️  Visualization module not found. Skipping accuracy plots.")
        print("   You can run 'python src/visualization/plot_results.py' separately to generate plots.")

    # ==========================================================================
    # PHASE 2: ONLINE SIMULATION EXPERIMENT
    # ==========================================================================
    print("\n" + "=" * 70)
    print("                    ONLINE PHASE: SIMULATION")
    print("=" * 70)
    
    # --- Define the Experiment Parameters ---
    user_counts_to_simulate = [50, 75, 100, 125, 150, 175, 200]
    iterations_per_count = 100
    
    # This dictionary will store all final results, ready for plotting
    experiment_results = {
        "vs_users": {},
        "vs_time": {},
        "vs_time_requests": {}
    }
    
    # --- Run the Full Experiment ---
    for num_users in user_counts_to_simulate:
        print(f"\n{'─' * 70}")
        print(f"   Simulating {num_users} Users ({iterations_per_count} iterations)")
        print(f"{'─' * 70}")
        
        # Lists to store the totals from each iteration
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
        
        for i in range(iterations_per_count):
            if (i + 1) % 20 == 0:
                print(f"   Progress: {i + 1}/{iterations_per_count} iterations completed...")
            
            # 1. Run low-level simulation to generate spatial/temporal events
            simulation_events = run_simulation(
                num_users=num_users, num_sensors=450, area=(0, 10000, 0, 10000),
                duration=100, mean_speed=50, alpha=0.75
            )
            
            # 2. Run multi-method online simulation
            result = run_single_online_iteration(
                num_users, master_policies, param_classifications, 
                simulation_events=simulation_events, max_no_of_stored_decisions=1000000 
            )
            
            # 3. Aggregate Total Metrics
            run_totals["avg_aoi"].append(result["avg_aoi_for_qos"])
            
            for method in result["sensor_accesses_by_method"].keys():
                run_totals[f"accesses_{method}"].append(result["sensor_accesses_by_method"][method])
                run_totals[f"energy_{method}"].append(result["energy_consumed_by_method"][method])
        
        # --- Aggregate and store the FINAL averaged results for this user count ---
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
        
        print(f"   ✅ Completed simulation for {num_users} users")
        
    print(f"\n{'=' * 70}")
    print("                    ALL EXPERIMENTS COMPLETE")
    print(f"{'=' * 70}")
    
    # ==========================================================================
    # PHASE 3: RESULTS SAVING
    # ==========================================================================
    print("\n💾 Saving results...")
    
    # Save the final, aggregated results to a file for plotting
    with open('simulation_results_for_plotting.json', 'w') as f:
        json.dump(experiment_results, f, indent=2)
    
    print("\n✅ Results saved successfully!")
    print(f"   - Simulation results: 'simulation_results_for_plotting.json'")
    print(f"   - Accuracy history: 'accuracy_history.json'")
    print(f"   - MDP policies: 'master_policies.json'")
    print(f"   - Parameter classifications: 'param_classifications.json'")
    
    print("\n" + "=" * 70)
    print("   📈 You can now generate comparison graphs using the saved data")
    print("=" * 70)


if __name__ == "__main__":
    print("\n")
    print("╔" + "═" * 68 + "╗")
    print("║" + " " * 15 + "SMART CACHING SIMULATION PIPELINE" + " " * 20 + "║")
    print("╚" + "═" * 68 + "╝")
    print("\n")
    
    # Ensure necessary modules are imported correctly when running main
    from simulation.guass_morkov import run_simulation
    main()
    
    print("\n✨ Pipeline execution complete! ✨\n")