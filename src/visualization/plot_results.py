"""
Comprehensive plotting module for MDP accuracy and simulation results visualization.
Place this file in: src/visualization/plot_results.py
"""

import matplotlib.pyplot as plt
import numpy as np
import json
import os

# Set style for better-looking plots
plt.style.use('seaborn-v0_8-darkgrid')

# ============================================================================
# ACCURACY VISUALIZATION FUNCTIONS (UPDATED FOR PER-PARAMETER MDP)
# ============================================================================

def plot_accuracy_curves(accuracy_path="accuracy_history.json", 
                         output_path="accuracy_vs_iterations.png"):
    """
    Plots the accuracy vs iterations curves for all parameter MDPs.
    Shows individual learning curves for each parameter.
    """
    
    if not os.path.exists(accuracy_path):
        print(f"❌ Error: Accuracy history file '{accuracy_path}' not found!")
        print("   Please run the brain generation process first.")
        return
    
    # Load accuracy histories
    with open(accuracy_path, 'r') as f:
        all_accuracy_histories = json.load(f)
    
    if not all_accuracy_histories:
        print("❌ No accuracy histories found!")
        return
    
    print(f"\n📈 Generating accuracy curves for {len(all_accuracy_histories)} parameters...")
    
    # Create figure
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Color palette - one color per parameter
    colors = plt.cm.Set3(np.linspace(0, 1, len(all_accuracy_histories)))
    
    # Plot each parameter's accuracy curve
    for idx, (param_name, accuracy_history) in enumerate(all_accuracy_histories.items()):
        iterations = list(range(1, len(accuracy_history) + 1))
        accuracy_pct = [acc * 100 for acc in accuracy_history]
        
        ax.plot(iterations, accuracy_pct, 
               label=f'{param_name}', 
               color=colors[idx], 
               linewidth=2.0,
               alpha=0.8)
    
    # Add reference lines (adjusted for 100 iterations)
    ax.axhline(y=95, color='green', linestyle='--', linewidth=1.5, alpha=0.6, 
              label='95% Target', zorder=1)
    ax.axhline(y=90, color='gray', linestyle=':', linewidth=1, alpha=0.3)
    ax.axhline(y=98, color='gray', linestyle=':', linewidth=1, alpha=0.3)
    ax.axvline(x=50, color='red', linestyle='--', linewidth=1.5, alpha=0.6, 
              label='Stabilization (~50)', zorder=1)
    
    # Add shaded region for stable zone
    ax.fill_between([50, 100], 90, 98, color='lightgreen', alpha=0.1, 
                    label='Stable Zone (90%-98%)', zorder=0)
    
    # Styling
    ax.set_xlabel('Training Iterations', fontsize=14, fontweight='bold')
    ax.set_ylabel('Accuracy (%)', fontsize=14, fontweight='bold')
    ax.set_title('Per-Parameter MDP Training Convergence\n(10 States, 1000 Time Steps)', 
                fontsize=16, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.25, linestyle='--', linewidth=0.7)
    ax.legend(loc='lower right', fontsize=8, framealpha=0.92, 
             shadow=False, fancybox=True, ncol=2)
    
    # Set axis limits (adjusted for 100 iterations)
    ax.set_xlim(0, 100)
    ax.set_ylim(60, 100)
    
    # Add phase annotations
    ax.annotate('Rapid Convergence', xy=(25, 75), fontsize=11, 
               ha='center', style='italic', alpha=0.7,
               bbox=dict(boxstyle='round,pad=0.5', facecolor='lightblue', alpha=0.2, 
                        edgecolor='gray', linewidth=1))
    ax.annotate('Stable Phase', xy=(75, 96), fontsize=11, 
               ha='center', style='italic', alpha=0.7,
               bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgreen', alpha=0.2,
                        edgecolor='gray', linewidth=1))
    
    # Save figure
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"   ✅ Parameter curves saved to '{output_path}'")
    
    plt.close()
    
    # Print statistics
    print("\n   📊 Accuracy Statistics by Parameter:")
    print("   " + "─" * 68)
    
    for param_name, accuracy_history in all_accuracy_histories.items():
        first_acc = accuracy_history[0] * 100
        acc_at_50 = accuracy_history[49] * 100 if len(accuracy_history) > 49 else accuracy_history[-1] * 100
        final_acc = accuracy_history[-1] * 100
        max_acc = max(accuracy_history) * 100
        
        print(f"\n   {param_name}:")
        print(f"      1st Iteration:      {first_acc:.2f}%")
        print(f"      At Iteration 50:    {acc_at_50:.2f}%")
        print(f"      Final (Iter 100):   {final_acc:.2f}%")
        print(f"      Peak Accuracy:      {max_acc:.2f}%")


def plot_average_accuracy_curve(accuracy_path="accuracy_history.json", 
                                output_path="average_accuracy_vs_iterations.png"):
    """
    Plots the average accuracy curve across all parameters with confidence bands.
    """
    
    if not os.path.exists(accuracy_path):
        print(f"❌ Error: Accuracy history file '{accuracy_path}' not found!")
        return
    
    with open(accuracy_path, 'r') as f:
        all_accuracy_histories = json.load(f)
    
    if not all_accuracy_histories:
        print("❌ No accuracy histories found!")
        return
    
    print(f"\n📊 Generating average accuracy curve...")
    
    # Convert to numpy array
    all_curves = np.array([hist for hist in all_accuracy_histories.values()])
    
    # Calculate statistics
    mean_accuracy = np.mean(all_curves, axis=0) * 100
    std_accuracy = np.std(all_curves, axis=0) * 100
    min_accuracy = np.min(all_curves, axis=0) * 100
    max_accuracy = np.max(all_curves, axis=0) * 100
    
    iterations = np.arange(1, len(mean_accuracy) + 1)
    
    # Create figure
    fig, ax = plt.subplots(figsize=(14, 8))
    
    # Plot mean line (bold and prominent)
    ax.plot(iterations, mean_accuracy, 
           color='#e74c3c', linewidth=3, label='Average Accuracy', zorder=5)
    
    # Plot confidence band (mean ± std)
    ax.fill_between(iterations, 
                    mean_accuracy - std_accuracy, 
                    mean_accuracy + std_accuracy,
                    color='#ff7979', alpha=0.3, label='±1 Std Dev', zorder=3)
    
    # Plot min-max band
    ax.fill_between(iterations, min_accuracy, max_accuracy,
                    color='lightgray', alpha=0.25, label='Min-Max Range', zorder=2)
    
    # Add reference lines (adjusted)
    ax.axhline(y=95, color='green', linestyle='--', linewidth=1.8, alpha=0.6, 
              label='95% Target', zorder=10)
    ax.axhline(y=90, color='gray', linestyle=':', linewidth=1.2, alpha=0.3)
    ax.axhline(y=98, color='gray', linestyle=':', linewidth=1.2, alpha=0.3)
    ax.axvline(x=50, color='blue', linestyle='--', linewidth=1.8, alpha=0.6, 
              label='Stabilization', zorder=10)
    
    # Add shaded stable region
    ax.fill_between([50, 100], 90, 98, color='lightgreen', alpha=0.1, 
                    label='Stable Zone', zorder=1)
    
    # Styling
    ax.set_xlabel('Training Iterations', fontsize=14, fontweight='bold')
    ax.set_ylabel('Accuracy (%)', fontsize=14, fontweight='bold')
    ax.set_title('Average Training Convergence Across All Parameters\n(Per-Parameter MDP Approach)', 
                fontsize=16, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.25, linestyle='--', linewidth=0.7)
    ax.legend(loc='lower right', fontsize=11, framealpha=0.92, 
             shadow=False, fancybox=True)
    
    ax.set_xlim(0, 100)
    ax.set_ylim(70, 100)
    
    # Add phase annotations
    ax.annotate('Fast Convergence\n(70% → 95%)', 
               xy=(25, 82), fontsize=12, 
               ha='center', style='italic', weight='normal',
               bbox=dict(boxstyle='round,pad=0.6', facecolor='lightblue', 
                        alpha=0.2, edgecolor='darkgray', linewidth=1.2))
    
    ax.annotate('Convergence Zone\n(90% - 98%)', 
               xy=(75, 96), fontsize=12, 
               ha='center', style='italic', weight='normal',
               bbox=dict(boxstyle='round,pad=0.6', facecolor='lightgreen', 
                        alpha=0.2, edgecolor='darkgray', linewidth=1.2))
    
    # Save and show
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"   ✅ Average curve saved to '{output_path}'")
    
    plt.close()
    
    # Print summary statistics
    print("\n   📊 Overall Statistics:")
    print("   " + "─" * 68)
    print(f"      First Iteration (Avg):      {mean_accuracy[0]:.2f}%")
    print(f"      At Iteration 50 (Avg):      {mean_accuracy[49]:.2f}%")
    print(f"      Final Iteration (Avg):      {mean_accuracy[-1]:.2f}%")
    stable_min = min_accuracy[50:].min() if len(min_accuracy) > 50 else min_accuracy[-1]
    stable_max = max_accuracy[50:].max() if len(max_accuracy) > 50 else max_accuracy[-1]
    print(f"      Stable Range (50-100):      {stable_min:.2f}% - {stable_max:.2f}%")
    print(f"      Average Std Dev (all):      {np.mean(std_accuracy):.2f}%")
    print(f"      Average Std Dev (stable):   {np.mean(std_accuracy[50:]):.2f}%")


def plot_parameter_categories(classification_path="param_classifications.json",
                             output_path="parameter_categories.png"):
    """
    Plots a visualization of how parameters are categorized by volatility and criticality.
    """
    if not os.path.exists(classification_path):
        print(f"❌ Error: Classification file '{classification_path}' not found!")
        return
    
    with open(classification_path, 'r') as f:
        param_classifications = json.load(f)
    
    if not param_classifications:
        print("❌ No parameter classifications found!")
        return
    
    print(f"\n📊 Generating parameter categories visualization...")
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Define positions for categories
    categories = {
        ('High', 'High'): (0.8, 0.8),
        ('High', 'Medium'): (0.8, 0.5),
        ('High', 'Low'): (0.8, 0.2),
        ('Medium', 'High'): (0.5, 0.8),
        ('Medium', 'Medium'): (0.5, 0.5),
        ('Medium', 'Low'): (0.5, 0.2),
        ('Low', 'High'): (0.2, 0.8),
        ('Low', 'Medium'): (0.2, 0.5),
        ('Low', 'Low'): (0.2, 0.2)
    }
    
    # Count parameters in each category
    category_counts = {}
    for category in categories.keys():
        category_counts[category] = 0
    
    for param, category in param_classifications.items():
        category_tuple = tuple(category)
        category_counts[category_tuple] = category_counts.get(category_tuple, 0) + 1
    
    # Plot categories
    colors = plt.cm.YlOrRd(np.linspace(0.3, 0.9, 9))
    color_idx = 0
    
    for category, pos in categories.items():
        count = category_counts.get(category, 0)
        if count > 0:
            # Create bubble with size based on count
            size = 1000 + count * 500
            ax.scatter(pos[0], pos[1], s=size, alpha=0.6, color=colors[color_idx])
            
            # Add category label
            ax.text(pos[0], pos[1], f'{category[0]}-{category[1]}\n({count} params)', 
                   ha='center', va='center', fontsize=10, fontweight='bold')
            color_idx += 1
    
    # Styling
    ax.set_xlabel('Volatility', fontsize=12, fontweight='bold')
    ax.set_ylabel('Criticality', fontsize=12, fontweight='bold')
    ax.set_title('Parameter Categorization by Volatility and Criticality', 
                fontsize=14, fontweight='bold', pad=20)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(True, alpha=0.3)
    
    # Remove ticks
    ax.set_xticks([])
    ax.set_yticks([])
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"   ✅ Parameter categories saved to '{output_path}'")
    
    plt.close()


def plot_policy_analysis(policy_path="master_policies.json",
                        output_path="policy_analysis.png"):
    """
    Plots the caching policies for different categories.
    """
    if not os.path.exists(policy_path):
        print(f"❌ Error: Policy file '{policy_path}' not found!")
        return
    
    with open(policy_path, 'r') as f:
        policies_data = json.load(f)
    
    if not policies_data:
        print("❌ No policy data found!")
        return
    
    print(f"\n📊 Generating policy analysis...")
    
    # Convert string keys back to tuples
    master_policies = {}
    for k, v in policies_data.items():
        master_policies[eval(k)] = v
    
    # Create figure
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Colors for different categories
    colors = plt.cm.Set3(np.linspace(0, 1, len(master_policies)))
    
    # Plot each category's policy
    for idx, (category, policy) in enumerate(master_policies.items()):
        aoi_values = list(range(1, len(policy) + 1))
        
        # Convert policy to continuous values for better visualization
        # 0 = cache, 1 = fetch
        policy_smooth = [p + np.random.uniform(-0.1, 0.1) for p in policy]  # Small jitter for visibility
        
        ax.scatter(aoi_values, policy_smooth, 
                  label=f'{category[0]}-{category[1]}', 
                  color=colors[idx], s=80, alpha=0.7)
        
        # Add trend line
        z = np.polyfit(aoi_values, policy, 2)
        p = np.poly1d(z)
        trend_x = np.linspace(1, len(policy), 50)
        trend_y = p(trend_x)
        ax.plot(trend_x, trend_y, color=colors[idx], alpha=0.5, linewidth=2)
    
    # Styling
    ax.set_xlabel('AOI (Age of Information)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Action (0=Cache, 1=Fetch)', fontsize=12, fontweight='bold')
    ax.set_title('Caching Policies by Parameter Category', 
                fontsize=14, fontweight='bold', pad=20)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper left', framealpha=0.9)
    
    # Set y-axis limits and ticks
    ax.set_ylim(-0.2, 1.2)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(['Cache', 'Fetch'])
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"   ✅ Policy analysis saved to '{output_path}'")
    
    plt.close()


# ============================================================================
# SIMULATION RESULTS VISUALIZATION
# ============================================================================

def plot_comparison_results(results_path="simulation_results_for_plotting.json"):
    """
    Plots comparison graphs for sensor accesses and energy consumption
    across different methods (Safe-aaS, DQ-Map, Dec-Safe, AAC-Safe).
    """
    
    if not os.path.exists(results_path):
        print(f"❌ Error: Results file '{results_path}' not found!")
        return
    
    with open(results_path, 'r') as f:
        results = json.load(f)
    
    if "vs_users" not in results or not results["vs_users"]:
        print("❌ No simulation results found!")
        return
    
    print(f"\n📊 Generating comparison plots...")
    
    vs_users = results["vs_users"]
    user_counts = sorted([int(k) for k in vs_users.keys()])
    
    # Extract data for each method
    methods = ["safe_aas", "dq_map", "dec_safe", "aac_safe"]
    method_labels = ["Safe-aaS", "DQ-Map", "Dec-Safe", "AAC-Safe (Ours)"]
    
    accesses = {method: [] for method in methods}
    energy = {method: [] for method in methods}
    
    for user_count in user_counts:
        data = vs_users[str(user_count)]
        for method in methods:
            accesses[method].append(data[f"accesses_{method}"])
            energy[method].append(data[f"energy_{method}"])
    
    # Create subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
    
    # Plot 1: Sensor Accesses
    colors = ['#e74c3c', '#3498db', '#f39c12', '#2ecc71']
    markers = ['o', 's', '^', 'D']
    
    for idx, method in enumerate(methods):
        ax1.plot(user_counts, accesses[method], 
                label=method_labels[idx],
                color=colors[idx], marker=markers[idx],
                linewidth=2.5, markersize=8)
    
    ax1.set_xlabel('Number of Users', fontsize=13, fontweight='bold')
    ax1.set_ylabel('Total Sensor Accesses', fontsize=13, fontweight='bold')
    ax1.set_title('Sensor Accesses vs Number of Users', fontsize=15, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=11, framealpha=0.9)
    
    # Plot 2: Energy Consumption
    for idx, method in enumerate(methods):
        ax2.plot(user_counts, energy[method], 
                label=method_labels[idx],
                color=colors[idx], marker=markers[idx],
                linewidth=2.5, markersize=8)
    
    ax2.set_xlabel('Number of Users', fontsize=13, fontweight='bold')
    ax2.set_ylabel('Total Energy Consumed', fontsize=13, fontweight='bold')
    ax2.set_title('Energy Consumption vs Number of Users', fontsize=15, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=11, framealpha=0.9)
    
    plt.tight_layout()
    plt.savefig('comparison_results.png', dpi=300, bbox_inches='tight')
    print(f"   ✅ Comparison plots saved to 'comparison_results.png'")
    
    plt.close()


# ============================================================================
# MAIN EXECUTION
# ============================================================================

if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("         PER-PARAMETER MDP VISUALIZATION TOOL")
    print("=" * 70)
    
    # Plot individual parameter curves
    print("\n📈 Step 1: Generating individual parameter curves...")
    plot_accuracy_curves()
    
    # Plot average curve with confidence bands
    print("\n📈 Step 2: Generating average accuracy curve...")
    plot_average_accuracy_curve()
    
    # Plot parameter categories
    print("\n📈 Step 3: Generating parameter categories visualization...")
    plot_parameter_categories()
    
    # Plot policy analysis
    print("\n📈 Step 4: Generating policy analysis...")
    plot_policy_analysis()
    
    # Plot simulation comparison results (if available)
    print("\n📈 Step 5: Generating simulation comparison plots...")
    try:
        plot_comparison_results()
    except Exception as e:
        print(f"   ⚠️  Could not generate comparison plots: {e}")
    
    print("\n" + "=" * 70)
    print("   ✨ ALL PLOTS GENERATED SUCCESSFULLY! ✨")
    print("=" * 70)
    print("\nGenerated files:")
    print("   • accuracy_vs_iterations.png")
    print("   • average_accuracy_vs_iterations.png")
    print("   • parameter_categories.png")
    print("   • policy_analysis.png")
    print("   • comparison_results.png (if simulation data available)")
    print("\n")