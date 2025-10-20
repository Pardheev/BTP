# File: src/mdp/solver.py

import numpy as np
import json
import os
import pandas as pd
from collections import defaultdict
import math
import random
import traceback

# --- Import project-specific functions ---
# No data generation imports needed here anymore
from simulation.config import DECISION_RECIPES 

# ==============================================================================
# AOI-ONLY MDP SOLVER (Using Q-Learning)
# ==============================================================================

class SimpleAOI_MDP:
    """
    A simple MDP solver that uses Q-Learning.
    The state is ONLY the Age of Information (AoI).
    The rewards are determined by alpha (volatility) and beta (criticality).
    """
    def __init__(self, alpha, beta, max_aoi=50, fetch_cost=10):
        self.alpha = alpha # Volatility
        self.beta = beta   # Criticality
        self.max_aoi = max_aoi
        self.fetch_cost = fetch_cost
        
        self.num_states = max_aoi + 1 # States 0 (fresh) to max_aoi (stale)
        self.num_actions = 2          # 0: CACHE, 1: FETCH
        self.q_table = np.zeros((self.num_states, self.num_actions))
            
    def calculate_reward(self, aoi_state, action):
        """ Calculates the reward for taking an action in a given state. """
        if action == 1: # FETCH
            # Give a small positive reward for fetching, offset by cost
            # This encourages fetching when unsure
            return 5 - self.fetch_cost 
        
        # action == 0 (CACHE)
        # Cost is a function of alpha (volatility) and beta (criticality)
        
        # Scale alpha (0-1) to be an exponent (1.0-2.0)
        exponent = 1.0 + self.alpha 
        # Scale beta (0-1) to be a cost multiplier (1-11)
        cost_multiplier = 1 + (self.beta * 10) 
        
        # Cost of caching stale data
        cost_of_caching = cost_multiplier * (aoi_state ** exponent)
        
        # Reward is negative cost. Add a small positive reward for caching fresh data.
        if aoi_state < 5: # Reward for correctly caching fresh data
            return 1.0
        else:
            return -cost_of_caching

    def solve(self, num_episodes=2000, gamma=0.9, learning_rate=0.1, epsilon=0.1):
        """ Solve the MDP using Q-Learning to find the optimal policy. """
        print(f"  Solving AoI-only MDP (alpha={self.alpha:.2f}, beta={self.beta:.2f})...")
        convergence_history = [] # Tracks Q-value for a sample state
        
        for episode in range(num_episodes):
            current_state = random.randint(0, self.max_aoi) # Random start state
            
            # Epsilon-greedy action selection
            if random.uniform(0, 1) < epsilon:
                action = random.choice([0, 1]) # Explore
            else:
                action = np.argmax(self.q_table[current_state, :]) # Exploit

            # Get reward
            reward = self.calculate_reward(current_state, action)

            # --- Simulate action and get next state ---
            if action == 1: # FETCH
                next_state = 0 # AoI resets to 0
            else: # CACHE
                next_state = min(current_state + 1, self.max_aoi) # AoI increases
                
            # --- Q-Learning Update (Bellman Equation) ---
            old_value = self.q_table[current_state, action]
            next_max = np.max(self.q_table[next_state, :]) # Expected future reward
            
            new_value = (1 - learning_rate) * old_value + learning_rate * (reward + gamma * next_max)
            self.q_table[current_state, action] = new_value
            
            # Track convergence of a sample Q-value
            if episode % (num_episodes // 20) == 0: # Print 20 times
                q_value_sample = self.q_table[self.max_aoi // 2, 0] # Q(state=mid_aoi, action=CACHE)
                convergence_history.append([episode, q_value_sample])

        final_policy = np.argmax(self.q_table, axis=1)
        
        q_value_sample = self.q_table[self.max_aoi // 2, 0]
        convergence_history.append([num_episodes, q_value_sample])
        print(f"  ...MDP Solved. Final Q(mid, cache) = {q_value_sample:.2f}")
        
        return final_policy, convergence_history

# ==============================================================================
# MASTER FUNCTION (This is what main.py will import)
# ==============================================================================

def get_or_generate_brain(policy_path="master_policies.json",
                          convergence_history_path="training_convergence.json",
                          force_retrain=False,
                          max_aoi_mdp=50,
                          q_episodes=5000): # More episodes for better training
    """
    Trains a set of "specialist" policies for different volatility levels.
    This function no longer performs testing.
    
    Returns:
        tuple: (master_policies, convergence_histories)
    """
    print("=" * 70)
    print("               OFFLINE POLICY TRAINING PHASE")
    print("=" * 70)
    
    if (not force_retrain and
        os.path.exists(policy_path) and
        os.path.exists(convergence_history_path)):
        
        print("Loading pre-trained policies from cache...")
        with open(policy_path, 'r') as f:
            master_policies = json.load(f)
            # Convert policies from list back to numpy array for the testbed
            for key in master_policies:
                master_policies[key] = np.array(master_policies[key])
                
        with open(convergence_history_path, 'r') as f:
            convergence_histories = json.load(f)
        print("Policies loaded.")
        return master_policies, convergence_histories

    print("No cached policies found or force_retrain=True. Training new policies...")
    
    master_policies = {}
    convergence_histories = {}
    
    # --- Define our "specialist" policies ---
    # We use (alpha, beta) pairs.
    # Alpha = Volatility (0.05=low, 0.20=med, 0.50=high)
    # Beta = Criticality (we'll use 0.5 for all, assuming medium importance)
    policy_definitions = {
        "low_volatility": (0.05, 0.5),  # Low alpha, medium beta
        "med_volatility": (0.20, 0.5),  # Medium alpha, medium beta
        "high_volatility": (0.50, 0.5), # High alpha, medium beta
    }
    
    for name, (alpha, beta) in policy_definitions.items():
        print(f"\n--- Training '{name}' Policy ---")
        mdp = SimpleAOI_MDP(alpha=alpha, beta=beta, max_aoi=max_aoi_mdp, fetch_cost=10)
        policy, convergence = mdp.solve(num_episodes=q_episodes)
        
        master_policies[name] = policy.tolist() # Save as list for JSON
        convergence_histories[name] = convergence
        
    # --- Save policies and convergence ---
    print("\n💾 Saving trained policies and convergence data...")
    try:
        with open(policy_path, 'w') as f:
            json.dump(master_policies, f, indent=2)
        print(f"Policies saved to '{policy_path}'")
    except Exception as e:
        print(f"Error saving policies: {e}")

    try:
        with open(convergence_history_path, 'w') as f:
            json.dump(convergence_histories, f, indent=2)
        print(f"Convergence histories saved to '{convergence_history_path}'")
    except Exception as e:
        print(f"Error saving convergence histories: {e}")
        
    print("\n✅ Offline Training Complete.")
    
    # Convert back to numpy arrays for returning
    for key in master_policies:
        master_policies[key] = np.array(master_policies[key])
        
    return master_policies, convergence_histories

# ==============================================================================
# MAIN EXECUTION (for testing this file directly)
# ==============================================================================

if __name__ == "__main__":
    print("="*70)
    print("             Testing MDP Solver (Policy Generation)")
    print("="*70)
    
    # Add parent directory to path to find 'simulation'
    import sys
    base_dir = os.path.dirname(os.path.abspath(__file__))
    src_dir = os.path.dirname(base_dir) 
    if src_dir not in sys.path:
        sys.path.append(src_dir)
        
    get_or_generate_brain(force_retrain=True, q_episodes=5000, max_aoi_mdp=50)
    
    print("\n" + "="*70)
    print("             MDP Solver Test Complete")
    print("="*70)