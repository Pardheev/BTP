# File: sem7/src/simulation/online_simulator.py

import numpy as np
import math
import random
from collections import defaultdict, OrderedDict 

# --- Import project-specific functions (placeholders) ---
from .guass_morkov import run_simulation, find_nearest_sensor 
from .config import DECISION_RECIPES

# --- Simulation Cost & Time Parameters ---
COST_SENSOR_FETCH_ENERGY = 2
COST_CACHE_LOOKUP_ENERGY = 1
TIME_SENSOR_FETCH_MS = 50
TIME_CACHE_LOOKUP_MS = 5
MAX_AOI = 100
DQ_MAP_TIME_LIMIT_SEC = 99

# --- Helper Functions (Re-included for completeness) ---

def get_params_for_dq(dq_number):
    """Helper function to map a DQ number to its required parameters."""
    # Assuming DECISION_RECIPES is accessible and correctly populated
    recipe_key = list(DECISION_RECIPES.keys())[dq_number % len(DECISION_RECIPES)]
    return DECISION_RECIPES[recipe_key]["parameters"]

def check_dec_safe_access(category_tuple):
    """
    Dec-Safe Rule: Access if parameter category has at least one 'High' or 'Medium_Medium'.
    """
    if not category_tuple or len(category_tuple) != 2:
        return True
        
    volatility, criticality = category_tuple
    
    if ('High' in volatility and 'High' in criticality)or ('High' in volatility and 'medium' in criticality) or ('medium' in volatility and 'High' in criticality):
        return True
    
    if volatility == 'Medium' and criticality == 'Medium':
        return True
        
    return False

# --- Main Simulation Function with Energy Calculation ---

def run_single_online_iteration(num_users, master_policies, param_classifications, simulation_events=None, max_no_of_stored_decisions=15):
    """
    Runs ONE full online simulation iteration, calculating sensor accesses and 
    total energy consumed for all four methods.
    """
    if simulation_events is None:
        # Fallback for testing, should be correctly implemented by user
        simulation_events = run_simulation(
            num_users=num_users, num_sensors=450, area=(0, 10000, 0, 1000),
            duration=100, mean_speed=15, alpha=0.75
        )
        
    all_requests = simulation_events["requests"]
    static_sensors = simulation_events["static_sensors"]

    # --- INITIALIZE DATABASES AND COUNTERS ---
    
    # DB for AAC-Safe (MDP-based, LRU cache)
    aac_safe_db = OrderedDict()
    
    # DB for DQ-Map: Tracks the last time (time_step) a parameter was fetched.
    dq_map_db = {} 
    
    # General metric: Total requests processed (used to calculate Lookups for all methods)
    total_requests_processed = 0

    # Access Counters (Fetches only)
    access_counters = {
        "safe_aas": 0,
        "dq_map": 0,
        "dec_safe": 0,
        "aac_safe": 0,
    }
    
    # Energy Counters (Will be calculated at the end using fetched and looked up counts)
    energy_counters = {
        "safe_aas": 0.0,
        "dq_map": 0.0,
        "dec_safe": 0.0,
        "aac_safe": 0.0,
    }

    # General metrics for AAC-Safe
    aoi_at_decision_time = []
    
    # --- SIMULATION CORE LOOP ---
    for request in all_requests:
        user_id, user_x, user_y, request_id, time_step, dq_list = request
        user_coords = (user_x, user_y)
        nearest_sensor_id, _ = find_nearest_sensor(user_coords, static_sensors)
        
        for dq in dq_list:
            required_params = get_params_for_dq(dq)
            
            for param in required_params:
                db_key = (nearest_sensor_id, param)
                
                # Increment total requests processed by all methods
                total_requests_processed += 1 
                
                # --- Get Category Info ---
                category_data = param_classifications.get(param)
                category_tuple = tuple(category_data) if category_data else ('Unknown', 'Unknown')
                
                # -------------------------------------------------------------------
                # 1. Safe-aaS Logic: Always Fetch (100% Fetches)
                # -------------------------------------------------------------------
                access_counters["safe_aas"] += 1
                
                
                # -------------------------------------------------------------------
                # 2. DQ-Map Logic: Time-based Fetch (4 sec limit)
                # -------------------------------------------------------------------
                dq_last_access_time = dq_map_db.get(db_key, -DQ_MAP_TIME_LIMIT_SEC)
                
                if (time_step - dq_last_access_time) > DQ_MAP_TIME_LIMIT_SEC:
                    access_counters["dq_map"] += 1
                    dq_map_db[db_key] = time_step # Update last access time
                # Note: If DQ-Map does NOT fetch, it constitutes a Lookup.
                
                
                # -------------------------------------------------------------------
                # 3. Dec-Safe Logic: Category-based Fetch
                # -------------------------------------------------------------------
                if check_dec_safe_access(category_tuple):
                    access_counters["dec_safe"] += 1
                # Note: If Dec-Safe does NOT fetch, it constitutes a Lookup.

                # -------------------------------------------------------------------
                # 4. AAC-Safe Logic: MDP-based Fetch/Cache (Core Logic)
                # -------------------------------------------------------------------
                
                # A. Prepare for decision
                aac_current_aoi = aac_safe_db.get(db_key, MAX_AOI)
                
                if db_key in aac_safe_db:
                    aac_safe_db.move_to_end(db_key) 
                    
                aoi_at_decision_time.append(aac_current_aoi) 

                # B. Determine action (FETCH=1 or CACHE=0)
                aac_action = 1 # Default to FETCH
                policy_key = category_tuple
                
                if aac_current_aoi != MAX_AOI and policy_key in master_policies:
                    policy = master_policies[policy_key]
                    action_index = min(aac_current_aoi - 1, len(policy) - 1)
                    aac_action = policy[action_index]
                
                # C. Execute action
                if aac_action == 1: # FETCH (Sensor Access)
                    access_counters["aac_safe"] += 1 
                    # Update cache and apply LRU eviction
                    aac_safe_db[db_key] = 1 
                    if len(aac_safe_db) > max_no_of_stored_decisions:
                        aac_safe_db.popitem(last=False) 
                        
                # Note: If AAC-Safe does NOT fetch, it constitutes a Lookup.


    # --- FINAL ENERGY CALCULATION FOR ALL METHODS ---

    # Calculate Total Lookups needed by the system
    total_lookups = total_requests_processed

    # 1. Safe-aaS Energy: Every request is a fetch.
    energy_counters["safe_aas"] = total_lookups * COST_SENSOR_FETCH_ENERGY

    # 2. Other Methods: Energy = (Fetches * FetchCost) + (Lookups * LookupCost)
    # Lookups = Total Requests - Fetches
    
    for method in ["dq_map", "dec_safe", "aac_safe"]:
        fetches = access_counters[method]
        lookups = total_lookups - fetches
        
        # NOTE: A lookup is essentially a successful cache hit OR a simple check 
        # that results in no fetch. Since Total Requests is the total number of 
        # times the system was asked for a parameter, Lookups = Total Requests - Fetches.
        
        if lookups < 0: # Should not happen if logic is perfect, but defensive programming
             lookups = 0 
             
        energy_counters[method] = (fetches * COST_SENSOR_FETCH_ENERGY) + \
                                  (lookups * COST_CACHE_LOOKUP_ENERGY)
                                  
    # --- FINAL RETURN ---
    
    avg_aoi = np.mean(aoi_at_decision_time) if aoi_at_decision_time else 0

    return {
        "avg_aoi_for_qos": avg_aoi, 
        # Return total energy for all methods
        "energy_consumed_by_method": energy_counters, 
        # Return all sensor accesses counts for comparison
        "sensor_accesses_by_method": access_counters, 
    }

