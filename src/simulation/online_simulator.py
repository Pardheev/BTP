import numpy as np
import math
import random
from collections import defaultdict, OrderedDict

# --- Import project-specific functions ---
from .guass_morkov import run_simulation, find_nearest_sensor
from .config import DECISION_RECIPES

# --- Simulation Cost & Time Parameters ---
COST_SENSOR_FETCH_ENERGY = 2
COST_CACHE_LOOKUP_ENERGY = 1
TIME_SENSOR_FETCH_MS = 50
TIME_CACHE_LOOKUP_MS = 5
MAX_AOI = 100
DQ_MAP_TIME_LIMIT_SEC = 99

# --- Helper Functions ---

def get_params_for_dq(dq_number):
    """Helper function to map a DQ number to its required parameters."""
    recipe_keys = list(DECISION_RECIPES.keys())
    if not recipe_keys:
        return []
    recipe_key = recipe_keys[dq_number % len(recipe_keys)]
    return DECISION_RECIPES.get(recipe_key, {}).get("parameters", [])

def check_dec_safe_access(category_tuple):
    """
    Dec-Safe Rule: Access if parameter category has High Volatility or High Criticality,
    or if both are Medium.
    """
    if not category_tuple or len(category_tuple) != 2:
        return True

    volatility, criticality = category_tuple

    if volatility == 'High' or criticality == 'High':
        return True
    if volatility == 'Medium' and criticality == 'Medium':
        return True

    return False

def get_current_hour(time_step):
    """Get current hour (0-23) based on simulation time step."""
    return int(time_step % 24)

# --- Main Simulation Function ---

def run_single_online_iteration(num_users, master_policies, param_classifications, 
                               parameter_stats=None, simulation_events=None, 
                               max_no_of_stored_decisions=15):
    """
    Runs ONE full online simulation iteration using category-based MDP policies.
    
    Args:
        num_users (int): Number of users
        master_policies (dict): Category-based policies {('High','High'): [policy_array], ...}
        param_classifications (dict): Maps parameter names to categories
        parameter_stats (dict): Statistics for each parameter (for future enhancement)
        simulation_events (dict): Pre-generated simulation events
        max_no_of_stored_decisions (int): Max items in AAC-Safe cache
    """
    if simulation_events is None:
        # Fallback for testing
        simulation_events = run_simulation(
            num_users=num_users, num_sensors=450, area=(0, 10000, 0, 10000),
            duration=100, mean_speed=50, alpha=0.75
        )

    all_requests = simulation_events["requests"]
    static_sensors = simulation_events["static_sensors"]

    # --- INITIALIZE DATABASES AND COUNTERS ---
    
    # AAC-Safe cache: key: (sensor_id, param_name), value: last_fetch_time
    aac_safe_cache = OrderedDict()
    
    # DQ-Map cache: key: (sensor_id, param_name), value: last_fetch_time  
    dq_map_db = {}
    
    # Counters
    total_requests_processed = 0
    access_counters = defaultdict(int)
    energy_counters = defaultdict(float)
    aoi_at_decision_time = []

    # --- SIMULATION CORE LOOP ---
    for request in all_requests:
        user_id, user_x, user_y, request_id, time_step, dq_list = request
        user_coords = (user_x, user_y)
        nearest_sensor_id, _ = find_nearest_sensor(user_coords, static_sensors)
        
        for dq in dq_list:
            required_params = get_params_for_dq(dq)
            
            for param_name in required_params:
                db_key = (nearest_sensor_id, param_name)
                total_requests_processed += 1
                
                # Get parameter category for Dec-Safe and AAC-Safe
                category = param_classifications.get(param_name, ('Unknown', 'Unknown'))
                
                # -------------------------------------------------------------------
                # 1. Safe-aaS Logic: Always Fetch
                # -------------------------------------------------------------------
                access_counters["safe_aas"] += 1
                
                # -------------------------------------------------------------------
                # 2. DQ-Map Logic: Time-based Fetch
                # -------------------------------------------------------------------
                dq_last_fetch_time = dq_map_db.get(db_key, -DQ_MAP_TIME_LIMIT_SEC - 1)
                if (time_step - dq_last_fetch_time) > DQ_MAP_TIME_LIMIT_SEC:
                    access_counters["dq_map"] += 1
                    dq_map_db[db_key] = time_step
                
                # -------------------------------------------------------------------
                # 3. Dec-Safe Logic: Category-based Fetch
                # -------------------------------------------------------------------
                if check_dec_safe_access(category):
                    access_counters["dec_safe"] += 1

                # -------------------------------------------------------------------
                # 4. AAC-Safe Logic: MDP-based Fetch/Cache
                # -------------------------------------------------------------------
                
                # Get current AOI from cache
                if db_key in aac_safe_cache:
                    last_fetch_time = aac_safe_cache[db_key]
                    current_aoi = time_step - last_fetch_time
                    # Move to end for LRU
                    aac_safe_cache.move_to_end(db_key)
                else:
                    current_aoi = MAX_AOI  # If not in cache, assume maximum staleness
                
                aoi_at_decision_time.append(current_aoi)
                
                # Get the policy for this parameter's category
                policy = master_policies.get(category)
                if policy is None:
                    # Default policy: fetch if AOI >= 10
                    aac_action = 1 if current_aoi >= 10 else 0
                else:
                    # The policy array is for AOI=1 to max_aoi
                    # If current_aoi is beyond policy length, use the last action
                    aoi_index = min(current_aoi, len(policy)) - 1  # -1 because policy index starts at 0 for AOI=1
                    aac_action = policy[aoi_index]
                
                # Execute action
                if aac_action == 1:  # FETCH
                    access_counters["aac_safe"] += 1
                    aac_safe_cache[db_key] = time_step
                    if len(aac_safe_cache) > max_no_of_stored_decisions:
                        aac_safe_cache.popitem(last=False)

    # --- FINAL ENERGY CALCULATION FOR ALL METHODS ---
    total_lookups = total_requests_processed

    # 1. Safe-aaS Energy: Every request is a fetch.
    energy_counters["safe_aas"] = total_lookups * COST_SENSOR_FETCH_ENERGY

    # 2. Other Methods: Energy = (Fetches * FetchCost) + (Lookups * LookupCost)
    for method in ["dq_map", "dec_safe", "aac_safe"]:
        fetches = access_counters[method]
        lookups = total_lookups - fetches
        if lookups < 0:
            lookups = 0
        energy_counters[method] = (fetches * COST_SENSOR_FETCH_ENERGY) + (lookups * COST_CACHE_LOOKUP_ENERGY)

    # --- FINAL RETURN ---
    avg_aoi = np.mean(aoi_at_decision_time) if aoi_at_decision_time else 0

    return {
        "avg_aoi_for_qos": avg_aoi,
        "energy_consumed_by_method": dict(energy_counters),
        "sensor_accesses_by_method": dict(access_counters),
        "total_requests": total_requests_processed,
        "cache_hit_ratio": (total_requests_processed - access_counters["aac_safe"]) / total_requests_processed if total_requests_processed > 0 else 0
    }