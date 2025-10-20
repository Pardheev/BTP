# File: sem7/src/simulation/config.py

# This dictionary defines the parameters required for each type of decision query.
DECISION_RECIPES = {
    "find_shortest_path": {
        "description": "Finds the geographically shortest route.",
        "parameters": ["list of main locations to go through", ["road_closure at those points"]]
    },
    "find_fastest_path": {
        "description": "Finds the route with the minimum travel time.",
        "parameters": ["traffic_congestion", "average_speed", "road_closure"]
    },
    "find_parking": {
        "description": "Finds the nearest available parking slot.",
        "parameters": ["x_cord","y_cord","parking_slot_availability"]
    },
    "find_grocessary_shop": {
        "description": "Finds a nearby grocery shop.",
        "parameters": ["shop_location","open/close"]
    },
    "find_medical_shop": {
        "description": "medicalFinds a nearby  shop..",
        "parameters": ["shop_location","open/close"]
    },
    "safest_road": {
        "description": "Assesses the road .",
        "parameters": ["accident_data","road_water_level","pothole_severity_score"]
    }
}

# Other simulation constants can also be placed here
SIM_DURATION = 100
LOCATIONS = ["Lanka", "Godowlia", "Assi Ghat", "BHU Campus", "Cantt Station"]
ENERGY_PER_FETCH = 0.1 # in nJ