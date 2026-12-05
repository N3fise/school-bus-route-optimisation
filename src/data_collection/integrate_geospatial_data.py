import json
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[2]

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
CONFIG_PATH = BASE_DIR / "config" / "scenario.json"


def load_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json(data, path):
    with path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
        )


print("=" * 70)
print("GEOSPATIAL DATA INTEGRATION")
print("=" * 70)


# --------------------------------------------------
# 1. Load source datasets
# --------------------------------------------------

config = load_json(CONFIG_PATH)

school = load_json(
    PROCESSED_DIR / "school.json"
)

depot = load_json(
    PROCESSED_DIR / "depot.json"
)

road_metadata = load_json(
    PROCESSED_DIR / "road_network_metadata.json"
)

residential_metadata = load_json(
    PROCESSED_DIR / "residential_metadata.json"
)

pickup_metadata = load_json(
    PROCESSED_DIR / "pickup_validation_metadata.json"
)

G = ox.load_graphml(
    PROCESSED_DIR / "road_network.graphml"
)

homes = pd.read_csv(
    PROCESSED_DIR / "validated_home_points.csv"
)

pickups = gpd.read_file(
    PROCESSED_DIR / "validated_pickup_points.geojson"
)

school_node = int(
    road_metadata["school_reference_node"]
)

depot_node = int(depot["node_id"])

print("\n===== SOURCE DATA =====")
print("School:", config["school"]["name"])
print("Road nodes:", G.number_of_nodes())
print("Road edges:", G.number_of_edges())
print("Validated homes:", len(homes))
print("Unique pickup points:", len(pickups))
print("School node:", school_node)
print("Depot node:", depot_node)


# --------------------------------------------------
# 2. Validate source consistency
# --------------------------------------------------

if not nx.is_strongly_connected(G):
    raise ValueError(
        "Road network is not strongly connected."
    )

if school_node not in G.nodes:
    raise ValueError("School node missing from graph.")

if depot_node not in G.nodes:
    raise ValueError("Depot node missing from graph.")

if school_node == depot_node:
    raise ValueError(
        "School and depot cannot share the same node."
    )

if homes.empty or pickups.empty:
    raise ValueError("Home or pickup dataset is empty.")

if homes["candidate_id"].duplicated().any():
    raise ValueError("Duplicate home candidate IDs.")

if pickups["pickup_node_id"].duplicated().any():
    raise ValueError("Duplicate pickup node IDs.")

home_pickup_nodes = set(
    homes["pickup_node_id"].astype(int)
)

pickup_node_ids = set(
    pickups["pickup_node_id"].astype(int)
)

if home_pickup_nodes != pickup_node_ids:
    raise ValueError(
        "Home and pickup datasets are inconsistent."
    )

if not pickup_node_ids.issubset(G.nodes):
    raise ValueError(
        "Some pickup nodes are missing from graph."
    )

if school_node in pickup_node_ids:
    raise ValueError(
        "School node overlaps a pickup node."
    )

if depot_node in pickup_node_ids:
    raise ValueError(
        "Depot node overlaps a pickup node."
    )

if len(homes) < config["students"]["max_count"]:
    raise ValueError(
        "Insufficient validated home candidates."
    )

if len(homes) != pickup_metadata[
    "validated_candidate_count"
]:
    raise ValueError(
        "Home count does not match metadata."
    )

if len(pickups) != pickup_metadata[
    "unique_assigned_pickup_nodes"
]:
    raise ValueError(
        "Pickup count does not match metadata."
    )

if G.number_of_nodes() != road_metadata["node_count"]:
    raise ValueError(
        "Road node count does not match metadata."
    )

if G.number_of_edges() != road_metadata["edge_count"]:
    raise ValueError(
        "Road edge count does not match metadata."
    )

distance_values = homes[
    "home_to_pickup_distance_m"
].to_numpy(dtype=float)

if not np.isfinite(distance_values).all():
    raise ValueError("Invalid pickup distances.")

if (distance_values < 0).any():
    raise ValueError("Negative pickup distances.")

if (
    distance_values
    > pickup_metadata["maximum_home_to_pickup_distance_m"]
).any():
    raise ValueError(
        "Pickup distance constraint violated."
    )

print("\nSource consistency checks passed.")


# --------------------------------------------------
# 3. Create standard routing locations
# --------------------------------------------------

def create_location(
    location_id,
    location_type,
    name,
    node_id,
    candidate_home_count,
    data_type,
):

    node = G.nodes[node_id]

    return {
        "location_id": location_id,
        "location_type": location_type,
        "name": name,
        "node_id": int(node_id),
        "latitude": float(node["y"]),
        "longitude": float(node["x"]),
        "candidate_home_count": int(
            candidate_home_count
        ),
        "data_type": data_type,
    }


locations = []

# Depot: common start location.
locations.append(
    create_location(
        location_id="DEPOT-001",
        location_type="depot",
        name=depot["name"],
        node_id=depot_node,
        candidate_home_count=0,
        data_type="Synthetic routing origin",
    )
)

# School: common end location.
locations.append(
    create_location(
        location_id="SCHOOL-001",
        location_type="school",
        name=config["school"]["name"],
        node_id=school_node,
        candidate_home_count=0,
        data_type="Real school - modelled access node",
    )
)

# Count candidate homes assigned to each pickup.
home_counts = (
    homes.groupby("pickup_node_id")
    .size()
    .to_dict()
)

# Deterministic pickup IDs.
for index, node_id in enumerate(
    sorted(pickup_node_ids),
    start=1,
):

    locations.append(
        create_location(
            location_id=f"PICKUP-{index:04d}",
            location_type="pickup",
            name=f"Pickup Point {index:04d}",
            node_id=node_id,
            candidate_home_count=home_counts.get(
                node_id,
                0,
            ),
            data_type="Modelled OSM road pickup node",
        )
    )

locations_df = pd.DataFrame(locations)


# --------------------------------------------------
# 4. Validate integrated dataset
# --------------------------------------------------

if locations_df["location_id"].duplicated().any():
    raise ValueError("Duplicate location IDs.")

if locations_df["node_id"].duplicated().any():
    raise ValueError("Duplicate routing node IDs.")

if locations_df.isna().any().any():
    raise ValueError(
        "Missing values in routing locations."
    )

if not locations_df["latitude"].between(-90, 90).all():
    raise ValueError("Invalid latitude.")

if not locations_df["longitude"].between(-180, 180).all():
    raise ValueError("Invalid longitude.")

if len(locations_df) != len(pickups) + 2:
    raise ValueError(
        "Unexpected integrated location count."
    )

if (
    locations_df["candidate_home_count"].sum()
    != len(homes)
):
    raise ValueError(
        "Candidate home count mismatch."
    )

# Verify that all routing locations are reachable
# from the depot and can reach the school.

reachable_from_depot = (
    nx.descendants(G, depot_node) | {depot_node}
)

can_reach_school = (
    nx.ancestors(G, school_node) | {school_node}
)

routing_node_ids = set(
    locations_df["node_id"]
)

all_reachable_from_depot = (
    routing_node_ids.issubset(
        reachable_from_depot
    )
)

all_can_reach_school = (
    routing_node_ids.issubset(
        can_reach_school
    )
)

if not all_reachable_from_depot:
    raise ValueError(
        "Unreachable routing locations from depot."
    )

if not all_can_reach_school:
    raise ValueError(
        "Some locations cannot reach school."
    )


# --------------------------------------------------
# 5. Export integrated routing locations
# --------------------------------------------------

csv_path = (
    PROCESSED_DIR / "routing_locations.csv"
)

locations_df.to_csv(
    csv_path,
    index=False,
    encoding="utf-8",
)

locations_gdf = gpd.GeoDataFrame(
    locations_df.copy(),
    geometry=gpd.points_from_xy(
        locations_df["longitude"],
        locations_df["latitude"],
    ),
    crs="EPSG:4326",
)

geojson_path = (
    PROCESSED_DIR / "routing_locations.geojson"
)

locations_gdf.to_file(
    geojson_path,
    driver="GeoJSON",
    index=False,
)


# --------------------------------------------------
# 6. Create dataset summary
# --------------------------------------------------

summary = {
    "project": config["project"]["name"],
    "school_name": config["school"]["name"],
    "city": config["project"]["city"],
    "country": config["project"]["country"],
    "operation_type": config["project"]["scenario_type"],

    "road_network": {
        "node_count": G.number_of_nodes(),
        "edge_count": G.number_of_edges(),
        "directed": G.is_directed(),
        "strongly_connected": True,
        "invalid_edge_count": road_metadata[
            "invalid_edge_count"
        ],
        "total_directed_edge_length_km": road_metadata[
            "total_directed_edge_length_km"
        ],
    },

    "residential_data": {
        "residential_area_count": residential_metadata[
            "residential_area_count"
        ],
        "downloaded_building_count": residential_metadata[
            "downloaded_building_count"
        ],
        "water_polygon_count": residential_metadata[
            "water_polygon_count"
        ],
        "initial_home_candidates": pickup_metadata[
            "input_candidate_count"
        ],
        "validated_home_candidates": len(homes),
        "rejected_home_candidates": pickup_metadata[
            "rejected_candidate_count"
        ],
        "validation_rate_percent": pickup_metadata[
            "validation_rate_percent"
        ],
    },

    "routing_locations": {
        "total_locations": len(locations_df),
        "school_count": 1,
        "depot_count": 1,
        "pickup_point_count": len(pickups),
        "school_node_id": school_node,
        "depot_node_id": depot_node,
        "all_reachable_from_depot": (
            all_reachable_from_depot
        ),
        "all_can_reach_school": (
            all_can_reach_school
        ),
    },

    "pickup_distance": {
        "mean_m": round(
            float(distance_values.mean()),
            2,
        ),
        "maximum_m": round(
            float(distance_values.max()),
            2,
        ),
        "method": "Projected Euclidean distance",
    },

    "scenario_readiness": {
        "maximum_supported_students": config[
            "students"
        ]["max_count"],
        "sufficient_home_candidates": (
            len(homes)
            >= config["students"]["max_count"]
        ),
        "sufficient_unique_pickup_nodes": (
            len(pickups)
            >= config["students"]["max_count"]
        ),
        "student_generation_completed": False,
        "route_optimisation_completed": False,
    },

    "validation": {
        "source_consistency": True,
        "unique_location_ids": True,
        "unique_routing_nodes": True,
        "no_missing_location_values": True,
        "valid_coordinates": True,
        "network_reachability": True,
    },

    "source": "OpenStreetMap via OSMnx",
    "license_url": (
        "https://www.openstreetmap.org/copyright"
    ),

    "integration_date": (
        datetime.now(timezone.utc).date().isoformat()
    ),

    "limitations": [
        "School access node is not a verified bus entrance.",
        "Depot is synthetic.",
        "Home candidates do not represent real students.",
        "Pickup nodes are not certified bus stops.",
        "Home-to-pickup distances are not walking routes.",
        "Travel times exclude live traffic.",
        "Bus-specific road restrictions may be incomplete.",
    ],
}

summary_path = (
    PROCESSED_DIR / "geospatial_dataset_summary.json"
)

save_json(summary, summary_path)


# --------------------------------------------------
# 7. Print final results
# --------------------------------------------------

print("\n===== INTEGRATED DATASET =====")

print("Total routing locations:", len(locations_df))

print(
    "School locations:",
    int(
        locations_df["location_type"]
        .eq("school")
        .sum()
    ),
)

print(
    "Depot locations:",
    int(
        locations_df["location_type"]
        .eq("depot")
        .sum()
    ),
)

print(
    "Pickup locations:",
    int(
        locations_df["location_type"]
        .eq("pickup")
        .sum()
    ),
)

print("Validated home candidates:", len(homes))

print(
    "Missing values:",
    int(locations_df.isna().sum().sum()),
)

print(
    "Duplicate location IDs:",
    int(
        locations_df["location_id"]
        .duplicated()
        .sum()
    ),
)

print(
    "Duplicate routing nodes:",
    int(
        locations_df["node_id"]
        .duplicated()
        .sum()
    ),
)

print(
    "All locations reachable from depot:",
    all_reachable_from_depot,
)

print(
    "All locations can reach school:",
    all_can_reach_school,
)

print("\n===== LOCATION TYPE DISTRIBUTION =====")
print(
    locations_df["location_type"].value_counts()
)

print("\n===== SAVED FILES =====")
print(csv_path)
print(geojson_path)
print(summary_path)

print("\nGeospatial data integration completed successfully.")