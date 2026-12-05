import json
from pathlib import Path
from datetime import datetime, timezone

import geopandas as gpd
import networkx as nx
import osmnx as ox

from shapely.geometry import Point


BASE_DIR = Path(__file__).resolve().parents[2]

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
CONFIG_PATH = BASE_DIR / "config" / "scenario.json"

PROJECTED_CRS = "EPSG:32639"

MIN_DEPOT_DISTANCE_M = 2000
MAX_DEPOT_DISTANCE_M = 4000
TARGET_DEPOT_DISTANCE_M = 3000

ALLOWED_DEPOT_ROADS = {
    "secondary",
    "tertiary",
    "unclassified",
    "residential",
}

EXCLUDED_ROADS = {
    "motorway",
    "motorway_link",
    "trunk",
    "trunk_link",
    "primary",
    "primary_link",
}

RESTRICTED_ACCESS = {
    "private",
    "no",
    "customers",
    "delivery",
    "permit",
}

print("=" * 70)
print("SYNTHETIC DEPOT LOCATION GENERATION")
print("=" * 70)

with CONFIG_PATH.open("r", encoding="utf-8") as file:
    config = json.load(file)

school = config["school"]

G = ox.load_graphml(
    PROCESSED_DIR / "road_network.graphml"
)

pickups = gpd.read_file(
    PROCESSED_DIR / "validated_pickup_points.geojson"
)

school_boundary = gpd.read_file(
    RAW_DIR / "school_boundary.geojson"
)

water = gpd.read_file(
    RAW_DIR / "water_areas.geojson"
)

with (
    PROCESSED_DIR / "road_network_metadata.json"
).open("r", encoding="utf-8") as file:
    road_metadata = json.load(file)

school_node = int(
    road_metadata["school_reference_node"]
)

if not nx.is_strongly_connected(G):
    raise ValueError(
        "Road network must be strongly connected."
    )

pickup_node_ids = set(
    pickups["pickup_node_id"].astype(int)
)

if not pickup_node_ids.issubset(G.nodes):
    raise ValueError(
        "Some pickup nodes are missing from the graph."
    )


def tag_values(value):

    if value is None:
        return set()

    if isinstance(value, (list, tuple, set)):
        return {
            str(item).strip().lower()
            for item in value
        }

    return {str(value).strip().lower()}


def is_depot_edge(edge):

    highway = tag_values(edge.get("highway"))

    if not highway:
        return False

    if not highway.issubset(ALLOWED_DEPOT_ROADS):
        return False

    for tag in [
        "access",
        "motor_vehicle",
        "motorcar",
        "bus",
        "psv",
    ]:

        if tag_values(edge.get(tag)) & RESTRICTED_ACCESS:
            return False

    return True


# Find candidate nodes with suitable incoming
# and outgoing road connections.
candidate_ids = []

for node in G.nodes:

    if node == school_node:
        continue

    if node in pickup_node_ids:
        continue

    incoming = [
        edge
        for _, _, edge in G.in_edges(
            node,
            data=True,
        )
    ]

    outgoing = [
        edge
        for _, _, edge in G.out_edges(
            node,
            data=True,
        )
    ]

    incident = incoming + outgoing

    if any(
        tag_values(edge.get("highway"))
        & EXCLUDED_ROADS
        for edge in incident
    ):
        continue

    if not any(
        is_depot_edge(edge)
        for edge in incoming
    ):
        continue

    if not any(
        is_depot_edge(edge)
        for edge in outgoing
    ):
        continue

    candidate_ids.append(node)

if not candidate_ids:
    raise ValueError("No candidate depot nodes found.")

print("\n===== INITIAL CANDIDATES =====")
print("Candidate road nodes:", len(candidate_ids))

# Convert candidate nodes to projected coordinates.
nodes_gdf = ox.graph_to_gdfs(
    G,
    nodes=True,
    edges=False,
)

candidates = nodes_gdf.loc[
    candidate_ids
].copy()

candidates = candidates.to_crs(PROJECTED_CRS)

school_point = gpd.GeoSeries(
    [
        Point(
            school["longitude"],
            school["latitude"],
        )
    ],
    crs="EPSG:4326",
).to_crs(PROJECTED_CRS).iloc[0]

candidates["distance_to_school_m"] = (
    candidates.geometry.distance(school_point)
)

# Keep candidates between 2 and 4 km.
candidates = candidates[
    candidates["distance_to_school_m"].between(
        MIN_DEPOT_DISTANCE_M,
        MAX_DEPOT_DISTANCE_M,
    )
].copy()

# Exclude school campus.
school_union = (
    school_boundary.to_crs(PROJECTED_CRS)
    .geometry.union_all()
)

candidates = candidates[
    ~candidates.geometry.intersects(school_union)
].copy()

# Exclude mapped water polygons.
if not water.empty:

    water_union = (
        water.to_crs(PROJECTED_CRS)
        .geometry.union_all()
    )

    candidates = candidates[
        ~candidates.geometry.intersects(water_union)
    ].copy()

if candidates.empty:
    raise ValueError(
        "No depot candidates remain after filtering."
    )

print("\n===== FILTERED CANDIDATES =====")
print("Valid depot candidates:", len(candidates))

# Select a reproducible reference location close
# to the target distance of 3 km from the school.
candidates["distance_score"] = (
    candidates["distance_to_school_m"]
    - TARGET_DEPOT_DISTANCE_M
).abs()

candidates["node_id"] = candidates.index

candidates = candidates.sort_values(
    ["distance_score", "node_id"]
)

selected = candidates.iloc[[0]].copy()

depot_node = int(selected.index[0])

depot_distance_m = float(
    selected.iloc[0]["distance_to_school_m"]
)

selected = selected.to_crs("EPSG:4326")

depot_latitude = float(
    selected.geometry.y.iloc[0]
)

depot_longitude = float(
    selected.geometry.x.iloc[0]
)

# Validate network reachability.
reachable_nodes = nx.descendants(
    G,
    depot_node,
) | {depot_node}

all_pickups_reachable = (
    pickup_node_ids.issubset(reachable_nodes)
)

school_reachable = school_node in reachable_nodes

if not all_pickups_reachable:
    raise ValueError(
        "Not all pickup nodes are reachable."
    )

if not school_reachable:
    raise ValueError(
        "School is not reachable from depot."
    )

# Calculate direct depot-to-school road distance.
road_distance_m = nx.shortest_path_length(
    G,
    source=depot_node,
    target=school_node,
    weight="length",
)

# Calculate travel time along the same
# shortest-distance route.
route = nx.shortest_path(
    G,
    source=depot_node,
    target=school_node,
    weight="length",
)

travel_time_seconds = 0.0

for u, v in zip(route[:-1], route[1:]):

    edge = min(
        G[u][v].values(),
        key=lambda item: (
            float(item["length"]),
            float(item["travel_time"]),
        ),
    )

    travel_time_seconds += float(
        edge["travel_time"]
    )

depot_data = {
    "depot_id": "DEPOT-001",
    "name": "Synthetic School Bus Depot",
    "node_id": depot_node,
    "latitude": depot_latitude,
    "longitude": depot_longitude,
    "distance_to_school_m": round(
        depot_distance_m,
        2,
    ),
    "road_distance_to_school_km": round(
        road_distance_m / 1000,
        3,
    ),
    "estimated_direct_travel_time_minutes": round(
        travel_time_seconds / 60,
        2,
    ),
    "candidate_count": len(candidates),
    "all_pickup_nodes_reachable": (
        all_pickups_reachable
    ),
    "school_reachable": school_reachable,
    "minimum_distance_m": MIN_DEPOT_DISTANCE_M,
    "maximum_distance_m": MAX_DEPOT_DISTANCE_M,
    "target_distance_m": TARGET_DEPOT_DISTANCE_M,
    "allowed_road_types": sorted(
        ALLOWED_DEPOT_ROADS
    ),
    "excluded_road_types": sorted(
        EXCLUDED_ROADS
    ),
    "data_type": "Synthetic",
    "source": (
        "Synthetic depot selected from "
        "the real OpenStreetMap road network"
    ),
    "access_date": (
        datetime.now(timezone.utc).date().isoformat()
    ),
    "limitations": [
        "This is not an actual Mowasalat depot.",
        "The location is a modelled routing origin.",
        "Physical parking and depot facilities "
        "are not verified.",
        "Travel time excludes live traffic.",
        "School reference node is provisional.",
    ],
}

# Save depot JSON.
depot_json_path = PROCESSED_DIR / "depot.json"

with depot_json_path.open(
    "w",
    encoding="utf-8",
) as file:

    json.dump(
        depot_data,
        file,
        indent=4,
        ensure_ascii=False,
    )

# Save depot geometry.
depot_gdf = gpd.GeoDataFrame(
    {
        "depot_id": ["DEPOT-001"],
        "name": [depot_data["name"]],
        "node_id": [depot_node],
        "data_type": ["Synthetic"],
    },
    geometry=[
        Point(
            depot_longitude,
            depot_latitude,
        )
    ],
    crs="EPSG:4326",
)

depot_geojson_path = (
    PROCESSED_DIR / "depot.geojson"
)

depot_gdf.to_file(
    depot_geojson_path,
    driver="GeoJSON",
    index=False,
)

# Update project configuration.
config["depot"].update({
    "name": depot_data["name"],
    "latitude": depot_latitude,
    "longitude": depot_longitude,
    "node_id": depot_node,
    "data_source": "Synthetic",
    "road_network_validated": True,
})

with CONFIG_PATH.open(
    "w",
    encoding="utf-8",
) as file:

    json.dump(
        config,
        file,
        indent=4,
        ensure_ascii=False,
    )

print("\n===== SELECTED DEPOT =====")

for key, value in depot_data.items():

    if key != "limitations":
        print(f"{key}: {value}")

print("\n===== SAVED FILES =====")
print(depot_json_path)
print(depot_geojson_path)
print(CONFIG_PATH)

print("\nSynthetic depot created successfully.")