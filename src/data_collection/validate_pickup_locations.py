import json
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import osmnx as ox

from scipy.spatial import cKDTree
from shapely.geometry import Point


BASE_DIR = Path(__file__).resolve().parents[2]

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
CONFIG_PATH = BASE_DIR / "config" / "scenario.json"

PROJECTED_CRS = "EPSG:32639"
MAX_PICKUP_DISTANCE_M = 150

with CONFIG_PATH.open("r", encoding="utf-8") as file:
    config = json.load(file)

allowed_highways = set(
    config["road_network"]["pickup_highway_types"]
)

print("=" * 70)
print("STUDENT PICKUP LOCATION VALIDATION")
print("=" * 70)

# Load previously collected data.
G = ox.load_graphml(
    PROCESSED_DIR / "road_network.graphml"
)

homes = gpd.read_file(
    PROCESSED_DIR / "candidate_home_points.geojson"
)

water = gpd.read_file(
    RAW_DIR / "water_areas.geojson"
)

school_boundary = gpd.read_file(
    RAW_DIR / "school_boundary.geojson"
)

if not nx.is_strongly_connected(G):
    raise ValueError(
        "Road network is not strongly connected."
    )

print("\n===== INPUT DATA =====")
print("Road nodes:", G.number_of_nodes())
print("Road edges:", G.number_of_edges())
print("Candidate homes:", len(homes))
print("Allowed pickup roads:", allowed_highways)
print("Maximum pickup distance:", MAX_PICKUP_DISTANCE_M)


def tag_values(value):
    """Normalize OSM attributes into a set."""

    if value is None:
        return set()

    if isinstance(value, (list, tuple, set)):
        return {
            str(item).strip().lower()
            for item in value
        }

    return {str(value).strip().lower()}


def is_pickup_edge(edge):
    """Check whether an edge is a pickup-road candidate."""

    highway = tag_values(edge.get("highway"))

    if not highway:
        return False

    if not highway.issubset(allowed_highways):
        return False

    restricted_values = {
        "private",
        "no",
        "customers",
        "delivery",
        "permit",
    }

    for tag in [
        "access",
        "motor_vehicle",
        "motorcar",
        "bus",
        "psv",
    ]:

        if tag_values(edge.get(tag)) & restricted_values:
            return False

    return True


# Identify eligible road edges and their endpoints.
eligible_edges = []
eligible_node_ids = set()

for u, v, key, edge in G.edges(
    keys=True,
    data=True,
):

    if is_pickup_edge(edge):

        eligible_edges.append((u, v, key))

        eligible_node_ids.add(u)
        eligible_node_ids.add(v)

# Exclude junctions connected to non-eligible roads.
pickup_node_ids = set()

for node in eligible_node_ids:

    incident_edges = (
        list(G.in_edges(node, data=True))
        + list(G.out_edges(node, data=True))
    )

    if all(
        is_pickup_edge(edge)
        for _, _, edge in incident_edges
    ):
        pickup_node_ids.add(node)

if not pickup_node_ids:
    raise ValueError(
        "No eligible pickup nodes found."
    )

print("\n===== PICKUP ROAD FILTER =====")
print("Eligible road edges:", len(eligible_edges))
print("Initial eligible nodes:", len(eligible_node_ids))
print("Filtered pickup nodes:", len(pickup_node_ids))

# Convert road network to geospatial tables.
nodes_gdf, edges_gdf = ox.graph_to_gdfs(G)

pickup_nodes = nodes_gdf.loc[
    sorted(pickup_node_ids)
].copy()

pickup_edges = edges_gdf.loc[
    eligible_edges
].copy()

pickup_nodes = pickup_nodes.to_crs(PROJECTED_CRS)
homes_m = homes.to_crs(PROJECTED_CRS)

# Exclude pickup nodes inside mapped water or school.
if not water.empty:

    water_union = (
        water.to_crs(PROJECTED_CRS)
        .geometry.union_all()
    )

    pickup_nodes = pickup_nodes[
        ~pickup_nodes.geometry.intersects(water_union)
    ].copy()

school_union = (
    school_boundary.to_crs(PROJECTED_CRS)
    .geometry.union_all()
)

pickup_nodes = pickup_nodes[
    ~pickup_nodes.geometry.intersects(school_union)
].copy()

if pickup_nodes.empty:
    raise ValueError(
        "No pickup nodes remain after spatial filtering."
    )

# Build spatial index for fast nearest-node searches.
node_coordinates = np.column_stack([
    pickup_nodes.geometry.x.to_numpy(),
    pickup_nodes.geometry.y.to_numpy(),
])

home_coordinates = np.column_stack([
    homes_m.geometry.x.to_numpy(),
    homes_m.geometry.y.to_numpy(),
])

tree = cKDTree(node_coordinates)

distances, indices = tree.query(
    home_coordinates,
    k=1,
)

# Attach nearest eligible road node to each home.
homes_m["pickup_node_id"] = (
    pickup_nodes.index.to_numpy()[indices]
)

homes_m["home_to_pickup_distance_m"] = distances

homes_m["pickup_x"] = (
    node_coordinates[indices, 0]
)

homes_m["pickup_y"] = (
    node_coordinates[indices, 1]
)

# Enforce maximum home-to-pickup distance.
validated = homes_m[
    homes_m["home_to_pickup_distance_m"]
    <= MAX_PICKUP_DISTANCE_M
].copy()

rejected_count = len(homes_m) - len(validated)

if validated.empty:
    raise ValueError(
        "No homes satisfy pickup distance constraints."
    )

# Convert pickup coordinates to WGS84.
pickup_geometry = gpd.GeoSeries(
    [
        Point(x, y)
        for x, y in zip(
            validated["pickup_x"],
            validated["pickup_y"],
        )
    ],
    index=validated.index,
    crs=PROJECTED_CRS,
).to_crs("EPSG:4326")

validated["pickup_latitude"] = pickup_geometry.y
validated["pickup_longitude"] = pickup_geometry.x

validated["road_access_validated"] = True

validated["home_to_pickup_distance_m"] = (
    validated["home_to_pickup_distance_m"].round(2)
)

validated = validated.to_crs("EPSG:4326")

validated["home_latitude"] = validated.geometry.y
validated["home_longitude"] = validated.geometry.x

validated["data_type"] = (
    "Synthetic home candidate with modelled road access"
)

# Keep only attributes needed by the application.
output_columns = [
    "candidate_id",
    "building",
    "building_area_m2",
    "inside_residential_area",
    "distance_to_school_m",
    "home_latitude",
    "home_longitude",
    "pickup_node_id",
    "pickup_latitude",
    "pickup_longitude",
    "home_to_pickup_distance_m",
    "road_access_validated",
    "data_type",
    "geometry",
]

validated = validated[output_columns].copy()

# Validate graph membership.
if not validated["pickup_node_id"].isin(G.nodes).all():
    raise ValueError(
        "Some pickup nodes are missing from the graph."
    )

if validated["candidate_id"].duplicated().any():
    raise ValueError("Duplicate candidate IDs found.")

# Save validated home candidates.
validated.to_file(
    PROCESSED_DIR / "validated_home_points.geojson",
    driver="GeoJSON",
    index=False,
)

validated.drop(columns="geometry").to_csv(
    PROCESSED_DIR / "validated_home_points.csv",
    index=False,
    encoding="utf-8",
)

# Save unique pickup points.
unique_pickups = validated[
    [
        "pickup_node_id",
        "pickup_latitude",
        "pickup_longitude",
    ]
].drop_duplicates("pickup_node_id")

pickup_gdf = gpd.GeoDataFrame(
    unique_pickups,
    geometry=gpd.points_from_xy(
        unique_pickups["pickup_longitude"],
        unique_pickups["pickup_latitude"],
    ),
    crs="EPSG:4326",
)

pickup_gdf.to_file(
    PROCESSED_DIR / "validated_pickup_points.geojson",
    driver="GeoJSON",
    index=False,
)

# Save eligible road geometries.
pickup_edges_export = (
    pickup_edges[["highway", "length", "geometry"]]
    .reset_index()
)

pickup_edges_export["highway"] = (
    pickup_edges_export["highway"].map(str)
)

pickup_edges_export.to_file(
    PROCESSED_DIR / "eligible_pickup_roads.geojson",
    driver="GeoJSON",
    index=False,
)

# Save validation metadata.
metadata = {
    "input_candidate_count": len(homes),
    "validated_candidate_count": len(validated),
    "rejected_candidate_count": rejected_count,
    "eligible_road_edge_count": len(eligible_edges),
    "eligible_pickup_node_count": len(pickup_nodes),
    "unique_assigned_pickup_nodes": len(unique_pickups),
    "allowed_highway_types": sorted(allowed_highways),
    "maximum_home_to_pickup_distance_m": (
        MAX_PICKUP_DISTANCE_M
    ),
    "mean_home_to_pickup_distance_m": round(
        float(
            validated[
                "home_to_pickup_distance_m"
            ].mean()
        ),
        2,
    ),
    "median_home_to_pickup_distance_m": round(
        float(
            validated[
                "home_to_pickup_distance_m"
            ].median()
        ),
        2,
    ),
    "maximum_observed_pickup_distance_m": round(
        float(
            validated[
                "home_to_pickup_distance_m"
            ].max()
        ),
        2,
    ),
    "validation_rate_percent": round(
        len(validated) / len(homes) * 100,
        2,
    ),
    "all_pickup_nodes_in_graph": True,
    "road_network_strongly_connected": True,
    "distance_method": (
        "Euclidean distance in EPSG:32639"
    ),
    "source": "OpenStreetMap via OSMnx",
    "access_date": (
        datetime.now(timezone.utc).date().isoformat()
    ),
    "limitations": [
        "Pickup locations are modelled road nodes.",
        "Distance is straight-line, not walking distance.",
        "Physical stopping safety is not verified.",
        "OSM access restrictions may be incomplete.",
        "Multiple home candidates may share a road node.",
        "Vehicle-specific dimensional restrictions "
        "are not fully enforced.",
    ],
}

with (
    PROCESSED_DIR / "pickup_validation_metadata.json"
).open("w", encoding="utf-8") as file:

    json.dump(
        metadata,
        file,
        indent=4,
        ensure_ascii=False,
    )

# Update residential metadata.
residential_metadata_path = (
    PROCESSED_DIR / "residential_metadata.json"
)

with residential_metadata_path.open(
    "r", encoding="utf-8"
) as file:

    residential_metadata = json.load(file)

residential_metadata["road_access_validated"] = True

residential_metadata["validated_candidate_count"] = (
    len(validated)
)

with residential_metadata_path.open(
    "w", encoding="utf-8"
) as file:

    json.dump(
        residential_metadata,
        file,
        indent=4,
        ensure_ascii=False,
    )

print("\n===== PICKUP VALIDATION SUMMARY =====")

for key, value in metadata.items():

    if key != "limitations":
        print(f"{key}: {value}")

print("\n===== SAVED FILES =====")

for filename in [
    "validated_home_points.geojson",
    "validated_home_points.csv",
    "validated_pickup_points.geojson",
    "eligible_pickup_roads.geojson",
    "pickup_validation_metadata.json",
    "residential_metadata.json",
]:
    print(PROCESSED_DIR / filename)

if len(validated) < config["students"]["max_count"]:

    print(
        "\nWARNING: Validated home count is below "
        "the maximum student count."
    )

if len(unique_pickups) < config["students"]["max_count"]:

    print(
        "\nNOTICE: Some students may need to share "
        "pickup nodes in large scenarios."
    )

print("\nPickup location validation completed successfully.")