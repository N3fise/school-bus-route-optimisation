import json
from datetime import datetime, timezone
from pathlib import Path

import networkx as nx
import osmnx as ox


BASE_DIR = Path(__file__).resolve().parents[2]

CONFIG_PATH = BASE_DIR / "config" / "scenario.json"
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

ox.settings.use_cache = True
ox.settings.log_console = True
ox.settings.requests_timeout = 300

# Preserve useful road restrictions where available.
extra_tags = [
    "bus",
    "psv",
    "maxheight",
    "maxweight",
    "maxwidth",
    "maxlength",
    "hgv",
    "surface",
    "service",
]

ox.settings.useful_tags_way = list(
    dict.fromkeys(
        ox.settings.useful_tags_way + extra_tags
    )
)

with CONFIG_PATH.open("r", encoding="utf-8") as file:
    config = json.load(file)

school = config["school"]
road_config = config["road_network"]

if not school["verified"]:
    raise ValueError(
        "School must be verified before downloading roads."
    )

latitude = float(school["latitude"])
longitude = float(school["longitude"])

radius_m = int(road_config["download_radius_m"])
network_type = road_config["network_type"]

print("=" * 70)
print("DOHA COLLEGE - ROAD NETWORK COLLECTION")
print("=" * 70)

print("School:", school["name"])
print("Latitude:", latitude)
print("Longitude:", longitude)
print("Download distance:", radius_m, "m")
print("Network type:", network_type)

# Download the directed road network from OpenStreetMap.
G = ox.graph_from_point(
    (latitude, longitude),
    dist=radius_m,
    dist_type="bbox",
    network_type=network_type,
    simplify=True,
    retain_all=False,
    truncate_by_edge=True,
)

if G.number_of_nodes() == 0:
    raise ValueError("Downloaded road network is empty.")

if G.number_of_edges() == 0:
    raise ValueError("No road edges found.")

print("\n===== INITIAL ROAD NETWORK =====")
print("Nodes:", G.number_of_nodes())
print("Edges:", G.number_of_edges())
print("Directed:", G.is_directed())
print("CRS:", G.graph.get("crs"))

# Preserve the original downloaded graph.
raw_graph_path = RAW_DIR / "road_network_raw.graphml"

ox.save_graphml(
    G,
    filepath=raw_graph_path,
)

# Keep the largest strongly connected component.
# This ensures that all retained nodes are mutually
# reachable through the directed road network.
initial_nodes = G.number_of_nodes()
initial_edges = G.number_of_edges()

largest_component = max(
    nx.strongly_connected_components(G),
    key=len,
)

G = G.subgraph(largest_component).copy()

print("\n===== CONNECTED ROAD NETWORK =====")
print("Nodes:", G.number_of_nodes())
print("Edges:", G.number_of_edges())
print(
    "Removed nodes:",
    initial_nodes - G.number_of_nodes(),
)
print(
    "Strongly connected:",
    nx.is_strongly_connected(G),
)

# Estimated fallback speeds by road type.
# These are modelling assumptions, not measured speeds.
highway_speeds = {
    "motorway": 80,
    "motorway_link": 40,
    "trunk": 70,
    "trunk_link": 40,
    "primary": 60,
    "primary_link": 35,
    "secondary": 50,
    "secondary_link": 30,
    "tertiary": 40,
    "tertiary_link": 30,
    "residential": 25,
    "living_street": 15,
    "unclassified": 30,
    "service": 15,
}

# Add estimated speeds and free-flow travel times.
G = ox.routing.add_edge_speeds(
    G,
    hwy_speeds=highway_speeds,
    fallback=30,
)

# Apply a modelling speed cap for school buses.
for u, v, key, edge in G.edges(
    keys=True,
    data=True,
):
    edge["speed_kph"] = min(
        float(edge["speed_kph"]),
        80.0,
    )

G = ox.routing.add_edge_travel_times(G)

# Validate routing attributes.
invalid_edges = []

for u, v, key, edge in G.edges(
    keys=True,
    data=True,
):
    length = edge.get("length")
    speed = edge.get("speed_kph")
    travel_time = edge.get("travel_time")

    if (
        length is None
        or speed is None
        or travel_time is None
        or not (0 < float(length) < float("inf"))
        or not (0 < float(speed) < float("inf"))
        or not (0 < float(travel_time) < float("inf"))
    ):
        invalid_edges.append((u, v, key))

if invalid_edges:
    raise ValueError(
        f"Found {len(invalid_edges)} invalid road edges."
    )

# Convert the graph into geospatial tables.
nodes_gdf, edges_gdf = ox.graph_to_gdfs(G)

# Find a preliminary school reference node.
# This is not yet the final school bus drop-off node.
school_reference_node = ox.distance.nearest_nodes(
    G,
    X=longitude,
    Y=latitude,
)

# Save processed routing graph.
processed_graph_path = (
    PROCESSED_DIR / "road_network.graphml"
)

ox.save_graphml(
    G,
    filepath=processed_graph_path,
)

# Save nodes and edges in a GeoPackage.
gpkg_path = PROCESSED_DIR / "road_network.gpkg"

if gpkg_path.exists():
    gpkg_path.unlink()

nodes_gdf.to_file(
    gpkg_path,
    layer="nodes",
    driver="GPKG",
)

# Convert list-valued attributes to strings for export.
edges_export = edges_gdf.copy()

for column in edges_export.columns:

    if column == "geometry":
        continue

    edges_export[column] = edges_export[column].map(
        lambda value: (
            json.dumps(value, ensure_ascii=False)
            if isinstance(value, (list, tuple, dict))
            else value
        )
    )

edges_export.to_file(
    gpkg_path,
    layer="edges",
    driver="GPKG",
    mode="a",
)

# Calculate network statistics.
total_edge_length_km = sum(
    float(edge["length"])
    for _, _, edge in G.edges(data=True)
) / 1000

metadata = {
    "school_name": school["name"],
    "school_osm_id": school["osm_id"],
    "center_latitude": latitude,
    "center_longitude": longitude,
    "download_distance_m": radius_m,
    "distance_type": "bbox",
    "network_type": network_type,
    "initial_node_count": initial_nodes,
    "initial_edge_count": initial_edges,
    "node_count": G.number_of_nodes(),
    "edge_count": G.number_of_edges(),
    "removed_node_count": (
        initial_nodes - G.number_of_nodes()
    ),
    "removed_edge_count": (
        initial_edges - G.number_of_edges()
    ),
    "directed": G.is_directed(),
    "strongly_connected": (
        nx.is_strongly_connected(G)
    ),
    "crs": str(G.graph.get("crs")),
    "total_directed_edge_length_km": round(
        total_edge_length_km, 2
    ),
    "school_reference_node": int(
        school_reference_node
    ),
    "invalid_edge_count": len(invalid_edges),
    "maximum_model_speed_kph": 80,
    "fallback_highway_speeds_kph": highway_speeds,
    "travel_time_unit": "seconds",
    "distance_unit": "meters",
    "source": "OpenStreetMap via OSMnx",
    "source_url": "https://www.openstreetmap.org/",
    "license_url": (
        "https://www.openstreetmap.org/copyright"
    ),
    "access_date": (
        datetime.now(timezone.utc).date().isoformat()
    ),
    "data_type": "Real road geometry with estimated travel times",
    "limitations": [
        "Travel times are estimates, not live traffic data.",
        "Road access and physical bus restrictions "
        "may be incomplete in OpenStreetMap.",
        "The school reference node is not a verified "
        "school bus entrance.",
        "The largest strongly connected component "
        "excludes some disconnected or one-way branches.",
        "Directed edge length is not unique physical "
        "road length."
    ],
}

metadata_path = (
    PROCESSED_DIR / "road_network_metadata.json"
)

with metadata_path.open("w", encoding="utf-8") as file:
    json.dump(
        metadata,
        file,
        indent=4,
        ensure_ascii=False,
    )

print("\n===== FINAL ROAD NETWORK =====")
print("Nodes:", metadata["node_count"])
print("Edges:", metadata["edge_count"])
print(
    "Total directed edge length:",
    metadata["total_directed_edge_length_km"],
    "km",
)
print(
    "Strongly connected:",
    metadata["strongly_connected"],
)
print("Invalid edges:", metadata["invalid_edge_count"])
print(
    "School reference node:",
    school_reference_node,
)

print("\n===== SAVED FILES =====")
print(raw_graph_path)
print(processed_graph_path)
print(gpkg_path)
print(metadata_path)

print("\nRoad network collected successfully.")