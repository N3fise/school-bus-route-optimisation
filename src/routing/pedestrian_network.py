import json
import math
import time
from pathlib import Path
from functools import lru_cache
from datetime import datetime, timezone

import networkx as nx
import osmnx as ox

from src.routing.routing_data import load_config


BASE_DIR = Path(__file__).resolve().parents[2]

PROCESSED_DIR = BASE_DIR / "data" / "processed"

GRAPH_PATH = PROCESSED_DIR / "pedestrian_network.graphml"

METADATA_PATH = (
    PROCESSED_DIR / "pedestrian_network_metadata.json"
)


def validate_pedestrian_network(graph):

    checks = {

        "Graph is not empty":
            graph.number_of_nodes() > 0,

        "Graph contains edges":
            graph.number_of_edges() > 0,

        "Graph has CRS":
            "crs" in graph.graph,

        "All nodes have coordinates":
            all(
                "x" in data and "y" in data
                for _, data in graph.nodes(data=True)
            ),

        "All edges have valid lengths":
            all(
                math.isfinite(float(data.get("length", 0)))
                and float(data.get("length", 0)) > 0
                for _, _, data in graph.edges(data=True)
            ),

        "Graph is weakly connected":
            (
                nx.is_weakly_connected(graph)
                if graph.number_of_nodes() > 0
                else False
            )
    }

    return checks


def collect_pedestrian_network(force=False):

    if GRAPH_PATH.exists() and not force:

        print("Existing pedestrian network found.")

        graph = ox.load_graphml(GRAPH_PATH)

        checks = validate_pedestrian_network(graph)

        if all(checks.values()):

            print("Existing network validation successful.")

            return graph

        print("Existing network is invalid. Rebuilding...")

    config = load_config()

    latitude = config["school"]["latitude"]

    longitude = config["school"]["longitude"]

    radius = config["road_network"][
        "download_radius_m"
    ]

    print("=" * 65)
    print("PEDESTRIAN NETWORK COLLECTION")
    print("=" * 65)

    print(f"School: {config['school']['name']}")
    print(f"Latitude: {latitude}")
    print(f"Longitude: {longitude}")
    print(f"Download radius: {radius} m")
    print("Network type: walk")
    print("Source: OpenStreetMap")

    ox.settings.use_cache = True

    ox.settings.log_console = True

    ox.settings.requests_timeout = 180

    print("\nDownloading pedestrian network...")

    graph = ox.graph_from_point(
        center_point=(latitude, longitude),
        dist=radius,
        network_type="walk",
        simplify=True,
        retain_all=False
    )

    checks = validate_pedestrian_network(graph)

    print("\n===== NETWORK VALIDATION =====")

    for name, passed in checks.items():

        status = "PASS" if passed else "FAIL"

        print(f"[{status}] {name}")

    if not all(checks.values()):

        raise RuntimeError(
            "Pedestrian network validation failed."
        )

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    ox.save_graphml(
        graph,
        filepath=GRAPH_PATH
    )

    metadata = {

        "source": "OpenStreetMap via OSMnx",

        "network_type": "walk",

        "school_name": config["school"]["name"],

        "center_latitude": latitude,

        "center_longitude": longitude,

        "download_radius_m": radius,

        "node_count": graph.number_of_nodes(),

        "edge_count": graph.number_of_edges(),

        "crs": str(graph.graph["crs"]),

        "weakly_connected":
            nx.is_weakly_connected(graph),

        "distance_unit": "meters",

        "collected_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "graph_path":
            "data/processed/pedestrian_network.graphml",

        "validation_checks": checks,

        "all_checks_passed": all(checks.values()),

        "limitations": [

            "OSM pedestrian network completeness may vary.",

            "Network connectivity does not guarantee "
            "child pedestrian safety.",

            "Crossing safety and accessibility require "
            "field verification.",

            "Off-network connector distances are "
            "estimated geometrically."
        ]
    }

    with open(
        METADATA_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
            ensure_ascii=False
        )

    load_pedestrian_network.cache_clear()

    return graph


@lru_cache(maxsize=1)
def load_pedestrian_network():

    if not GRAPH_PATH.exists():

        raise FileNotFoundError(
            "Pedestrian network not found. Run: "
            "python -m src.routing.pedestrian_network"
        )

    return ox.load_graphml(GRAPH_PATH)


def snap_to_pedestrian_network(
    latitude,
    longitude,
    graph=None
):

    if graph is None:

        graph = load_pedestrian_network()

    if not (
        math.isfinite(latitude)
        and math.isfinite(longitude)
        and -90 <= latitude <= 90
        and -180 <= longitude <= 180
    ):

        raise ValueError("Invalid coordinates.")

    node_id, distance = ox.distance.nearest_nodes(
        graph,
        X=longitude,
        Y=latitude,
        return_dist=True
    )

    return {

        "node_id": int(node_id),

        "snap_distance_m": float(distance)
    }


def calculate_walking_distance(
    home_latitude,
    home_longitude,
    pickup_latitude,
    pickup_longitude,
    graph=None,
    max_snap_distance_m=50
):

    if graph is None:

        graph = load_pedestrian_network()

    origin = snap_to_pedestrian_network(
        home_latitude,
        home_longitude,
        graph
    )

    destination = snap_to_pedestrian_network(
        pickup_latitude,
        pickup_longitude,
        graph
    )

    if (
        origin["snap_distance_m"] > max_snap_distance_m
        or destination["snap_distance_m"] > max_snap_distance_m
    ):

        return {

            "reachable": False,

            "walking_distance_m": None,

            "reason": "Excessive off-network distance"
        }

    try:

        network_distance = nx.shortest_path_length(
            graph,
            source=origin["node_id"],
            target=destination["node_id"],
            weight="length"
        )

    except nx.NetworkXNoPath:

        return {

            "reachable": False,

            "walking_distance_m": None,

            "reason": "No pedestrian path found"
        }

    total_distance = (

        float(network_distance)

        + origin["snap_distance_m"]

        + destination["snap_distance_m"]
    )

    return {

        "reachable": True,

        "walking_distance_m": total_distance,

        "network_distance_m": float(network_distance),

        "home_connector_m":
            origin["snap_distance_m"],

        "pickup_connector_m":
            destination["snap_distance_m"],

        "origin_node": origin["node_id"],

        "destination_node": destination["node_id"],

        "reason": None
    }


def main():

    started = time.perf_counter()

    graph = collect_pedestrian_network()

    checks = validate_pedestrian_network(graph)

    print("\n===== FINAL NETWORK SUMMARY =====")

    print(f"Nodes: {graph.number_of_nodes():,}")

    print(f"Edges: {graph.number_of_edges():,}")

    print(f"CRS: {graph.graph['crs']}")

    print(
        f"Weakly connected: "
        f"{nx.is_weakly_connected(graph)}"
    )

    print("\n===== FINAL CHECKS =====")

    for name, passed in checks.items():

        status = "PASS" if passed else "FAIL"

        print(f"[{status}] {name}")

    print(
        f"\nValidation: "
        f"{sum(checks.values())}/{len(checks)}"
    )

    if not all(checks.values()):

        raise RuntimeError(
            "Final network validation failed."
        )

    print(
        f"Graph size: "
        f"{GRAPH_PATH.stat().st_size / 1024**2:.2f} MB"
    )

    print(
        f"Runtime: "
        f"{time.perf_counter() - started:.2f} seconds"
    )

    print(f"\nGraph saved to: {GRAPH_PATH}")

    print(f"Metadata saved to: {METADATA_PATH}")

    print(
        "\nPEDESTRIAN NETWORK READY"
    )


if __name__ == "__main__":

    main()