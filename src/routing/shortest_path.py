import json
import math
import time
from pathlib import Path

import networkx as nx
import pandas as pd

from src.routing.routing_data import (
    load_config,
    load_road_network,
    load_routing_locations,
    load_default_students,
    build_scenario_locations,
    validate_edge_attributes,
)


BASE_DIR = Path(__file__).resolve().parents[2]

RESULTS_DIR = BASE_DIR / "data" / "results"

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# --------------------------------------------------
# 1. Select the correct parallel road edge
# --------------------------------------------------

def select_shortest_edge(G, u, v):

    edge_options = G.get_edge_data(u, v)

    if not edge_options:

        raise ValueError(
            f"No directed edge between {u} and {v}."
        )

    edge_key, edge_data = min(

        edge_options.items(),

        key=lambda item: (

            float(item[1]["length"]),

            float(item[1]["travel_time"]),

            str(item[0]),

        ),

    )

    return edge_key, edge_data


# --------------------------------------------------
# 2. Calculate straight-line distance
# --------------------------------------------------

def haversine_distance_m(
    lat1,
    lon1,
    lat2,
    lon2,
):

    earth_radius_m = 6371008.8

    lat1 = math.radians(lat1)

    lat2 = math.radians(lat2)

    delta_lat = lat2 - lat1

    delta_lon = math.radians(
        lon2 - lon1
    )

    a = (

        math.sin(delta_lat / 2) ** 2

        + math.cos(lat1)
        * math.cos(lat2)
        * math.sin(delta_lon / 2) ** 2

    )

    a = min(1.0, max(0.0, a))

    return (

        2
        * earth_radius_m
        * math.asin(math.sqrt(a))

    )


# --------------------------------------------------
# 3. Extract road edges from a node path
# --------------------------------------------------

def calculate_path_metrics(G, node_path):

    if not node_path:

        raise ValueError(
            "Node path cannot be empty."
        )

    if not all(node in G for node in node_path):

        raise ValueError(
            "Path contains an unknown node."
        )

    total_distance_m = 0.0

    total_travel_time_seconds = 0.0

    edge_path = []

    for u, v in zip(
        node_path[:-1],
        node_path[1:],
    ):

        edge_key, edge_data = (
            select_shortest_edge(G, u, v)
        )

        length = float(
            edge_data["length"]
        )

        travel_time = float(
            edge_data["travel_time"]
        )

        speed = float(
            edge_data["speed_kph"]
        )

        if not all(

            math.isfinite(value)
            and value > 0

            for value in [
                length,
                travel_time,
                speed,
            ]

        ):

            raise ValueError(
                "Invalid road edge attributes."
            )

        total_distance_m += length

        total_travel_time_seconds += (
            travel_time
        )

        edge_path.append({

            "u": int(u),

            "v": int(v),

            "key": int(edge_key),

            "length_m": length,

            "travel_time_seconds": travel_time,

            "speed_kph": speed,

            "highway": edge_data.get(
                "highway",
                "unknown",
            ),

        })

    if total_travel_time_seconds > 0:

        average_speed_kph = (

            total_distance_m
            / total_travel_time_seconds
            * 3.6

        )

    else:

        average_speed_kph = 0.0

    return {

        "distance_m": total_distance_m,

        "distance_km": (
            total_distance_m / 1000
        ),

        "travel_time_seconds": (
            total_travel_time_seconds
        ),

        "travel_time_minutes": (
            total_travel_time_seconds / 60
        ),

        "average_speed_kph": (
            average_speed_kph
        ),

        "edge_count": len(edge_path),

        "edge_path": edge_path,

    }


# --------------------------------------------------
# 4. Dijkstra shortest path
# --------------------------------------------------

def calculate_shortest_path(
    G,
    origin_node,
    destination_node,
):

    origin_node = int(origin_node)

    destination_node = int(
        destination_node
    )

    if origin_node not in G:

        raise ValueError(
            f"Unknown origin node: {origin_node}"
        )

    if destination_node not in G:

        raise ValueError(
            f"Unknown destination node: "
            f"{destination_node}"
        )

    start_time = time.perf_counter()

    try:

        shortest_distance, node_path = (
            nx.single_source_dijkstra(

                G,

                source=origin_node,

                target=destination_node,

                weight="length",

            )
        )

    except nx.NetworkXNoPath as error:

        raise ValueError(

            f"No route from {origin_node} "
            f"to {destination_node}."

        ) from error

    metrics = calculate_path_metrics(

        G,

        node_path,

    )

    if not math.isclose(

        metrics["distance_m"],

        float(shortest_distance),

        rel_tol=1e-9,

        abs_tol=1e-6,

    ):

        raise ValueError(
            "Dijkstra distance and edge sum mismatch."
        )

    origin = G.nodes[origin_node]

    destination = G.nodes[
        destination_node
    ]

    straight_line_distance = (
        haversine_distance_m(

            float(origin["y"]),

            float(origin["x"]),

            float(destination["y"]),

            float(destination["x"]),

        )
    )

    if straight_line_distance > 0:

        detour_ratio = (

            metrics["distance_m"]
            / straight_line_distance

        )

    else:

        detour_ratio = None

    calculation_time = (

        time.perf_counter()
        - start_time

    )

    return {

        "origin_node": origin_node,

        "destination_node": destination_node,

        "algorithm": "Dijkstra",

        "weight": "length",

        "node_path": [
            int(node)
            for node in node_path
        ],

        "node_count": len(node_path),

        "straight_line_distance_m": (
            straight_line_distance
        ),

        "detour_ratio": detour_ratio,

        "calculation_time_seconds": (
            calculation_time
        ),

        **metrics,

    }


# --------------------------------------------------
# 5. Single-source shortest paths
# --------------------------------------------------

def calculate_single_source_paths(
    G,
    origin_node,
):

    origin_node = int(origin_node)

    if origin_node not in G:

        raise ValueError(
            f"Unknown origin node: {origin_node}"
        )

    distances, paths = (
        nx.single_source_dijkstra(

            G,

            source=origin_node,

            weight="length",

        )
    )

    return distances, paths


# --------------------------------------------------
# 6. Validate calculated path
# --------------------------------------------------

def validate_calculated_path(
    G,
    result,
):

    node_path = result["node_path"]

    edge_path = result["edge_path"]

    expected_distance = (
        nx.shortest_path_length(

            G,

            source=result["origin_node"],

            target=result["destination_node"],

            weight="length",

        )
    )

    expected_travel_time = sum(

        float(

            G.edges[
                edge["u"],
                edge["v"],
                edge["key"],
            ]["travel_time"]

        )

        for edge in edge_path

    )

    checks = {

        "Path starts at origin": (

            node_path[0]
            == result["origin_node"]

        ),

        "Path ends at destination": (

            node_path[-1]
            == result["destination_node"]

        ),

        "All path nodes exist": (

            all(
                node in G
                for node in node_path
            )

        ),

        "All directed edges exist": (

            all(

                G.has_edge(
                    edge["u"],
                    edge["v"],
                    edge["key"],
                )

                for edge in edge_path

            )

        ),

        "Edge count matches node path": (

            len(edge_path)
            == len(node_path) - 1

        ),

        "Edges follow node sequence": (

            all(

                edge["u"] == u
                and edge["v"] == v

                for edge, (u, v) in zip(

                    edge_path,

                    zip(
                        node_path[:-1],
                        node_path[1:],
                    ),

                )

            )

        ),

        "Distance matches shortest path": (

            math.isclose(

                result["distance_m"],

                float(expected_distance),

                rel_tol=1e-9,

                abs_tol=1e-6,

            )

        ),

        "Travel time matches selected edges": (

            math.isclose(

                result["travel_time_seconds"],

                expected_travel_time,

                rel_tol=1e-9,

                abs_tol=1e-6,

            )

        ),

        "Distance is finite and non-negative": (

            math.isfinite(
                result["distance_m"]
            )

            and result["distance_m"] >= 0

        ),

        "Travel time is finite and non-negative": (

            math.isfinite(
                result["travel_time_seconds"]
            )

            and result["travel_time_seconds"] >= 0

        ),

        "Road distance is geographically plausible": (

            result["distance_m"] + 1.0

            >= result[
                "straight_line_distance_m"
            ] * 0.99

        ),

        "Average speed is within modelled limits": (

            0 <= result["average_speed_kph"] <= 80.0001

        ),

    }

    return checks


# --------------------------------------------------
# 7. Main demonstration
# --------------------------------------------------

def main():

    print("=" * 70)

    print("DIJKSTRA SHORTEST PATH ENGINE")

    print("=" * 70)

    config = load_config()

    print("\n===== LOADING ROAD NETWORK =====")

    G = load_road_network()

    print("Road nodes:", G.number_of_nodes())

    print("Road edges:", G.number_of_edges())

    edge_report = validate_edge_attributes(G)

    if not edge_report["all_edges_valid"]:

        raise ValueError(
            "Road network attributes are invalid."
        )

    print("[PASS] Road edge attributes valid")

    locations = load_routing_locations()

    students = load_default_students()

    scenario_locations = (
        build_scenario_locations(

            students,

            locations,

        )
    )

    depot_node = int(
        config["depot"]["node_id"]
    )

    school_node = int(
        config["school"]["routing_node_id"]
    )

    first_pickup = int(

        scenario_locations.iloc[1][
            "node_id"
        ]

    )

    second_pickup = int(

        scenario_locations.iloc[2][
            "node_id"
        ]

    )

    last_pickup = int(

        scenario_locations.iloc[-2][
            "node_id"
        ]

    )

    # ----------------------------------------------
    # 8. Test route pairs
    # ----------------------------------------------

    test_routes = [

        (
            "R01",
            "Depot to School",
            depot_node,
            school_node,
        ),

        (
            "R02",
            "Depot to First Pickup",
            depot_node,
            first_pickup,
        ),

        (
            "R03",
            "First Pickup to Second Pickup",
            first_pickup,
            second_pickup,
        ),

        (
            "R04",
            "Second Pickup to First Pickup",
            second_pickup,
            first_pickup,
        ),

        (
            "R05",
            "First Pickup to School",
            first_pickup,
            school_node,
        ),

        (
            "R06",
            "Last Pickup to School",
            last_pickup,
            school_node,
        ),

        (
            "R07",
            "School to Depot",
            school_node,
            depot_node,
        ),

        (
            "R08",
            "Same Origin and Destination",
            depot_node,
            depot_node,
        ),

    ]

    route_results = []

    comparison_rows = []

    all_checks = []

    for (
        route_id,
        route_name,
        origin,
        destination,
    ) in test_routes:

        print(
            f"\n===== {route_id}: "
            f"{route_name.upper()} ====="
        )

        result = calculate_shortest_path(

            G,

            origin,

            destination,

        )

        checks = validate_calculated_path(

            G,

            result,

        )

        passed = sum(
            bool(value)
            for value in checks.values()
        )

        print("Origin node:", origin)

        print(
            "Destination node:",
            destination,
        )

        print(
            "Path nodes:",
            result["node_count"],
        )

        print(
            "Road edges:",
            result["edge_count"],
        )

        print(

            "Road distance:",

            f'{result["distance_km"]:.3f} km',

        )

        print(

            "Straight-line distance:",

            f'{result["straight_line_distance_m"] / 1000:.3f} km',

        )

        print(

            "Travel time:",

            f'{result["travel_time_minutes"]:.2f} min',

        )

        print(

            "Average speed:",

            f'{result["average_speed_kph"]:.2f} km/h',

        )

        if result["detour_ratio"] is not None:

            print(

                "Detour ratio:",

                f'{result["detour_ratio"]:.3f}',

            )

        else:

            print("Detour ratio: N/A")

        print(

            "Calculation time:",

            f'{result["calculation_time_seconds"]:.4f} sec',

        )

        print(
            "\n--- Validation ---"
        )

        for name, condition in checks.items():

            status = (
                "PASS"
                if condition
                else "FAIL"
            )

            print(f"[{status}] {name}")

            all_checks.append({

                "route_id": route_id,

                "check": name,

                "passed": bool(condition),

            })

        print(

            "Route validation:",

            f"{passed}/{len(checks)}",

        )

        route_results.append({

            "route_id": route_id,

            "route_name": route_name,

            **result,

        })

        comparison_rows.append({

            "route_id": route_id,

            "route_name": route_name,

            "origin_node": origin,

            "destination_node": destination,

            "distance_km": round(
                result["distance_km"],
                3,
            ),

            "travel_time_minutes": round(
                result["travel_time_minutes"],
                3,
            ),

            "average_speed_kph": round(
                result["average_speed_kph"],
                2,
            ),

            "path_nodes": result["node_count"],

            "path_edges": result["edge_count"],

            "calculation_time_seconds": round(
                result["calculation_time_seconds"],
                4,
            ),

            "status": (
                "PASS"
                if all(checks.values())
                else "FAIL"
            ),

        })

    # ----------------------------------------------
    # 9. Directional asymmetry
    # ----------------------------------------------

    forward = route_results[2]

    reverse = route_results[3]

    distance_difference = abs(

        forward["distance_m"]

        - reverse["distance_m"]

    )

    time_difference = abs(

        forward["travel_time_seconds"]

        - reverse["travel_time_seconds"]

    )

    print("\n===== DIRECTIONAL ASYMMETRY =====")

    print(

        "First pickup to second pickup:",

        f'{forward["distance_km"]:.3f} km',

    )

    print(

        "Second pickup to first pickup:",

        f'{reverse["distance_km"]:.3f} km',

    )

    print(

        "Absolute distance difference:",

        f"{distance_difference:.2f} m",

    )

    print(

        "Absolute travel time difference:",

        f"{time_difference:.2f} sec",

    )

    # ----------------------------------------------
    # 10. Additional engine checks
    # ----------------------------------------------

    print("\n===== ADDITIONAL ENGINE CHECKS =====")

    additional_checks = {}

    same_node_result = route_results[-1]

    additional_checks[
        "Same-node route has zero distance"
    ] = (
        same_node_result["distance_m"] == 0
    )

    additional_checks[
        "Same-node route has zero travel time"
    ] = (
        same_node_result[
            "travel_time_seconds"
        ] == 0
    )

    additional_checks[
        "Same-node route contains one node"
    ] = (
        same_node_result["node_count"] == 1
    )

    additional_checks[
        "Same-node route contains no edges"
    ] = (
        same_node_result["edge_count"] == 0
    )

    try:

        calculate_shortest_path(
            G,
            -1,
            school_node,
        )

        invalid_origin_rejected = False

    except ValueError:

        invalid_origin_rejected = True

    additional_checks[
        "Invalid origin node rejected"
    ] = invalid_origin_rejected

    try:

        calculate_shortest_path(
            G,
            depot_node,
            -1,
        )

        invalid_destination_rejected = False

    except ValueError:

        invalid_destination_rejected = True

    additional_checks[
        "Invalid destination node rejected"
    ] = invalid_destination_rejected

    # Test unreachable nodes on a controlled graph.

    disconnected_graph = nx.MultiDiGraph()

    disconnected_graph.add_node(1)

    disconnected_graph.add_node(2)

    try:

        calculate_shortest_path(
            disconnected_graph,
            1,
            2,
        )

        unreachable_rejected = False

    except ValueError:

        unreachable_rejected = True

    additional_checks[
        "Unreachable destination rejected"
    ] = unreachable_rejected

    # Check single-source calculations.

    source_distances, source_paths = (
        calculate_single_source_paths(

            G,

            depot_node,

        )
    )

    additional_checks[
        "Single-source reaches all road nodes"
    ] = (

        len(source_distances)
        == G.number_of_nodes()

    )

    additional_checks[
        "Single-source reaches all scenario nodes"
    ] = (

        set(
            scenario_locations[
                "node_id"
            ].astype(int)
        ).issubset(source_distances)

    )

    additional_checks[
        "Single-source distance matches direct route"
    ] = (

        math.isclose(

            source_distances[school_node],

            route_results[0]["distance_m"],

            rel_tol=1e-9,

            abs_tol=1e-6,

        )

    )

    additional_checks[
        "Single-source school path has valid endpoints"
    ] = (

        source_paths[school_node][0]
        == depot_node

        and source_paths[school_node][-1]
        == school_node

    )

    for name, condition in additional_checks.items():

        status = (
            "PASS"
            if condition
            else "FAIL"
        )

        print(f"[{status}] {name}")

        all_checks.append({

            "route_id": "ENGINE",

            "check": name,

            "passed": bool(condition),

        })

    # ----------------------------------------------
    # 11. Save results
    # ----------------------------------------------

    comparison = pd.DataFrame(
        comparison_rows
    )

    print("\n===== ROUTE COMPARISON =====")

    print(

        comparison[[

            "route_id",

            "distance_km",

            "travel_time_minutes",

            "average_speed_kph",

            "path_nodes",

            "status",

        ]].to_string(index=False)

    )

    total_checks = len(all_checks)

    passed_checks = sum(

        check["passed"]

        for check in all_checks

    )

    failed_checks = (

        total_checks - passed_checks

    )

    report = {

        "algorithm": "Dijkstra",

        "weight": "length",

        "road_node_count": (
            G.number_of_nodes()
        ),

        "road_edge_count": (
            G.number_of_edges()
        ),

        "tested_routes": len(test_routes),

        "total_checks": total_checks,

        "passed_checks": passed_checks,

        "failed_checks": failed_checks,

        "all_checks_passed": (
            failed_checks == 0
        ),

        "directional_distance_difference_m": (
            distance_difference
        ),

        "directional_time_difference_seconds": (
            time_difference
        ),

        "checks": all_checks,

        "limitations": [

            "Travel times are modelled estimates.",

            "Live traffic is not included.",

            "Pickup service time is not included.",

            "Shortest-distance paths are not "
            "necessarily fastest paths.",

            "Physical bus accessibility is not "
            "fully verified.",

        ],

    }

    comparison_path = (

        RESULTS_DIR
        / "shortest_path_comparison.csv"

    )

    routes_path = (

        RESULTS_DIR
        / "shortest_path_examples.json"

    )

    report_path = (

        RESULTS_DIR
        / "shortest_path_validation.json"

    )

    comparison.to_csv(

        comparison_path,

        index=False,

        encoding="utf-8",

    )

    with routes_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            route_results,
            file,
            indent=4,
            ensure_ascii=False,
        )

    with report_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\n===== FINAL VALIDATION SUMMARY =====")

    print("Tested routes:", len(test_routes))

    print("Total checks:", total_checks)

    print("Passed checks:", passed_checks)

    print("Failed checks:", failed_checks)

    print(

        "All checks passed:",

        report["all_checks_passed"],

    )

    print("\n===== SAVED FILES =====")

    print(comparison_path)

    print(routes_path)

    print(report_path)

    if failed_checks > 0:

        raise ValueError(
            "Shortest path validation failed."
        )

    print(

        "\nDijkstra shortest path engine "
        "completed successfully."

    )


if __name__ == "__main__":
    main()