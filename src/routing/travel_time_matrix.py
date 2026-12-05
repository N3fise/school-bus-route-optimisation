import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.routing.routing_data import (
    load_config,
    load_road_network,
    load_routing_locations,
    load_default_students,
    build_scenario_locations,
    validate_edge_attributes,
)

from src.routing.shortest_path import (
    calculate_shortest_path,
    calculate_single_source_paths,
    calculate_path_metrics,
)

from src.routing.distance_matrix import (
    calculate_file_hash,
    extract_scenario_matrix,
    validate_matrix_structure,
)


BASE_DIR = Path(__file__).resolve().parents[2]

PROCESSED_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "data" / "results"

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# --------------------------------------------------
# 1. Load and verify distance matrix
# --------------------------------------------------

def load_verified_distance_matrix(
    config,
    locations,
):

    matrix_path = (
        PROCESSED_DIR
        / "master_distance_matrix.npz"
    )

    metadata_path = (
        PROCESSED_DIR
        / "distance_matrix_metadata.json"
    )

    with metadata_path.open(
        "r",
        encoding="utf-8",
    ) as file:

        metadata = json.load(file)

    if not metadata["all_checks_passed"]:

        raise ValueError(
            "Distance matrix validation failed."
        )

    graph_path = (
        BASE_DIR
        / config["road_network"]["graph_path"]
    )

    locations_path = (
        BASE_DIR
        / config["geospatial_data"][
            "routing_locations_path"
        ]
    )

    fingerprints = metadata[
        "source_fingerprints"
    ]

    if calculate_file_hash(graph_path) != (
        fingerprints["road_network_sha256"]
    ):

        raise ValueError(
            "Road network has changed. "
            "Regenerate distance matrix."
        )

    if calculate_file_hash(locations_path) != (
        fingerprints["routing_locations_sha256"]
    ):

        raise ValueError(
            "Routing locations have changed. "
            "Regenerate distance matrix."
        )

    with np.load(
        matrix_path,
        allow_pickle=False,
    ) as data:

        matrix = data[
            "distance_matrix_m"
        ].copy()

        saved_location_ids = data[
            "location_ids"
        ].copy()

        saved_node_ids = data[
            "node_ids"
        ].copy()

    expected_location_ids = locations[
        "location_id"
    ].astype(str).to_numpy(dtype=str)

    expected_node_ids = locations[
        "node_id"
    ].to_numpy(dtype=np.int64)

    if not np.array_equal(
        saved_location_ids,
        expected_location_ids,
    ):

        raise ValueError(
            "Distance matrix location order mismatch."
        )

    if not np.array_equal(
        saved_node_ids,
        expected_node_ids,
    ):

        raise ValueError(
            "Distance matrix node order mismatch."
        )

    checks = validate_matrix_structure(
        matrix,
        locations,
    )

    if not all(checks.values()):

        raise ValueError(
            "Invalid saved distance matrix."
        )

    return matrix, metadata


# --------------------------------------------------
# 2. Build travel time matrix
# --------------------------------------------------

def build_travel_time_matrix(
    G,
    locations,
    distance_matrix,
    show_progress=True,
):

    node_ids = (
        locations["node_id"]
        .astype("int64")
        .tolist()
    )

    count = len(node_ids)

    if distance_matrix.shape != (
        count,
        count,
    ):

        raise ValueError(
            "Distance matrix shape mismatch."
        )

    time_matrix = np.full(
        (count, count),
        np.inf,
        dtype=np.float64,
    )

    distance_mismatches = 0

    maximum_distance_difference = 0.0

    start_time = time.perf_counter()

    for i, origin_node in enumerate(
        node_ids
    ):

        distances, paths = (
            calculate_single_source_paths(
                G,
                origin_node,
            )
        )

        for j, destination_node in enumerate(
            node_ids
        ):

            if destination_node not in paths:

                raise ValueError(
                    f"Unreachable destination: "
                    f"{destination_node}"
                )

            node_path = paths[
                destination_node
            ]

            metrics = calculate_path_metrics(
                G,
                node_path,
            )

            expected_distance = float(
                distance_matrix[i, j]
            )

            actual_distance = metrics[
                "distance_m"
            ]

            difference = abs(
                expected_distance
                - actual_distance
            )

            maximum_distance_difference = max(
                maximum_distance_difference,
                difference,
            )

            if not math.isclose(
                expected_distance,
                actual_distance,
                rel_tol=1e-9,
                abs_tol=1e-6,
            ):

                distance_mismatches += 1

            if not math.isclose(
                float(
                    distances[destination_node]
                ),
                actual_distance,
                rel_tol=1e-9,
                abs_tol=1e-6,
            ):

                raise ValueError(
                    "Path distance and Dijkstra "
                    "distance mismatch."
                )

            time_matrix[i, j] = metrics[
                "travel_time_seconds"
            ]

        completed = i + 1

        if show_progress and (
            completed % 25 == 0
            or completed == count
        ):

            elapsed = (
                time.perf_counter()
                - start_time
            )

            remaining = (
                elapsed
                / completed
                * (count - completed)
            )

            percentage = (
                completed / count * 100
            )

            print(
                f"[{completed:03d}/{count}] "
                f"{percentage:6.2f}% | "
                f"Elapsed: {elapsed:.2f}s | "
                f"ETA: {remaining:.2f}s",
                flush=True,
            )

    elapsed = (
        time.perf_counter()
        - start_time
    )

    if distance_mismatches > 0:

        raise ValueError(
            f"Found {distance_mismatches} "
            "distance inconsistencies."
        )

    return (
        time_matrix,
        elapsed,
        distance_mismatches,
        maximum_distance_difference,
    )


# --------------------------------------------------
# 3. Travel time structural validation
# --------------------------------------------------

def validate_time_matrix(
    time_matrix,
    distance_matrix,
    locations,
    maximum_speed_kph,
    minimum_speed_kph,
):

    count = len(locations)

    if time_matrix.shape != (
        count,
        count,
    ):

        raise ValueError(
            "Invalid travel time matrix shape."
        )

    if distance_matrix.shape != (
        count,
        count,
    ):

        raise ValueError(
            "Invalid distance matrix shape."
        )

    mask = ~np.eye(
        count,
        dtype=bool,
    )

    average_speeds = np.divide(

        distance_matrix[mask] * 3.6,

        time_matrix[mask],

        out=np.full(
            np.count_nonzero(mask),
            np.inf,
        ),

        where=time_matrix[mask] > 0,

    )

    minimum_possible_time = (
        distance_matrix
        / (maximum_speed_kph / 3.6)
    )

    maximum_possible_time = (
        distance_matrix
        / (minimum_speed_kph / 3.6)
    )

    checks = {

        "Correct matrix dimensions": (
            time_matrix.shape
            == distance_matrix.shape
        ),

        "All values are finite": (
            np.isfinite(time_matrix).all()
        ),

        "No negative travel times": (
            (time_matrix >= 0).all()
        ),

        "Diagonal is zero": (
            np.allclose(
                np.diag(time_matrix),
                0,
                atol=1e-9,
                rtol=0,
            )
        ),

        "Distinct locations have positive times": (
            (time_matrix[mask] > 0).all()
        ),

        "Location IDs are unique": (
            locations["location_id"].is_unique
        ),

        "Node IDs are unique": (
            locations["node_id"].is_unique
        ),

        "No unreachable locations": (
            not np.isinf(time_matrix).any()
        ),

        "Average speeds are finite": (
            np.isfinite(
                average_speeds
            ).all()
        ),

        "Average speeds are positive": (
            (average_speeds > 0).all()
        ),

        "Average speeds respect maximum speed": (
            (
                average_speeds
                <= maximum_speed_kph + 1e-4
            ).all()
        ),

        "Average speeds respect minimum speed": (
            (
                average_speeds
                >= minimum_speed_kph - 1e-4
            ).all()
        ),

        "Travel times respect lower bound": (
            (
                time_matrix
                >= minimum_possible_time - 1e-4
            ).all()
        ),

        "Travel times respect upper bound": (
            (
                time_matrix
                <= maximum_possible_time + 1e-4
            ).all()
        ),

    }

    return {
        name: bool(value)
        for name, value in checks.items()
    }


# --------------------------------------------------
# 4. Travel time statistics
# --------------------------------------------------

def calculate_time_statistics(
    time_matrix,
    distance_matrix,
):

    count = time_matrix.shape[0]

    mask = ~np.eye(
        count,
        dtype=bool,
    )

    travel_times = time_matrix[mask]

    average_speeds = (
        distance_matrix[mask]
        / travel_times
        * 3.6
    )

    directional_difference = np.abs(
        time_matrix
        - time_matrix.T
    )

    asymmetric_pairs = int(
        np.count_nonzero(
            np.triu(
                directional_difference > 1e-6,
                k=1,
            )
        )
    )

    total_pairs = (
        count * (count - 1) // 2
    )

    return {

        "location_count": count,

        "matrix_entries": int(
            time_matrix.size
        ),

        "directed_location_pairs": (
            count * (count - 1)
        ),

        "minimum_travel_time_seconds": float(
            travel_times.min()
        ),

        "maximum_travel_time_minutes": float(
            travel_times.max() / 60
        ),

        "mean_travel_time_minutes": float(
            travel_times.mean() / 60
        ),

        "median_travel_time_minutes": float(
            np.median(travel_times) / 60
        ),

        "standard_deviation_minutes": float(
            travel_times.std() / 60
        ),

        "minimum_average_speed_kph": float(
            average_speeds.min()
        ),

        "maximum_average_speed_kph": float(
            average_speeds.max()
        ),

        "mean_average_speed_kph": float(
            average_speeds.mean()
        ),

        "asymmetric_location_pairs": (
            asymmetric_pairs
        ),

        "total_unordered_location_pairs": (
            total_pairs
        ),

        "asymmetric_pair_percentage": (
            asymmetric_pairs
            / total_pairs
            * 100
        ),

        "maximum_directional_difference_minutes": (
            float(
                directional_difference.max()
                / 60
            )
        ),

        "memory_size_kb": (
            time_matrix.nbytes / 1024
        ),

    }


# --------------------------------------------------
# 5. Compare matrix values with direct routes
# --------------------------------------------------

def validate_route_pair(
    G,
    locations,
    distance_matrix,
    time_matrix,
    i,
    j,
):

    origin = locations.iloc[i]

    destination = locations.iloc[j]

    route = calculate_shortest_path(
        G,
        int(origin["node_id"]),
        int(destination["node_id"]),
    )

    matrix_distance = float(
        distance_matrix[i, j]
    )

    matrix_time = float(
        time_matrix[i, j]
    )

    distance_matches = math.isclose(
        matrix_distance,
        route["distance_m"],
        rel_tol=1e-9,
        abs_tol=1e-6,
    )

    time_matches = math.isclose(
        matrix_time,
        route["travel_time_seconds"],
        rel_tol=1e-9,
        abs_tol=1e-6,
    )

    return {

        "origin_location": str(
            origin["location_id"]
        ),

        "destination_location": str(
            destination["location_id"]
        ),

        "matrix_distance_m": matrix_distance,

        "route_distance_m": route[
            "distance_m"
        ],

        "matrix_time_seconds": matrix_time,

        "route_time_seconds": route[
            "travel_time_seconds"
        ],

        "distance_matches": bool(
            distance_matches
        ),

        "time_matches": bool(
            time_matches
        ),

        "passed": bool(
            distance_matches
            and time_matches
        ),

    }


# --------------------------------------------------
# 6. Save travel time matrix
# --------------------------------------------------

def save_time_matrix(
    matrix,
    locations,
    output_path,
):

    np.savez_compressed(

        output_path,

        travel_time_matrix_seconds=matrix,

        location_ids=locations[
            "location_id"
        ].astype(str).to_numpy(dtype=str),

        node_ids=locations[
            "node_id"
        ].to_numpy(dtype=np.int64),

    )


# --------------------------------------------------
# 7. Main
# --------------------------------------------------

def main():

    print("=" * 70)

    print("MASTER TRAVEL TIME MATRIX GENERATION")

    print("=" * 70)

    config = load_config()

    print("\n===== LOADING ROUTING DATA =====")

    G = load_road_network()

    edge_report = validate_edge_attributes(G)

    if not edge_report["all_edges_valid"]:

        raise ValueError(
            "Invalid road network attributes."
        )

    locations = (
        load_routing_locations()
        .reset_index(drop=True)
    )

    students = load_default_students()

    scenario_locations = (
        build_scenario_locations(
            students,
            locations,
        )
    )

    distance_matrix, distance_metadata = (
        load_verified_distance_matrix(
            config,
            locations,
        )
    )

    print("[PASS] Distance matrix validated")

    print("[PASS] Source fingerprints match")

    print("[PASS] Location and node order match")

    print("Road nodes:", G.number_of_nodes())

    print("Road edges:", G.number_of_edges())

    print("Master locations:", len(locations))

    print(
        "Scenario locations:",
        len(scenario_locations),
    )

    # ----------------------------------------------
    # 8. Road speed bounds
    # ----------------------------------------------

    speeds = [

        float(data["speed_kph"])

        for _, _, _, data in G.edges(
            keys=True,
            data=True,
        )

    ]

    minimum_speed = min(speeds)

    maximum_speed = max(speeds)

    print("\n===== MODELLED SPEED BOUNDS =====")

    print(
        "Minimum edge speed:",
        f"{minimum_speed:.2f} km/h",
    )

    print(
        "Maximum edge speed:",
        f"{maximum_speed:.2f} km/h",
    )

    # ----------------------------------------------
    # 9. Generate master matrix
    # ----------------------------------------------

    print("\n===== GENERATING TRAVEL TIME MATRIX =====")

    print("Path objective: Shortest distance")

    print("Time unit: seconds")

    print("Pickup service time included: False")

    print("Live traffic included: False")

    (
        master_time_matrix,
        generation_time,
        distance_mismatches,
        maximum_distance_difference,
    ) = build_travel_time_matrix(
        G,
        locations,
        distance_matrix,
    )

    # ----------------------------------------------
    # 10. Extract default scenario
    # ----------------------------------------------

    extraction_start = time.perf_counter()

    scenario_time_matrix = (
        extract_scenario_matrix(
            master_time_matrix,
            locations,
            scenario_locations,
        )
    )

    scenario_distance_matrix = (
        extract_scenario_matrix(
            distance_matrix,
            locations,
            scenario_locations,
        )
    )

    extraction_time = (
        time.perf_counter()
        - extraction_start
    )

    print("\n===== MATRIX DIMENSIONS =====")

    print(
        "Master time matrix:",
        master_time_matrix.shape,
    )

    print(
        "Scenario time matrix:",
        scenario_time_matrix.shape,
    )

    print(
        "Generation time:",
        f"{generation_time:.3f} seconds",
    )

    print(
        "Extraction time:",
        f"{extraction_time * 1000:.4f} ms",
    )

    # ----------------------------------------------
    # 11. Structural validation
    # ----------------------------------------------

    checks = {}

    master_checks = validate_time_matrix(
        master_time_matrix,
        distance_matrix,
        locations,
        maximum_speed,
        minimum_speed,
    )

    scenario_checks = validate_time_matrix(
        scenario_time_matrix,
        scenario_distance_matrix,
        scenario_locations,
        maximum_speed,
        minimum_speed,
    )

    for name, passed in master_checks.items():

        checks[
            f"Master: {name}"
        ] = passed

    for name, passed in scenario_checks.items():

        checks[
            f"Scenario: {name}"
        ] = passed

    checks[
        "All path distances match distance matrix"
    ] = (
        distance_mismatches == 0
    )

    checks[
        "Distance matrix source validation passed"
    ] = bool(
        distance_metadata[
            "all_checks_passed"
        ]
    )

    checks[
        "Master distance and time dimensions match"
    ] = (
        master_time_matrix.shape
        == distance_matrix.shape
    )

    checks[
        "Scenario distance and time dimensions match"
    ] = (
        scenario_time_matrix.shape
        == scenario_distance_matrix.shape
    )

    # ----------------------------------------------
    # 12. Reference route validation
    # ----------------------------------------------

    print("\n===== REFERENCE ROUTE CHECKS =====")

    last_index = (
        len(scenario_locations) - 1
    )

    reference_pairs = [

        (0, last_index),

        (0, 1),

        (1, 2),

        (2, 1),

        (1, last_index),

        (last_index - 1, last_index),

        (last_index, 0),

        (0, 0),

    ]

    reference_results = []

    for i, j in reference_pairs:

        result = validate_route_pair(
            G,
            scenario_locations,
            scenario_distance_matrix,
            scenario_time_matrix,
            i,
            j,
        )

        name = (
            f"Reference "
            f"{result['origin_location']} -> "
            f"{result['destination_location']}"
        )

        checks[name] = result["passed"]

        reference_results.append(result)

        status = (
            "PASS"
            if result["passed"]
            else "FAIL"
        )

        print(
            f"[{status}] {name}: "
            f"{result['matrix_distance_m'] / 1000:.3f} km | "
            f"{result['matrix_time_seconds'] / 60:.3f} min"
        )

    # ----------------------------------------------
    # 13. Random route validation
    # ----------------------------------------------

    print("\n===== RANDOM ROUTE SPOT CHECKS =====")

    rng = np.random.default_rng(42)

    selected_pairs = set()

    while len(selected_pairs) < 20:

        i, j = rng.integers(
            0,
            len(locations),
            size=2,
        )

        if i != j:

            selected_pairs.add(
                (int(i), int(j))
            )

    sampled_results = []

    for i, j in sorted(selected_pairs):

        result = validate_route_pair(
            G,
            locations,
            distance_matrix,
            master_time_matrix,
            i,
            j,
        )

        name = (
            f"Sample "
            f"{result['origin_location']} -> "
            f"{result['destination_location']}"
        )

        checks[name] = result["passed"]

        sampled_results.append(result)

        status = (
            "PASS"
            if result["passed"]
            else "FAIL"
        )

        print(f"[{status}] {name}")

    # ----------------------------------------------
    # 14. Matrix statistics
    # ----------------------------------------------

    master_statistics = (
        calculate_time_statistics(
            master_time_matrix,
            distance_matrix,
        )
    )

    scenario_statistics = (
        calculate_time_statistics(
            scenario_time_matrix,
            scenario_distance_matrix,
        )
    )

    print("\n===== MASTER TIME MATRIX STATISTICS =====")

    for key, value in master_statistics.items():

        if isinstance(value, float):

            print(f"{key}: {value:.4f}")

        else:

            print(f"{key}: {value}")

    print("\n===== SCENARIO TIME MATRIX STATISTICS =====")

    for key, value in scenario_statistics.items():

        if isinstance(value, float):

            print(f"{key}: {value:.4f}")

        else:

            print(f"{key}: {value}")

    # ----------------------------------------------
    # 15. Direct student-to-school travel times
    # ----------------------------------------------

    direct_school_times = (
        scenario_time_matrix[
            1:last_index,
            last_index,
        ] / 60
    )

    maximum_ride_time = float(
        config["students"][
            "max_ride_time_minutes"
        ]
    )

    direct_times_exceeding_limit = int(
        np.count_nonzero(
            direct_school_times
            > maximum_ride_time
        )
    )

    direct_school_statistics = {

        "student_count": len(
            direct_school_times
        ),

        "minimum_direct_time_minutes": float(
            direct_school_times.min()
        ),

        "mean_direct_time_minutes": float(
            direct_school_times.mean()
        ),

        "maximum_direct_time_minutes": float(
            direct_school_times.max()
        ),

        "configured_ride_time_limit_minutes": (
            maximum_ride_time
        ),

        "direct_times_exceeding_limit": (
            direct_times_exceeding_limit
        ),

        "route_feasibility_evaluated": False,

    }

    print("\n===== DIRECT PICKUP-TO-SCHOOL TIMES =====")

    for key, value in direct_school_statistics.items():

        print(f"{key}: {value}")

    # ----------------------------------------------
    # 16. Final validation
    # ----------------------------------------------

    print("\n===== ALL VALIDATION CHECKS =====")

    for name, passed in checks.items():

        print(
            f"[{'PASS' if passed else 'FAIL'}] "
            f"{name}"
        )

    total_checks = len(checks)

    passed_checks = sum(
        bool(value)
        for value in checks.values()
    )

    failed_checks = (
        total_checks
        - passed_checks
    )

    if failed_checks > 0:

        raise ValueError(
            f"Travel time matrix validation failed: "
            f"{failed_checks} checks."
        )

    # ----------------------------------------------
    # 17. Save output matrices
    # ----------------------------------------------

    master_path = (
        PROCESSED_DIR
        / "master_travel_time_matrix.npz"
    )

    scenario_path = (
        PROCESSED_DIR
        / "default_scenario_travel_time_matrix.npz"
    )

    master_csv_path = (
        RESULTS_DIR
        / "master_travel_time_matrix.csv"
    )

    scenario_csv_path = (
        RESULTS_DIR
        / "default_scenario_travel_time_matrix.csv"
    )

    metadata_path = (
        PROCESSED_DIR
        / "travel_time_matrix_metadata.json"
    )

    save_time_matrix(
        master_time_matrix,
        locations,
        master_path,
    )

    save_time_matrix(
        scenario_time_matrix,
        scenario_locations,
        scenario_path,
    )

    master_ids = locations[
        "location_id"
    ].tolist()

    scenario_ids = scenario_locations[
        "location_id"
    ].tolist()

    pd.DataFrame(
        master_time_matrix,
        index=master_ids,
        columns=master_ids,
    ).to_csv(
        master_csv_path,
        index_label="origin_location",
        float_format="%.6f",
    )

    pd.DataFrame(
        scenario_time_matrix,
        index=scenario_ids,
        columns=scenario_ids,
    ).to_csv(
        scenario_csv_path,
        index_label="origin_location",
        float_format="%.6f",
    )

    # ----------------------------------------------
    # 18. Metadata
    # ----------------------------------------------

    metadata = {

        "status": "Ready",

        "algorithm": "Single-source Dijkstra",

        "path_objective": "Shortest distance",

        "edge_weight": "length",

        "time_attribute": "travel_time",

        "time_unit": "seconds",

        "matrix_dtype": "float64",

        "directed_network": True,

        "dijkstra_calls": len(locations),

        "master_matrix_shape": list(
            master_time_matrix.shape
        ),

        "scenario_matrix_shape": list(
            scenario_time_matrix.shape
        ),

        "generation_time_seconds": (
            generation_time
        ),

        "scenario_extraction_time_seconds": (
            extraction_time
        ),

        "minimum_edge_speed_kph": (
            minimum_speed
        ),

        "maximum_edge_speed_kph": (
            maximum_speed
        ),

        "distance_mismatches": (
            distance_mismatches
        ),

        "maximum_distance_difference_m": (
            maximum_distance_difference
        ),

        "master_statistics": (
            master_statistics
        ),

        "scenario_statistics": (
            scenario_statistics
        ),

        "direct_school_statistics": (
            direct_school_statistics
        ),

        "pickup_service_time_included": False,

        "live_traffic_included": False,

        "total_checks": total_checks,

        "passed_checks": passed_checks,

        "failed_checks": failed_checks,

        "all_checks_passed": (
            failed_checks == 0
        ),

        "checks": [

            {
                "check": name,
                "passed": bool(passed),
            }

            for name, passed in checks.items()

        ],

        "reference_routes": (
            reference_results
        ),

        "sampled_routes": (
            sampled_results
        ),

        "source_fingerprints": {

            **distance_metadata[
                "source_fingerprints"
            ],

            "distance_matrix_sha256": (
                calculate_file_hash(
                    PROCESSED_DIR
                    / "master_distance_matrix.npz"
                )
            ),

        },

        "files": {

            "master_matrix": (
                master_path.relative_to(
                    BASE_DIR
                ).as_posix()
            ),

            "scenario_matrix": (
                scenario_path.relative_to(
                    BASE_DIR
                ).as_posix()
            ),

            "master_csv": (
                master_csv_path.relative_to(
                    BASE_DIR
                ).as_posix()
            ),

            "scenario_csv": (
                scenario_csv_path.relative_to(
                    BASE_DIR
                ).as_posix()
            ),

        },

        "limitations": [

            "Travel times follow shortest-distance paths.",

            "Travel times are modelled estimates.",

            "Live traffic is not included.",

            "Pickup service times are not included.",

            "Direct school travel times are not "
            "actual student ride times.",

            "Multi-stop route feasibility has not "
            "been evaluated.",

            "Physical bus accessibility is not "
            "fully verified.",

        ],

    }

    with metadata_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
            ensure_ascii=False,
        )

    # ----------------------------------------------
    # 19. Matrix preview
    # ----------------------------------------------

    print("\n===== SCENARIO TIME MATRIX PREVIEW =====")

    print("Unit: minutes")

    preview = pd.DataFrame(

        scenario_time_matrix[:6, :6] / 60,

        index=scenario_ids[:6],

        columns=scenario_ids[:6],

    )

    print(
        preview.round(3).to_string()
    )

    # ----------------------------------------------
    # 20. Final summary
    # ----------------------------------------------

    print("\n===== FINAL VALIDATION SUMMARY =====")

    print("Total checks:", total_checks)

    print("Passed checks:", passed_checks)

    print("Failed checks:", failed_checks)

    print(
        "Master matrix shape:",
        master_time_matrix.shape,
    )

    print(
        "Scenario matrix shape:",
        scenario_time_matrix.shape,
    )

    print(
        "Distance mismatches:",
        distance_mismatches,
    )

    print(
        "Maximum distance difference:",
        f"{maximum_distance_difference:.9f} m",
    )

    print(
        "Generation time:",
        f"{generation_time:.3f} seconds",
    )

    print(
        "Scenario extraction time:",
        f"{extraction_time * 1000:.4f} ms",
    )

    print(
        "Master NPZ file size:",
        f"{master_path.stat().st_size / 1024:.2f} KB",
    )

    print("\n===== SAVED FILES =====")

    for path in [

        master_path,

        scenario_path,

        master_csv_path,

        scenario_csv_path,

        metadata_path,

    ]:

        print(path)

    print(
        "\nTravel time matrix generation "
        "completed successfully."
    )


if __name__ == "__main__":
    main()