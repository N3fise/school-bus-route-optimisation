import hashlib
import json
import math
import time
from pathlib import Path

import networkx as nx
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
    haversine_distance_m,
)


BASE_DIR = Path(__file__).resolve().parents[2]

PROCESSED_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "data" / "results"

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# --------------------------------------------------
# 1. File fingerprint
# --------------------------------------------------

def calculate_file_hash(path):

    sha256 = hashlib.sha256()

    with Path(path).open("rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):

            sha256.update(chunk)

    return sha256.hexdigest()


# --------------------------------------------------
# 2. Build master distance matrix
# --------------------------------------------------

def build_distance_matrix(
    G,
    locations,
    show_progress=True,
):

    node_ids = (
        locations["node_id"]
        .astype("int64")
        .tolist()
    )

    location_count = len(node_ids)

    if location_count == 0:

        raise ValueError(
            "No routing locations supplied."
        )

    if len(set(node_ids)) != location_count:

        raise ValueError(
            "Duplicate routing nodes."
        )

    if not set(node_ids).issubset(G.nodes):

        raise ValueError(
            "Routing nodes missing from graph."
        )

    matrix = np.full(

        (location_count, location_count),

        np.inf,

        dtype=np.float64,

    )

    start_time = time.perf_counter()

    for i, origin_node in enumerate(node_ids):

        distances = (
            nx.single_source_dijkstra_path_length(

                G,

                source=origin_node,

                weight="length",

            )
        )

        for j, destination_node in enumerate(
            node_ids
        ):

            if destination_node not in distances:

                raise ValueError(

                    f"No route from {origin_node} "
                    f"to {destination_node}."

                )

            matrix[i, j] = float(
                distances[destination_node]
            )

        completed = i + 1

        if show_progress and (

            completed % 25 == 0

            or completed == location_count

        ):

            elapsed = (
                time.perf_counter()
                - start_time
            )

            remaining = (

                elapsed / completed

                * (location_count - completed)

            )

            percentage = (
                completed / location_count * 100
            )

            print(

                f"[{completed:03d}/{location_count}] "

                f"{percentage:6.2f}% | "

                f"Elapsed: {elapsed:.2f}s | "

                f"ETA: {remaining:.2f}s",

                flush=True,

            )

    elapsed = (
        time.perf_counter()
        - start_time
    )

    return matrix, elapsed


# --------------------------------------------------
# 3. Extract scenario matrix
# --------------------------------------------------

def extract_scenario_matrix(
    master_matrix,
    master_locations,
    scenario_locations,
):

    master_ids = (
        master_locations["location_id"]
        .astype(str)
        .tolist()
    )

    if len(set(master_ids)) != len(master_ids):

        raise ValueError(
            "Duplicate master location IDs."
        )

    expected_shape = (
        len(master_ids),
        len(master_ids),
    )

    if master_matrix.shape != expected_shape:

        raise ValueError(
            "Master matrix dimensions are invalid."
        )

    lookup = {

        location_id: index

        for index, location_id
        in enumerate(master_ids)

    }

    scenario_ids = (
        scenario_locations["location_id"]
        .astype(str)
        .tolist()
    )

    if len(set(scenario_ids)) != len(scenario_ids):

        raise ValueError(
            "Duplicate scenario location IDs."
        )

    missing_ids = set(scenario_ids) - set(lookup)

    if missing_ids:

        raise ValueError(
            f"Unknown scenario locations: {missing_ids}"
        )

    indices = [

        lookup[location_id]

        for location_id in scenario_ids

    ]

    scenario_matrix = master_matrix[
        np.ix_(indices, indices)
    ].copy()

    return scenario_matrix


# --------------------------------------------------
# 4. Calculate matrix statistics
# --------------------------------------------------

def calculate_matrix_statistics(matrix):

    count = matrix.shape[0]

    off_diagonal_mask = ~np.eye(
        count,
        dtype=bool,
    )

    distances = matrix[
        off_diagonal_mask
    ]

    difference = np.abs(
        matrix - matrix.T
    )

    asymmetric_pairs = int(

        np.count_nonzero(

            np.triu(
                difference > 1e-6,
                k=1,
            )

        )

    )

    total_pairs = (
        count * (count - 1) // 2
    )

    return {

        "location_count": count,

        "matrix_entries": int(matrix.size),

        "directed_location_pairs": (
            count * (count - 1)
        ),

        "minimum_distance_m": float(
            distances.min()
        ),

        "maximum_distance_m": float(
            distances.max()
        ),

        "mean_distance_m": float(
            distances.mean()
        ),

        "median_distance_m": float(
            np.median(distances)
        ),

        "standard_deviation_m": float(
            distances.std()
        ),

        "asymmetric_location_pairs": (
            asymmetric_pairs
        ),

        "total_unordered_location_pairs": (
            total_pairs
        ),

        "asymmetric_pair_percentage": (

            asymmetric_pairs / total_pairs * 100

        ),

        "maximum_directional_difference_m": (
            float(difference.max())
        ),

        "memory_size_kb": (
            matrix.nbytes / 1024
        ),

    }


# --------------------------------------------------
# 5. Structural matrix validation
# --------------------------------------------------

def validate_matrix_structure(
    matrix,
    locations,
):

    count = len(locations)

    if matrix.shape != (count, count):

        raise ValueError(
            "Invalid matrix dimensions."
        )

    off_diagonal = ~np.eye(
        count,
        dtype=bool,
    )

    checks = {

        "Matrix has correct dimensions": (

            matrix.shape == (count, count)

        ),

        "Matrix contains finite values": (

            np.isfinite(matrix).all()

        ),

        "Matrix contains no negative distances": (

            (matrix >= 0).all()

        ),

        "Matrix diagonal is zero": (

            np.allclose(
                np.diag(matrix),
                0,
                atol=1e-9,
                rtol=0,
            )

        ),

        "All distinct locations have positive distance": (

            (matrix[off_diagonal] > 0).all()

        ),

        "Location IDs are unique": (

            locations["location_id"].is_unique

        ),

        "Node IDs are unique": (

            locations["node_id"].is_unique

        ),

        "Matrix contains no unreachable locations": (

            not np.isinf(matrix).any()

        ),

    }

    return checks


# --------------------------------------------------
# 6. Geographic lower-bound validation
# --------------------------------------------------

def validate_geographic_distances(
    matrix,
    locations,
):

    coordinates = locations[
        ["latitude", "longitude"]
    ].to_numpy(dtype=float)

    violations = 0

    for i in range(len(locations)):

        for j in range(i + 1, len(locations)):

            direct_distance = (
                haversine_distance_m(

                    coordinates[i, 0],

                    coordinates[i, 1],

                    coordinates[j, 0],

                    coordinates[j, 1],

                )
            )

            minimum_distance = (
                direct_distance * 0.99 - 1.0
            )

            if matrix[i, j] < minimum_distance:

                violations += 1

            if matrix[j, i] < minimum_distance:

                violations += 1

    return violations


# --------------------------------------------------
# 7. Triangle inequality validation
# --------------------------------------------------

def validate_triangle_inequality(matrix):

    count = matrix.shape[0]

    violations = 0

    tolerance_m = 1e-5

    for k in range(count):

        alternative = (

            matrix[:, k, None]

            + matrix[k, None, :]

        )

        violations += int(

            np.count_nonzero(

                matrix > (
                    alternative + tolerance_m
                )

            )

        )

    return violations


# --------------------------------------------------
# 8. Independent route spot checks
# --------------------------------------------------

def validate_sampled_routes(
    G,
    matrix,
    locations,
    sample_count=20,
    random_seed=42,
):

    rng = np.random.default_rng(
        random_seed
    )

    count = len(locations)

    if sample_count > count * (count - 1):

        raise ValueError(
            "Too many sample pairs requested."
        )

    selected_pairs = set()

    while len(selected_pairs) < sample_count:

        i, j = rng.integers(

            0,

            count,

            size=2,

        )

        if i != j:

            selected_pairs.add(
                (int(i), int(j))
            )

    results = []

    for i, j in sorted(selected_pairs):

        origin = locations.iloc[i]

        destination = locations.iloc[j]

        route = calculate_shortest_path(

            G,

            int(origin["node_id"]),

            int(destination["node_id"]),

        )

        matrix_distance = float(
            matrix[i, j]
        )

        route_distance = float(
            route["distance_m"]
        )

        difference = abs(

            matrix_distance - route_distance

        )

        passed = math.isclose(

            matrix_distance,

            route_distance,

            rel_tol=1e-9,

            abs_tol=1e-6,

        )

        results.append({

            "origin_location": str(
                origin["location_id"]
            ),

            "destination_location": str(
                destination["location_id"]
            ),

            "matrix_distance_m": matrix_distance,

            "route_distance_m": route_distance,

            "absolute_difference_m": difference,

            "passed": bool(passed),

        })

    return results


# --------------------------------------------------
# 9. Save distance matrix
# --------------------------------------------------

def save_distance_matrix(
    matrix,
    locations,
    output_path,
):

    np.savez_compressed(

        output_path,

        distance_matrix_m=matrix,

        location_ids=locations[
            "location_id"
        ].astype(str).to_numpy(dtype=str),

        node_ids=locations[
            "node_id"
        ].to_numpy(dtype=np.int64),

    )


# --------------------------------------------------
# 10. Main
# --------------------------------------------------

def main():

    print("=" * 70)

    print("MASTER DISTANCE MATRIX GENERATION")

    print("=" * 70)

    config = load_config()

    print("\n===== LOADING ROUTING DATA =====")

    G = load_road_network()

    edge_report = validate_edge_attributes(G)

    if not edge_report["all_edges_valid"]:

        raise ValueError(
            "Road edge attributes are invalid."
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

    print("Road nodes:", G.number_of_nodes())

    print("Road edges:", G.number_of_edges())

    print("Master locations:", len(locations))

    print(
        "Scenario locations:",
        len(scenario_locations),
    )

    print("\n===== GENERATING MASTER MATRIX =====")

    print("Algorithm: Single-source Dijkstra")

    print("Weight: length")

    print("Distance unit: metres")

    print("Data type: float64")

    master_matrix, generation_time = (
        build_distance_matrix(

            G,

            locations,

            show_progress=True,

        )
    )

    print(

        "\nGeneration time:",

        f"{generation_time:.3f} seconds",

    )

    # ----------------------------------------------
    # 11. Extract default scenario
    # ----------------------------------------------

    extraction_start = time.perf_counter()

    scenario_matrix = extract_scenario_matrix(

        master_matrix,

        locations,

        scenario_locations,

    )

    extraction_time = (

        time.perf_counter()

        - extraction_start

    )

    print("\n===== SCENARIO MATRIX =====")

    print(
        "Master dimensions:",
        master_matrix.shape,
    )

    print(
        "Scenario dimensions:",
        scenario_matrix.shape,
    )

    print(

        "Extraction time:",

        f"{extraction_time * 1000:.4f} ms",

    )

    # ----------------------------------------------
    # 12. Validate matrices
    # ----------------------------------------------

    print("\n===== MASTER MATRIX VALIDATION =====")

    checks = {}

    master_checks = validate_matrix_structure(

        master_matrix,

        locations,

    )

    for name, condition in master_checks.items():

        checks[f"Master: {name}"] = bool(
            condition
        )

    print("\n===== SCENARIO MATRIX VALIDATION =====")

    scenario_checks = validate_matrix_structure(

        scenario_matrix,

        scenario_locations,

    )

    for name, condition in scenario_checks.items():

        checks[f"Scenario: {name}"] = bool(
            condition
        )

    print("\n===== GEOGRAPHIC VALIDATION =====")

    geographic_violations = (
        validate_geographic_distances(

            master_matrix,

            locations,

        )
    )

    checks[
        "Geographic lower-bound validation"
    ] = (
        geographic_violations == 0
    )

    print(

        "Geographic violations:",

        geographic_violations,

    )

    print("\n===== TRIANGLE INEQUALITY =====")

    triangle_violations = (
        validate_triangle_inequality(
            master_matrix
        )
    )

    checks[
        "Triangle inequality satisfied"
    ] = (
        triangle_violations == 0
    )

    print(
        "Triangle inequality violations:",
        triangle_violations,
    )

    # ----------------------------------------------
    # 13. Reference route checks
    # ----------------------------------------------

    print("\n===== REFERENCE ROUTE CHECKS =====")

    reference_pairs = [

        (0, len(scenario_locations) - 1),

        (0, 1),

        (1, 2),

        (2, 1),

        (1, len(scenario_locations) - 1),

        (
            len(scenario_locations) - 2,
            len(scenario_locations) - 1,
        ),

        (len(scenario_locations) - 1, 0),

        (0, 0),

    ]

    for i, j in reference_pairs:

        origin = scenario_locations.iloc[i]

        destination = scenario_locations.iloc[j]

        route = calculate_shortest_path(

            G,

            int(origin["node_id"]),

            int(destination["node_id"]),

        )

        passed = math.isclose(

            float(scenario_matrix[i, j]),

            route["distance_m"],

            rel_tol=1e-9,

            abs_tol=1e-6,

        )

        check_name = (

            f"Reference route "

            f"{origin['location_id']} -> "

            f"{destination['location_id']}"

        )

        checks[check_name] = bool(passed)

        print(

            f"[{'PASS' if passed else 'FAIL'}] "

            f"{check_name}: "

            f"{scenario_matrix[i, j] / 1000:.3f} km"

        )

    # ----------------------------------------------
    # 14. Random route spot checks
    # ----------------------------------------------

    print("\n===== RANDOM ROUTE SPOT CHECKS =====")

    sampled_routes = validate_sampled_routes(

        G,

        master_matrix,

        locations,

        sample_count=20,

        random_seed=42,

    )

    for result in sampled_routes:

        name = (

            f"Sample {result['origin_location']} -> "

            f"{result['destination_location']}"

        )

        checks[name] = result["passed"]

        print(

            f"[{'PASS' if result['passed'] else 'FAIL'}] "

            f"{name}"

        )

    # ----------------------------------------------
    # 15. Scenario ordering checks
    # ----------------------------------------------

    checks["Depot is first scenario location"] = (

        scenario_locations.iloc[0][
            "location_type"
        ] == "depot"

    )

    checks["School is last scenario location"] = (

        scenario_locations.iloc[-1][
            "location_type"
        ] == "school"

    )

    checks["Scenario size matches student count"] = (

        len(scenario_locations)
        == len(students) + 2

    )

    # ----------------------------------------------
    # 16. Matrix statistics
    # ----------------------------------------------

    master_statistics = (
        calculate_matrix_statistics(
            master_matrix
        )
    )

    scenario_statistics = (
        calculate_matrix_statistics(
            scenario_matrix
        )
    )

    print("\n===== MASTER MATRIX STATISTICS =====")

    for key, value in master_statistics.items():

        if isinstance(value, float):

            print(f"{key}: {value:.4f}")

        else:

            print(f"{key}: {value}")

    print("\n===== SCENARIO MATRIX STATISTICS =====")

    for key, value in scenario_statistics.items():

        if isinstance(value, float):

            print(f"{key}: {value:.4f}")

        else:

            print(f"{key}: {value}")

    # ----------------------------------------------
    # 17. Print all validation results
    # ----------------------------------------------

    print("\n===== ALL VALIDATION CHECKS =====")

    for name, condition in checks.items():

        print(

            f"[{'PASS' if condition else 'FAIL'}] "

            f"{name}"

        )

    total_checks = len(checks)

    passed_checks = sum(

        bool(value)

        for value in checks.values()

    )

    failed_checks = (

        total_checks - passed_checks

    )

    if failed_checks > 0:

        raise ValueError(

            f"Distance matrix validation failed: "

            f"{failed_checks} checks."

        )

    # ----------------------------------------------
    # 18. Save master and scenario matrices
    # ----------------------------------------------

    master_path = (

        PROCESSED_DIR

        / "master_distance_matrix.npz"

    )

    scenario_path = (

        PROCESSED_DIR

        / "default_scenario_distance_matrix.npz"

    )

    master_csv_path = (

        RESULTS_DIR

        / "master_distance_matrix.csv"

    )

    scenario_csv_path = (

        RESULTS_DIR

        / "default_scenario_distance_matrix.csv"

    )

    report_path = (

        PROCESSED_DIR

        / "distance_matrix_metadata.json"

    )

    save_distance_matrix(

        master_matrix,

        locations,

        master_path,

    )

    save_distance_matrix(

        scenario_matrix,

        scenario_locations,

        scenario_path,

    )

    master_ids = (
        locations["location_id"].tolist()
    )

    scenario_ids = (
        scenario_locations["location_id"].tolist()
    )

    pd.DataFrame(

        master_matrix,

        index=master_ids,

        columns=master_ids,

    ).to_csv(

        master_csv_path,

        index_label="origin_location",

        float_format="%.6f",

    )

    pd.DataFrame(

        scenario_matrix,

        index=scenario_ids,

        columns=scenario_ids,

    ).to_csv(

        scenario_csv_path,

        index_label="origin_location",

        float_format="%.6f",

    )

    # ----------------------------------------------
    # 19. Source fingerprints
    # ----------------------------------------------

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

    # ----------------------------------------------
    # 20. Metadata
    # ----------------------------------------------

    report = {

        "status": "Ready",

        "algorithm": "Single-source Dijkstra",

        "edge_weight": "length",

        "distance_unit": "metres",

        "matrix_dtype": "float64",

        "directed_network": True,

        "dijkstra_calls": len(locations),

        "master_matrix_shape": list(
            master_matrix.shape
        ),

        "scenario_matrix_shape": list(
            scenario_matrix.shape
        ),

        "generation_time_seconds": (
            generation_time
        ),

        "scenario_extraction_time_seconds": (
            extraction_time
        ),

        "master_statistics": master_statistics,

        "scenario_statistics": scenario_statistics,

        "geographic_violations": (
            geographic_violations
        ),

        "triangle_inequality_violations": (
            triangle_violations
        ),

        "total_checks": total_checks,

        "passed_checks": passed_checks,

        "failed_checks": failed_checks,

        "all_checks_passed": (
            failed_checks == 0
        ),

        "checks": [

            {

                "check": name,

                "passed": bool(value),

            }

            for name, value in checks.items()

        ],

        "sampled_routes": sampled_routes,

        "source_fingerprints": {

            "road_network_sha256": (
                calculate_file_hash(graph_path)
            ),

            "routing_locations_sha256": (
                calculate_file_hash(locations_path)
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

            "Distances follow the general "
            "directed road network.",

            "Physical school bus accessibility "
            "has not been fully verified.",

            "Shortest-distance paths are not "
            "necessarily fastest paths.",

            "Travel times are calculated "
            "in a separate stage.",

        ],

    }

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

    # ----------------------------------------------
    # 21. Matrix preview
    # ----------------------------------------------

    print("\n===== SCENARIO MATRIX PREVIEW (METRES) =====")

    preview = pd.DataFrame(

        scenario_matrix[:6, :6],

        index=scenario_ids[:6],

        columns=scenario_ids[:6],

    )

    print(
        preview.round(2).to_string()
    )

    # ----------------------------------------------
    # 22. Final summary
    # ----------------------------------------------

    print("\n===== FINAL VALIDATION SUMMARY =====")

    print("Total checks:", total_checks)

    print("Passed checks:", passed_checks)

    print("Failed checks:", failed_checks)

    print(
        "Master matrix shape:",
        master_matrix.shape,
    )

    print(
        "Scenario matrix shape:",
        scenario_matrix.shape,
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

        report_path,

    ]:

        print(path)

    print(

        "\nDistance matrix generation "
        "completed successfully."

    )


if __name__ == "__main__":
    main()