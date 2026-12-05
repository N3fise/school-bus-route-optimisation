import json
import time
from pathlib import Path
from functools import lru_cache

import numpy as np

from src.routing.routing_data import (
    load_config,
    load_routing_locations,
    build_scenario_locations,
)

from src.routing.travel_time_matrix import (
    load_verified_distance_matrix,
)

from src.routing.distance_matrix import (
    calculate_file_hash,
)

from src.data_generation.generate_students import (
    generate_students,
)


BASE_DIR = Path(__file__).resolve().parents[2]
PROCESSED_DIR = BASE_DIR / "data" / "processed"

DISTANCE_PATH = (
    PROCESSED_DIR / "master_distance_matrix.npz"
)

TIME_PATH = (
    PROCESSED_DIR / "master_travel_time_matrix.npz"
)

TIME_METADATA_PATH = (
    PROCESSED_DIR / "travel_time_matrix_metadata.json"
)

DISTANCE_METADATA_PATH = (
    PROCESSED_DIR / "distance_matrix_metadata.json"
)


# --------------------------------------------------
# 1. Cache source signature
# --------------------------------------------------

def get_source_signature():

    config = load_config()

    paths = [
        BASE_DIR / config["road_network"]["graph_path"],
        BASE_DIR / config["geospatial_data"][
            "routing_locations_path"
        ],
        DISTANCE_PATH,
        TIME_PATH,
        DISTANCE_METADATA_PATH,
        TIME_METADATA_PATH,
    ]

    signature = []

    for path in paths:

        if not path.is_file():
            raise FileNotFoundError(path)

        stat = path.stat()

        signature.append((
            str(path),
            stat.st_size,
            stat.st_mtime_ns,
        ))

    return tuple(signature)


# --------------------------------------------------
# 2. Load and validate master matrices
# --------------------------------------------------

@lru_cache(maxsize=1)
def _load_master_matrices(source_signature):

    config = load_config()

    locations = (
        load_routing_locations()
        .reset_index(drop=True)
    )

    distance_matrix, distance_metadata = (
        load_verified_distance_matrix(
            config,
            locations,
        )
    )

    with TIME_METADATA_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:

        time_metadata = json.load(file)

    if not time_metadata["all_checks_passed"]:

        raise ValueError(
            "Travel time matrix validation failed."
        )

    fingerprints = time_metadata[
        "source_fingerprints"
    ]

    for key, value in distance_metadata[
        "source_fingerprints"
    ].items():

        if fingerprints.get(key) != value:

            raise ValueError(
                "Matrix source fingerprints differ."
            )

    if calculate_file_hash(DISTANCE_PATH) != (
        fingerprints["distance_matrix_sha256"]
    ):

        raise ValueError(
            "Distance matrix has changed."
        )

    with np.load(
        TIME_PATH,
        allow_pickle=False,
    ) as data:

        time_matrix = data[
            "travel_time_matrix_seconds"
        ].copy()

        time_location_ids = data[
            "location_ids"
        ].copy()

        time_node_ids = data[
            "node_ids"
        ].copy()

    location_ids = locations[
        "location_id"
    ].astype(str).to_numpy(dtype=str)

    node_ids = locations[
        "node_id"
    ].to_numpy(dtype=np.int64)

    if not np.array_equal(
        time_location_ids,
        location_ids,
    ):

        raise ValueError(
            "Travel time location order mismatch."
        )

    if not np.array_equal(
        time_node_ids,
        node_ids,
    ):

        raise ValueError(
            "Travel time node order mismatch."
        )

    expected_shape = (
        len(locations),
        len(locations),
    )

    for name, matrix in [
        ("Distance", distance_matrix),
        ("Travel time", time_matrix),
    ]:

        if matrix.shape != expected_shape:

            raise ValueError(
                f"{name} matrix shape mismatch."
            )

        if not np.isfinite(matrix).all():

            raise ValueError(
                f"{name} matrix has invalid values."
            )

        if (matrix < 0).any():

            raise ValueError(
                f"{name} matrix has negative values."
            )

        if not np.allclose(
            np.diag(matrix),
            0,
            atol=1e-9,
            rtol=0,
        ):

            raise ValueError(
                f"{name} matrix diagonal is not zero."
            )

        mask = ~np.eye(
            len(locations),
            dtype=bool,
        )

        if not (matrix[mask] > 0).all():

            raise ValueError(
                f"{name} matrix has invalid off-diagonal values."
            )

    # Protect cached matrices against accidental changes.
    distance_matrix.setflags(write=False)
    time_matrix.setflags(write=False)

    location_index = {
        location_id: index

        for index, location_id
        in enumerate(location_ids)
    }

    return {
        "locations": locations,
        "distance_matrix": distance_matrix,
        "time_matrix": time_matrix,
        "location_index": location_index,
    }


# --------------------------------------------------
# 3. Public cache interface
# --------------------------------------------------

def get_master_matrices():

    return _load_master_matrices(
        get_source_signature()
    )


def clear_matrix_cache():

    _load_master_matrices.cache_clear()


def get_cache_statistics():

    info = _load_master_matrices.cache_info()

    return {
        "hits": info.hits,
        "misses": info.misses,
        "maxsize": info.maxsize,
        "current_size": info.currsize,
    }


# --------------------------------------------------
# 4. Extract scenario matrices
# --------------------------------------------------

def get_scenario_matrices(students):

    master = get_master_matrices()

    scenario_locations = (
        build_scenario_locations(
            students,
            master["locations"],
        )
    )

    location_ids = scenario_locations[
        "location_id"
    ].astype(str).tolist()

    indices = np.asarray(
        [
            master["location_index"][location_id]
            for location_id in location_ids
        ],
        dtype=np.int64,
    )

    selection = np.ix_(
        indices,
        indices,
    )

    distance_matrix = master[
        "distance_matrix"
    ][selection]

    time_matrix = master[
        "time_matrix"
    ][selection]

    return {
        "locations": scenario_locations,
        "distance_matrix_m": distance_matrix,
        "travel_time_matrix_seconds": time_matrix,
        "master_indices": indices,
        "student_count": len(students),
    }


# --------------------------------------------------
# 5. Scenario validation
# --------------------------------------------------

def validate_cached_scenario(
    scenario,
    master,
):

    locations = scenario["locations"]

    distance = scenario["distance_matrix_m"]

    travel_time = scenario[
        "travel_time_matrix_seconds"
    ]

    indices = scenario["master_indices"]

    count = scenario["student_count"]

    expected_shape = (
        count + 2,
        count + 2,
    )

    selection = np.ix_(
        indices,
        indices,
    )

    checks = {

        "Correct location count": (
            len(locations) == count + 2
        ),

        "Correct distance dimensions": (
            distance.shape == expected_shape
        ),

        "Correct time dimensions": (
            travel_time.shape == expected_shape
        ),

        "Distance values match master": (
            np.array_equal(
                distance,
                master["distance_matrix"][selection],
            )
        ),

        "Time values match master": (
            np.array_equal(
                travel_time,
                master["time_matrix"][selection],
            )
        ),

        "Distance diagonal is zero": (
            np.allclose(np.diag(distance), 0)
        ),

        "Time diagonal is zero": (
            np.allclose(np.diag(travel_time), 0)
        ),

        "All distances are finite": (
            np.isfinite(distance).all()
        ),

        "All times are finite": (
            np.isfinite(travel_time).all()
        ),

        "Depot is first": (
            locations.iloc[0]["location_type"]
            == "depot"
        ),

        "School is last": (
            locations.iloc[-1]["location_type"]
            == "school"
        ),

        "Unique master indices": (
            len(np.unique(indices))
            == len(indices)
        ),

    }

    return {
        name: bool(value)
        for name, value in checks.items()
    }


# --------------------------------------------------
# 6. Performance benchmark
# --------------------------------------------------

def main():

    print("=" * 70)
    print("MATRIX CACHE AND PERFORMANCE ENGINE")
    print("=" * 70)

    clear_matrix_cache()

    print("\n===== COLD CACHE LOAD =====")

    start = time.perf_counter()

    master = get_master_matrices()

    cold_load_time = (
        time.perf_counter() - start
    )

    print(
        "Master distance shape:",
        master["distance_matrix"].shape,
    )

    print(
        "Master time shape:",
        master["time_matrix"].shape,
    )

    print(
        "Cold load time:",
        f"{cold_load_time:.4f} seconds",
    )

    print(
        "Cache statistics:",
        get_cache_statistics(),
    )

    print("\n===== WARM CACHE LOAD =====")

    warm_times = []

    for _ in range(20):

        start = time.perf_counter()

        cached_master = get_master_matrices()

        warm_times.append(
            time.perf_counter() - start
        )

    mean_warm_time = float(
        np.mean(warm_times)
    )

    print("Warm load repetitions: 20")

    print(
        "Average warm load:",
        f"{mean_warm_time * 1000:.4f} ms",
    )

    print(
        "Cache statistics:",
        get_cache_statistics(),
    )

    all_checks = {

        "Cached object is reused": (
            cached_master is master
        ),

        "Distance master is read-only": (
            not master["distance_matrix"].flags.writeable
        ),

        "Time master is read-only": (
            not master["time_matrix"].flags.writeable
        ),

        "Expected cache hits": (
            get_cache_statistics()["hits"] == 20
        ),

        "Expected cache misses": (
            get_cache_statistics()["misses"] == 1
        ),

    }

    # ----------------------------------------------
    # 7. Multiple student scenarios
    # ----------------------------------------------

    print("\n===== SCENARIO PERFORMANCE TESTS =====")

    scenario_parameters = [
        (10, 42),
        (50, 42),
        (80, 42),
        (100, 42),
        (150, 42),
        (200, 42),
        (80, 123),
        (80, 2026),
    ]

    scenario_results = []

    for count, seed in scenario_parameters:

        start = time.perf_counter()

        students = generate_students(
            student_count=count,
            random_seed=seed,
        )

        generation_time = (
            time.perf_counter() - start
        )

        start = time.perf_counter()

        scenario = get_scenario_matrices(
            students
        )

        extraction_time = (
            time.perf_counter() - start
        )

        checks = validate_cached_scenario(
            scenario,
            master,
        )

        scenario_id = (
            f"SCENARIO-{count:03d}-SEED-{seed}"
        )

        for name, passed in checks.items():

            all_checks[
                f"{scenario_id}: {name}"
            ] = passed

        passed_count = sum(checks.values())

        result = {

            "scenario_id": scenario_id,

            "student_count": count,

            "random_seed": seed,

            "matrix_shape": list(
                scenario["distance_matrix_m"].shape
            ),

            "generation_time_ms": (
                generation_time * 1000
            ),

            "extraction_time_ms": (
                extraction_time * 1000
            ),

            "total_checks": len(checks),

            "passed_checks": passed_count,

            "status": (
                "PASS"
                if all(checks.values())
                else "FAIL"
            ),

        }

        scenario_results.append(result)

        print(
            f"[{result['status']}] "
            f"{scenario_id} | "
            f"Shape: {count + 2} x {count + 2} | "
            f"Generation: {generation_time * 1000:.2f} ms | "
            f"Extraction: {extraction_time * 1000:.2f} ms | "
            f"Checks: {passed_count}/{len(checks)}"
        )

    # ----------------------------------------------
    # 8. Reproducibility and isolation
    # ----------------------------------------------

    print("\n===== CACHE ISOLATION TESTS =====")

    students = generate_students(
        student_count=80,
        random_seed=42,
    )

    first = get_scenario_matrices(students)

    second = get_scenario_matrices(students)

    all_checks[
        "Repeated distance extraction is reproducible"
    ] = np.array_equal(
        first["distance_matrix_m"],
        second["distance_matrix_m"],
    )

    all_checks[
        "Repeated time extraction is reproducible"
    ] = np.array_equal(
        first["travel_time_matrix_seconds"],
        second["travel_time_matrix_seconds"],
    )

    all_checks[
        "Scenario distance does not share master memory"
    ] = not np.shares_memory(
        first["distance_matrix_m"],
        master["distance_matrix"],
    )

    all_checks[
        "Scenario time does not share master memory"
    ] = not np.shares_memory(
        first["travel_time_matrix_seconds"],
        master["time_matrix"],
    )

    original_distance = float(
        second["distance_matrix_m"][0, 1]
    )

    original_time = float(
        second["travel_time_matrix_seconds"][0, 1]
    )

    first["distance_matrix_m"][0, 1] = -999

    first["travel_time_matrix_seconds"][0, 1] = -999

    third = get_scenario_matrices(students)

    all_checks[
        "Distance cache protected from scenario mutation"
    ] = (
        third["distance_matrix_m"][0, 1]
        == original_distance
    )

    all_checks[
        "Time cache protected from scenario mutation"
    ] = (
        third["travel_time_matrix_seconds"][0, 1]
        == original_time
    )

    # ----------------------------------------------
    # 9. Cache reset validation
    # ----------------------------------------------

    print("\n===== CACHE RESET TEST =====")

    cache_before_reset = get_cache_statistics()

    clear_matrix_cache()

    all_checks[
        "Cache reset clears stored object"
    ] = (
        get_cache_statistics()["current_size"] == 0
    )

    reloaded = get_master_matrices()

    all_checks[
        "Reload creates a new cache object"
    ] = (
        reloaded is not master
    )

    all_checks[
        "Reloaded distance values are unchanged"
    ] = np.array_equal(
        reloaded["distance_matrix"],
        master["distance_matrix"],
    )

    all_checks[
        "Reloaded time values are unchanged"
    ] = np.array_equal(
        reloaded["time_matrix"],
        master["time_matrix"],
    )

    # ----------------------------------------------
    # 10. Validation summary
    # ----------------------------------------------

    all_checks = {
        name: bool(value)
        for name, value in all_checks.items()
    }

    print("\n===== ALL VALIDATION CHECKS =====")

    for name, passed in all_checks.items():

        print(
            f"[{'PASS' if passed else 'FAIL'}] "
            f"{name}"
        )

    total_checks = len(all_checks)

    passed_checks = sum(
        all_checks.values()
    )

    failed_checks = (
        total_checks - passed_checks
    )

    mean_extraction_ms = float(
        np.mean([
            item["extraction_time_ms"]
            for item in scenario_results
        ])
    )

    max_extraction_ms = max(
        item["extraction_time_ms"]
        for item in scenario_results
    )

    memory_kb = (
        master["distance_matrix"].nbytes
        + master["time_matrix"].nbytes
    ) / 1024

    print("\n===== PERFORMANCE SUMMARY =====")

    print(
        "Cold load time:",
        f"{cold_load_time:.4f} seconds",
    )

    print(
        "Average warm load:",
        f"{mean_warm_time * 1000:.4f} ms",
    )

    print(
        "Average scenario extraction:",
        f"{mean_extraction_ms:.4f} ms",
    )

    print(
        "Maximum scenario extraction:",
        f"{max_extraction_ms:.4f} ms",
    )

    print(
        "Master matrices memory:",
        f"{memory_kb:.2f} KB",
    )

    print(
        "Cache before reset:",
        cache_before_reset,
    )

    print("\n===== FINAL VALIDATION SUMMARY =====")

    print(
        "Tested scenarios:",
        len(scenario_results),
    )

    print("Total checks:", total_checks)
    print("Passed checks:", passed_checks)
    print("Failed checks:", failed_checks)

    if failed_checks:

        raise ValueError(
            f"Cache validation failed: "
            f"{failed_checks} checks."
        )

    # ----------------------------------------------
    # 11. Save performance report
    # ----------------------------------------------

    report = {

        "status": "Ready",

        "cache_strategy": (
            "In-memory LRU cache with source signature"
        ),

        "cold_load_time_seconds": cold_load_time,

        "average_warm_load_ms": (
            mean_warm_time * 1000
        ),

        "warm_load_repetitions": 20,

        "average_scenario_extraction_ms": (
            mean_extraction_ms
        ),

        "maximum_scenario_extraction_ms": (
            max_extraction_ms
        ),

        "master_matrix_memory_kb": memory_kb,

        "cache_statistics_before_reset": (
            cache_before_reset
        ),

        "tested_scenarios": len(
            scenario_results
        ),

        "total_checks": total_checks,

        "passed_checks": passed_checks,

        "failed_checks": failed_checks,

        "all_checks_passed": (
            failed_checks == 0
        ),

        "scenario_results": scenario_results,

        "checks": [
            {
                "check": name,
                "passed": passed,
            }

            for name, passed
            in all_checks.items()
        ],

        "limitations": [

            "Cache is local to the Python process.",

            "Source changes trigger cache reload.",

            "Source changes may require matrix regeneration.",

            "New locations outside the master matrix "
            "require additional routing calculations.",

            "Benchmark results depend on hardware.",

            "Optimisation runtime is not included.",

        ],

    }

    report_path = (
        PROCESSED_DIR
        / "matrix_cache_performance.json"
    )

    with report_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
        )

    print("\n===== SAVED FILE =====")

    print(report_path)

    print(
        "\nMatrix cache and performance engine "
        "completed successfully."
    )


if __name__ == "__main__":
    main()