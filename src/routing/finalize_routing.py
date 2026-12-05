import json
import unittest
from datetime import date
from pathlib import Path

import numpy as np

from src.routing.routing_data import (
    load_config,
    load_default_students,
)

from src.routing.matrix_cache import (
    get_master_matrices,
    get_scenario_matrices,
)


BASE_DIR = Path(__file__).resolve().parents[2]

CONFIG_PATH = BASE_DIR / "config" / "scenario.json"

PROCESSED_DIR = BASE_DIR / "data" / "processed"

RESULTS_DIR = BASE_DIR / "data" / "results"

SOURCES_DIR = BASE_DIR / "data" / "sources"


def read_json(path):

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json(path, data):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temporary_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
        )

    temporary_path.replace(path)


def relative_path(path):

    return path.relative_to(
        BASE_DIR
    ).as_posix()


def main():

    print("=" * 70)
    print("ROUTING ENGINE FINAL INTEGRATION")
    print("=" * 70)

    config = load_config()

    # ------------------------------------------
    # 1. Required files
    # ------------------------------------------

    required_files = {

        "Scenario routing locations":
            PROCESSED_DIR
            / "default_scenario_routing_locations.csv",

        "Master distance matrix":
            PROCESSED_DIR
            / "master_distance_matrix.npz",

        "Default distance matrix":
            PROCESSED_DIR
            / "default_scenario_distance_matrix.npz",

        "Master travel time matrix":
            PROCESSED_DIR
            / "master_travel_time_matrix.npz",

        "Default travel time matrix":
            PROCESSED_DIR
            / "default_scenario_travel_time_matrix.npz",

        "Shortest path validation":
            RESULTS_DIR
            / "shortest_path_validation.json",

        "Distance matrix metadata":
            PROCESSED_DIR
            / "distance_matrix_metadata.json",

        "Travel time matrix metadata":
            PROCESSED_DIR
            / "travel_time_matrix_metadata.json",

        "Route geometry validation":
            PROCESSED_DIR
            / "route_geometry_validation.json",

        "Cache performance report":
            PROCESSED_DIR
            / "matrix_cache_performance.json",

        "Geometry validation map":
            RESULTS_DIR
            / "route_geometry_validation_map.html",

        "Routing methodology":
            SOURCES_DIR
            / "routing_methodology.md",

        "Automated regression tests":
            BASE_DIR
            / "tests"
            / "test_routing_engine.py",
    }

    print("\n===== REQUIRED FILES =====")

    missing_files = []

    for name, path in required_files.items():

        exists = (
            path.is_file()
            and path.stat().st_size > 0
        )

        print(
            f"[{'PASS' if exists else 'FAIL'}] "
            f"{name}"
        )

        if not exists:
            missing_files.append(name)

    if missing_files:

        raise FileNotFoundError(
            f"Missing required files: {missing_files}"
        )

    # ------------------------------------------
    # 2. Previous validation reports
    # ------------------------------------------

    report_files = {

        "shortest_path":
            required_files[
                "Shortest path validation"
            ],

        "distance_matrix":
            required_files[
                "Distance matrix metadata"
            ],

        "travel_time_matrix":
            required_files[
                "Travel time matrix metadata"
            ],

        "route_geometry":
            required_files[
                "Route geometry validation"
            ],

        "matrix_cache":
            required_files[
                "Cache performance report"
            ],
    }

    reports = {
        name: read_json(path)

        for name, path in report_files.items()
    }

    validation_results = {}

    print("\n===== VALIDATION REPORTS =====")

    for name, report in reports.items():

        total = int(report["total_checks"])
        passed = int(report["passed_checks"])
        failed = int(report["failed_checks"])

        valid = (
            total > 0
            and passed == total
            and failed == 0
            and report["all_checks_passed"]
        )

        validation_results[name] = {
            "total": total,
            "passed": passed,
            "failed": failed,
            "valid": bool(valid),
        }

        print(
            f"[{'PASS' if valid else 'FAIL'}] "
            f"{name}: {passed}/{total}"
        )

        if not valid:

            raise ValueError(
                f"Validation failed: {name}"
            )

    # ------------------------------------------
    # 3. Master and scenario matrices
    # ------------------------------------------

    print("\n===== MATRIX INTEGRATION =====")

    master = get_master_matrices()

    students = load_default_students()

    scenario = get_scenario_matrices(
        students
    )

    master_count = len(
        master["locations"]
    )

    scenario_count = len(
        scenario["locations"]
    )

    distance = scenario[
        "distance_matrix_m"
    ]

    travel_time = scenario[
        "travel_time_matrix_seconds"
    ]

    locations = scenario["locations"]

    print("Master locations:", master_count)
    print("Default students:", len(students))
    print("Scenario locations:", scenario_count)
    print("Distance shape:", distance.shape)
    print("Time shape:", travel_time.shape)

    # ------------------------------------------
    # 4. Verify saved scenario matrices
    # ------------------------------------------

    with np.load(
        required_files["Default distance matrix"],
        allow_pickle=False,
    ) as data:

        saved_distance = data[
            "distance_matrix_m"
        ].copy()

        saved_distance_ids = data[
            "location_ids"
        ].copy()

    with np.load(
        required_files["Default travel time matrix"],
        allow_pickle=False,
    ) as data:

        saved_time = data[
            "travel_time_matrix_seconds"
        ].copy()

        saved_time_ids = data[
            "location_ids"
        ].copy()

    scenario_ids = locations[
        "location_id"
    ].astype(str).to_numpy(dtype=str)

    # ------------------------------------------
    # 5. Automated regression tests
    # ------------------------------------------

    print("\n===== AUTOMATED REGRESSION TESTS =====")

    suite = unittest.defaultTestLoader.loadTestsFromName(
        "tests.test_routing_engine"
    )

    result = unittest.TextTestRunner(
        verbosity=1
    ).run(suite)

    if not result.wasSuccessful():

        raise RuntimeError(
            "Routing regression tests failed."
        )

    if (
        result.testsRun == 0
        or result.skipped
        or result.expectedFailures
    ):

        raise RuntimeError(
            "Regression test execution incomplete."
        )

    unit_tests_passed = result.testsRun

    # ------------------------------------------
    # 6. Final consistency checks
    # ------------------------------------------

    print("\n===== FINAL CONSISTENCY CHECKS =====")

    checks = {

        "Geospatial data ready": (
            config["geospatial_data"]["status"]
            == "Ready"
        ),

        "Synthetic student data ready": (
            config["student_data"]["status"]
            == "Ready"
        ),

        "All required files exist": (
            not missing_files
        ),

        "All previous reports passed": (
            all(
                item["valid"]
                for item in validation_results.values()
            )
        ),

        "Master location count matches config": (
            master_count
            == config["geospatial_data"][
                "total_routing_locations"
            ]
        ),

        "Master distance shape correct": (
            master["distance_matrix"].shape
            == (master_count, master_count)
        ),

        "Master time shape correct": (
            master["time_matrix"].shape
            == (master_count, master_count)
        ),

        "Default student count matches config": (
            len(students)
            == config["students"]["default_count"]
        ),

        "Scenario location count correct": (
            scenario_count == len(students) + 2
        ),

        "Scenario distance dimensions correct": (
            distance.shape
            == (scenario_count, scenario_count)
        ),

        "Scenario time dimensions correct": (
            travel_time.shape == distance.shape
        ),

        "Depot is first": (
            locations.iloc[0]["location_type"]
            == "depot"
        ),

        "School is last": (
            locations.iloc[-1]["location_type"]
            == "school"
        ),

        "Total demand matches student count": (
            int(locations["demand"].sum())
            == len(students)
        ),

        "Saved distance matches cached scenario": (
            np.array_equal(
                saved_distance,
                distance,
            )
        ),

        "Saved time matches cached scenario": (
            np.array_equal(
                saved_time,
                travel_time,
            )
        ),

        "Saved distance location order correct": (
            np.array_equal(
                saved_distance_ids,
                scenario_ids,
            )
        ),

        "Saved time location order correct": (
            np.array_equal(
                saved_time_ids,
                scenario_ids,
            )
        ),

        "Automated regression tests passed": (
            result.wasSuccessful()
            and result.testsRun > 0
        ),

        "Master matrices are read-only": (
            not master[
                "distance_matrix"
            ].flags.writeable

            and not master[
                "time_matrix"
            ].flags.writeable
        ),
    }

    checks = {
        name: bool(value)

        for name, value in checks.items()
    }

    for name, passed in checks.items():

        print(
            f"[{'PASS' if passed else 'FAIL'}] "
            f"{name}"
        )

    final_checks = len(checks)

    final_passed = sum(
        checks.values()
    )

    if not all(checks.values()):

        raise ValueError(
            "Final routing integration failed."
        )

    # ------------------------------------------
    # 7. Validation totals
    # ------------------------------------------

    # Recorded result from stage 6.2.
    # These checks are not rerun by this script.
    routing_integration_checks = 12

    report_checks = sum(
        item["total"]

        for item in validation_results.values()
    )

    routing_total = (
        routing_integration_checks
        + report_checks
        + unit_tests_passed
        + final_checks
    )

    # Recorded cumulative result from stage 5.7.
    previous_data_checks = 201

    combined_total = (
        previous_data_checks
        + routing_total
    )

    # ------------------------------------------
    # 8. Routing engine summary
    # ------------------------------------------

    cache_report = reports["matrix_cache"]

    summary_path = (
        PROCESSED_DIR
        / "routing_engine_summary.json"
    )

    documentation_path = required_files[
        "Routing methodology"
    ]

    summary = {

        "status": "Ready",

        "school_name": config["school"]["name"],

        "algorithm": "Dijkstra",

        "path_objective": "Shortest Distance",

        "road_network": {

            "node_count":
                config["road_network"]["node_count"],

            "edge_count":
                config["road_network"]["edge_count"],

            "directed": True,

            "strongly_connected": True,

            "live_traffic_included": False,
        },

        "master_matrices": {

            "location_count": master_count,

            "shape": [
                master_count,
                master_count,
            ],

            "matrix_entries":
                master_count ** 2,

            "directed_location_pairs":
                master_count * (master_count - 1),

            "distance_unit": "metres",

            "travel_time_unit": "seconds",

            "pickup_service_time_included": False,
        },

        "default_scenario": {

            "student_count": len(students),

            "location_count": scenario_count,

            "matrix_shape": list(distance.shape),

            "depot_index": 0,

            "school_index": scenario_count - 1,

            "total_demand": int(
                locations["demand"].sum()
            ),
        },

        "performance": {

            "cold_load_seconds":
                cache_report[
                    "cold_load_time_seconds"
                ],

            "average_warm_load_ms":
                cache_report[
                    "average_warm_load_ms"
                ],

            "average_scenario_extraction_ms":
                cache_report[
                    "average_scenario_extraction_ms"
                ],

            "maximum_scenario_extraction_ms":
                cache_report[
                    "maximum_scenario_extraction_ms"
                ],

            "master_matrix_memory_kb":
                cache_report[
                    "master_matrix_memory_kb"
                ],
        },

        "validation": {

            "recorded_routing_integration_checks":
                routing_integration_checks,

            "report_checks": report_checks,

            "report_results": validation_results,

            "automated_unit_tests":
                unit_tests_passed,

            "finalisation_checks": final_checks,

            "finalisation_passed": final_passed,

            "total_routing_checks_and_tests":
                routing_total,

            "recorded_previous_data_checks":
                previous_data_checks,

            "combined_project_checks_and_tests":
                combined_total,

            "all_checks_passed": True,

            "checks": checks,
        },

        "files": {

            name: relative_path(path)

            for name, path
            in required_files.items()
        },

        "route_geometry_ready": True,

        "matrix_cache_ready": True,

        "route_feasibility_evaluated": False,

        "route_optimisation_completed": False,

        "finalised_date": date.today().isoformat(),

        "limitations": [

            "Travel times use modelled road speeds.",

            "No live traffic data is included.",

            "Bus-specific accessibility is not fully verified.",

            "Pickup safety is not independently verified.",

            "New locations may require additional routing.",

            "Route feasibility has not been evaluated.",
        ],
    }

    # ------------------------------------------
    # 9. Update project configuration
    # ------------------------------------------

    config["routing_engine"] = {

        "status": "Ready",

        "algorithm": "Dijkstra",

        "path_objective": "Shortest Distance",

        "master_location_count": master_count,

        "distance_unit": "metres",

        "travel_time_unit": "seconds",

        "master_distance_matrix_path":
            relative_path(
                required_files[
                    "Master distance matrix"
                ]
            ),

        "master_travel_time_matrix_path":
            relative_path(
                required_files[
                    "Master travel time matrix"
                ]
            ),

        "default_scenario_locations_path":
            relative_path(
                required_files[
                    "Scenario routing locations"
                ]
            ),

        "summary_path":
            relative_path(summary_path),

        "documentation_path":
            relative_path(documentation_path),

        "matrix_cache_enabled": True,

        "route_geometry_ready": True,

        "automated_validation_passed": True,

        "automated_unit_tests":
            unit_tests_passed,

        "total_checks_and_tests":
            routing_total,

        "pickup_service_time_included": False,

        "route_feasibility_evaluated": False,

        "route_optimisation_completed": False,

        "finalised_date": date.today().isoformat(),
    }

    save_json(
        summary_path,
        summary,
    )

    save_json(
        CONFIG_PATH,
        config,
    )

    # ------------------------------------------
    # 10. Final summary
    # ------------------------------------------

    print("\n===== FINAL ROUTING ENGINE SUMMARY =====")

    print("Status: Ready")

    print("Master locations:", master_count)

    print("Scenario locations:", scenario_count)

    print(
        "Previous routing report checks:",
        report_checks,
    )

    print(
        "Automated regression tests:",
        unit_tests_passed,
    )

    print(
        "Finalisation checks:",
        f"{final_passed}/{final_checks}",
    )

    print(
        "Total routing checks and tests:",
        routing_total,
    )

    print(
        "Combined project checks and tests:",
        combined_total,
    )

    print("Failed checks: 0")

    print("Matrix cache: Ready")

    print("Route geometry: Ready")

    print("Route feasibility: Not evaluated")

    print("Route optimisation: Pending")

    print("\n===== SAVED FILES =====")

    print(summary_path)
    print(CONFIG_PATH)

    print(
        "\nRouting engine final integration "
        "completed successfully."
    )


if __name__ == "__main__":

    main()