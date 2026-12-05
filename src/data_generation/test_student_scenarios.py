import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_generation.generate_students import (
    generate_students,
)


BASE_DIR = Path(__file__).resolve().parents[2]

CONFIG_PATH = BASE_DIR / "config" / "scenario.json"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
SYNTHETIC_DIR = BASE_DIR / "data" / "synthetic"


def load_json(path):

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def main():

    config = load_json(CONFIG_PATH)

    settings = config["students"]

    default_capacity = config[
        "fleet"
    ]["default_capacity"]

    default_bus_count = config[
        "fleet"
    ]["default_bus_count"]

    locations = pd.read_csv(
        PROCESSED_DIR / "routing_locations.csv"
    )

    valid_pickup_nodes = set(
        locations.loc[
            locations["location_type"] == "pickup",
            "node_id",
        ].astype(int)
    )

    scenarios = [
        ("S01", 10, 42),
        ("S02", 50, 42),
        ("S03", 80, 42),
        ("S04", 100, 42),
        ("S05", 150, 42),
        ("S06", 200, 42),
        ("S07", 80, 123),
        ("S08", 80, 2026),
    ]

    all_checks = []
    scenario_results = []
    generated_datasets = {}

    def validate(scenario_id, name, condition):

        passed = bool(condition)

        all_checks.append({
            "scenario_id": scenario_id,
            "check": name,
            "passed": passed,
        })

        status = "PASS" if passed else "FAIL"

        print(f"[{status}] {name}")

        return passed

    print("=" * 70)
    print("SYNTHETIC STUDENT SCENARIO TESTING")
    print("=" * 70)

    # --------------------------------------------------
    # 1. Valid scenario tests
    # --------------------------------------------------

    for scenario_id, count, seed in scenarios:

        print(
            f"\n===== {scenario_id}: "
            f"{count} STUDENTS | SEED {seed} ====="
        )

        start_time = time.perf_counter()

        students = generate_students(
            student_count=count,
            random_seed=seed,
        )

        elapsed_seconds = (
            time.perf_counter() - start_time
        )

        generated_datasets[
            (count, seed)
        ] = students.copy()

        check_start = len(all_checks)

        validate(
            scenario_id,
            "Correct student count",
            len(students) == count,
        )

        validate(
            scenario_id,
            "Correct number of columns",
            len(students.columns) == 16,
        )

        validate(
            scenario_id,
            "No missing values",
            not students.isna().any().any(),
        )

        validate(
            scenario_id,
            "Unique student IDs",
            students["student_id"].is_unique,
        )

        validate(
            scenario_id,
            "Unique home candidates",
            students["candidate_id"].is_unique,
        )

        validate(
            scenario_id,
            "Unique pickup nodes",
            students["pickup_node_id"].is_unique,
        )

        validate(
            scenario_id,
            "All pickup nodes are valid",
            set(
                students["pickup_node_id"].astype(int)
            ).issubset(valid_pickup_nodes),
        )

        validate(
            scenario_id,
            "Total demand matches student count",
            students["demand"].sum() == count,
        )

        validate(
            scenario_id,
            "Pickup distance constraint satisfied",
            students[
                "home_to_pickup_distance_m"
            ].between(
                0,
                settings[
                    "maximum_home_to_pickup_distance_m"
                ],
            ).all(),
        )

        validate(
            scenario_id,
            "Catchment radius satisfied",
            students[
                "distance_to_school_m"
            ].between(
                0,
                settings["catchment_radius_km"]
                * 1000 + 0.1,
            ).all(),
        )

        validate(
            scenario_id,
            "All records are synthetic",
            students["data_type"].eq(
                "Synthetic"
            ).all(),
        )

        regenerated = generate_students(
            student_count=count,
            random_seed=seed,
        )

        validate(
            scenario_id,
            "Same seed produces identical dataset",
            students.equals(regenerated),
        )

        current_checks = all_checks[check_start:]

        passed_count = sum(
            item["passed"]
            for item in current_checks
        )

        failed_count = (
            len(current_checks) - passed_count
        )

        minimum_buses = math.ceil(
            count / default_capacity
        )

        total_default_capacity = (
            default_bus_count * default_capacity
        )

        scenario_results.append({

            "scenario_id": scenario_id,

            "student_count": count,

            "random_seed": seed,

            "unique_pickup_nodes": int(
                students["pickup_node_id"].nunique()
            ),

            "total_demand": int(
                students["demand"].sum()
            ),

            "mean_pickup_distance_m": round(
                float(
                    students[
                        "home_to_pickup_distance_m"
                    ].mean()
                ),
                2,
            ),

            "maximum_pickup_distance_m": round(
                float(
                    students[
                        "home_to_pickup_distance_m"
                    ].max()
                ),
                2,
            ),

            "mean_school_distance_km": round(
                float(
                    students[
                        "distance_to_school_m"
                    ].mean()
                ) / 1000,
                3,
            ),

            "minimum_buses_by_capacity": minimum_buses,

            "default_fleet_capacity_sufficient": (
                count <= total_default_capacity
            ),

            "generation_time_seconds": round(
                elapsed_seconds,
                4,
            ),

            "total_checks": len(current_checks),

            "passed_checks": passed_count,

            "failed_checks": failed_count,

            "status": (
                "PASS"
                if failed_count == 0
                else "FAIL"
            ),

        })

        print(
            f"Generation time: "
            f"{elapsed_seconds:.4f} seconds"
        )

        print(
            "Minimum buses by capacity:",
            minimum_buses,
        )

        print(
            "Scenario result:",
            f"{passed_count}/{len(current_checks)}",
        )

    # --------------------------------------------------
    # 2. Different seed tests
    # --------------------------------------------------

    print("\n===== RANDOM SEED DIVERSITY =====")

    seed_42 = generated_datasets[(80, 42)]
    seed_123 = generated_datasets[(80, 123)]
    seed_2026 = generated_datasets[(80, 2026)]

    seed_comparisons = [
        (42, 123, seed_42, seed_123),
        (42, 2026, seed_42, seed_2026),
        (123, 2026, seed_123, seed_2026),
    ]

    diversity_results = []

    for seed_a, seed_b, data_a, data_b in (
        seed_comparisons
    ):

        nodes_a = set(data_a["pickup_node_id"])
        nodes_b = set(data_b["pickup_node_id"])

        shared_nodes = len(
            nodes_a.intersection(nodes_b)
        )

        unique_nodes = len(
            nodes_a.union(nodes_b)
        )

        similarity = (
            shared_nodes / unique_nodes
            if unique_nodes
            else 0
        )

        validate(
            "SEED-DIVERSITY",
            f"Seeds {seed_a} and {seed_b} "
            f"produce different pickup sets",
            nodes_a != nodes_b,
        )

        diversity_results.append({
            "seed_a": seed_a,
            "seed_b": seed_b,
            "shared_pickup_nodes": shared_nodes,
            "jaccard_similarity": round(
                similarity,
                4,
            ),
        })

        print("Shared pickup nodes:", shared_nodes)

        print(
            "Jaccard similarity:",
            f"{similarity:.2%}",
        )

    # --------------------------------------------------
    # 3. Invalid input tests
    # --------------------------------------------------

    print("\n===== INVALID INPUT TESTS =====")

    invalid_inputs = [
        ("Negative student count", -10, 42),
        ("Zero student count", 0, 42),
        ("Below minimum count", 9, 42),
        ("Above maximum count", 201, 42),
        ("Excessive student count", 500, 42),
        ("Non-integer student count", 80.5, 42),
        ("Negative random seed", 80, -1),
        ("Non-integer random seed", 80, 1.5),
    ]

    for name, count, seed in invalid_inputs:

        rejected = False

        try:

            generate_students(
                student_count=count,
                random_seed=seed,
            )

        except ValueError:

            rejected = True

        validate(
            "INVALID-INPUT",
            f"{name} rejected",
            rejected,
        )

    # --------------------------------------------------
    # 4. Default dataset consistency
    # --------------------------------------------------

    print("\n===== DEFAULT DATASET CONSISTENCY =====")

    saved_default = pd.read_csv(
        SYNTHETIC_DIR / "students_80_seed_42.csv"
    )

    try:

        pd.testing.assert_frame_equal(
            saved_default.reset_index(drop=True),
            seed_42.reset_index(drop=True),
            check_dtype=False,
            check_exact=False,
            atol=1e-7,
            rtol=0,
        )

        default_consistent = True

    except AssertionError:

        default_consistent = False

    validate(
        "DEFAULT-CONSISTENCY",
        "Saved default dataset matches regenerated data",
        default_consistent,
    )

    # --------------------------------------------------
    # 5. Save scenario test results
    # --------------------------------------------------

    results_df = pd.DataFrame(
        scenario_results
    )

    results_path = (
        SYNTHETIC_DIR
        / "student_scenario_test_results.csv"
    )

    results_df.to_csv(
        results_path,
        index=False,
        encoding="utf-8",
    )

    passed_checks = sum(
        item["passed"]
        for item in all_checks
    )

    failed_checks = (
        len(all_checks) - passed_checks
    )

    report = {

        "valid_scenarios_tested": len(scenarios),

        "valid_scenarios_passed": int(
            results_df["status"].eq("PASS").sum()
        ),

        "invalid_inputs_tested": len(invalid_inputs),

        "seed_comparisons": len(seed_comparisons),

        "total_checks": len(all_checks),

        "passed_checks": passed_checks,

        "failed_checks": failed_checks,

        "all_checks_passed": failed_checks == 0,

        "minimum_supported_students": settings[
            "min_count"
        ],

        "maximum_supported_students": settings[
            "max_count"
        ],

        "default_bus_capacity": default_capacity,

        "default_bus_count": default_bus_count,

        "average_generation_time_seconds": round(
            float(
                results_df[
                    "generation_time_seconds"
                ].mean()
            ),
            4,
        ),

        "seed_diversity_results": diversity_results,

        "scenario_results": scenario_results,

        "checks": all_checks,

        "route_feasibility_evaluated": False,

        "test_date": (
            datetime.now(timezone.utc)
            .date()
            .isoformat()
        ),

        "limitations": [
            "Scenario generation tests do not "
            "establish route feasibility.",
            "Minimum bus requirements are based "
            "on seat capacity only.",
            "Generation times depend on hardware.",
            "Different seeds may share some "
            "pickup locations.",
        ],

    }

    report_path = (
        SYNTHETIC_DIR
        / "student_scenario_test_report.json"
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

    # --------------------------------------------------
    # 6. Print final summary
    # --------------------------------------------------

    print("\n===== SCENARIO COMPARISON =====")

    print(
        results_df[
            [
                "scenario_id",
                "student_count",
                "random_seed",
                "unique_pickup_nodes",
                "minimum_buses_by_capacity",
                "generation_time_seconds",
                "status",
            ]
        ].to_string(index=False)
    )

    print("\n===== FINAL TEST SUMMARY =====")

    print("Valid scenarios:", len(scenarios))

    print(
        "Valid scenarios passed:",
        report["valid_scenarios_passed"],
    )

    print(
        "Invalid inputs tested:",
        len(invalid_inputs),
    )

    print("Total checks:", len(all_checks))
    print("Passed checks:", passed_checks)
    print("Failed checks:", failed_checks)

    print(
        "Average generation time:",
        report["average_generation_time_seconds"],
        "seconds",
    )

    print("\n===== SAVED FILES =====")

    print(results_path)
    print(report_path)

    if failed_checks > 0:

        raise ValueError(
            "One or more scenario tests failed."
        )

    print(
        "\nAll student scenario tests "
        "completed successfully."
    )


if __name__ == "__main__":
    main()