import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[2]

CONFIG_PATH = BASE_DIR / "config" / "scenario.json"

PROCESSED_DIR = BASE_DIR / "data" / "processed"
SYNTHETIC_DIR = BASE_DIR / "data" / "synthetic"
SOURCES_DIR = BASE_DIR / "data" / "sources"
RESULTS_DIR = BASE_DIR / "data" / "results"


def load_json(path):

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json(data, path):

    with path.open("w", encoding="utf-8") as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
        )


def relative_path(path):

    return path.relative_to(BASE_DIR).as_posix()


def main():

    print("=" * 70)
    print("SYNTHETIC STUDENT DATA FINALISATION")
    print("=" * 70)

    config = load_json(CONFIG_PATH)

    settings = config["students"]

    student_count = settings["default_count"]
    random_seed = settings["random_seed"]

    prefix = (
        f"students_{student_count}_seed_{random_seed}"
    )

    student_path = (
        SYNTHETIC_DIR / f"{prefix}.csv"
    )

    metadata_path = (
        SYNTHETIC_DIR / f"{prefix}_metadata.json"
    )

    validation_path = (
        SYNTHETIC_DIR / f"{prefix}_validation.json"
    )

    scenario_results_path = (
        SYNTHETIC_DIR
        / "student_scenario_test_results.csv"
    )

    scenario_report_path = (
        SYNTHETIC_DIR
        / "student_scenario_test_report.json"
    )

    documentation_path = (
        SOURCES_DIR
        / "student_data_methodology.md"
    )

    map_path = (
        RESULTS_DIR
        / (
            f"student_distribution_{student_count}"
            f"_seed_{random_seed}.html"
        )
    )

    geospatial_summary_path = (
        PROCESSED_DIR
        / "geospatial_dataset_summary.json"
    )

    geospatial_validation_path = (
        PROCESSED_DIR
        / "geospatial_validation_report.json"
    )

    required_files = [
        student_path,
        metadata_path,
        validation_path,
        scenario_results_path,
        scenario_report_path,
        documentation_path,
        map_path,
        geospatial_summary_path,
        geospatial_validation_path,
    ]

    # --------------------------------------------------
    # 1. Required file checks
    # --------------------------------------------------

    print("\n===== REQUIRED FILES =====")

    for path in required_files:

        if not path.exists():

            raise FileNotFoundError(path)

        if path.stat().st_size == 0:

            raise ValueError(
                f"Empty file: {path}"
            )

        print(f"[PASS] {path.name}")

    # --------------------------------------------------
    # 2. Load generated data and validation reports
    # --------------------------------------------------

    students = pd.read_csv(student_path)

    metadata = load_json(metadata_path)

    validation = load_json(validation_path)

    scenario_report = load_json(
        scenario_report_path
    )

    geospatial_summary = load_json(
        geospatial_summary_path
    )

    geospatial_validation = load_json(
        geospatial_validation_path
    )

    scenario_results = pd.read_csv(
        scenario_results_path
    )

    # --------------------------------------------------
    # 3. Final consistency checks
    # --------------------------------------------------

    print("\n===== FINAL CONSISTENCY CHECKS =====")

    checks = {

        "Geospatial validation passed": (
            geospatial_validation[
                "all_checks_passed"
            ] is True
        ),

        "Student validation passed": (
            validation[
                "all_checks_passed"
            ] is True
        ),

        "Scenario testing passed": (
            scenario_report[
                "all_checks_passed"
            ] is True
        ),

        "Default student count is correct": (
            len(students) == student_count
        ),

        "Metadata student count is correct": (
            metadata["student_count"]
            == student_count
        ),

        "Metadata random seed is correct": (
            metadata["random_seed"]
            == random_seed
        ),

        "Validation scenario matches metadata": (
            validation["scenario_id"]
            == metadata["scenario_id"]
        ),

        "Validation student count is correct": (
            validation["student_count"]
            == student_count
        ),

        "Validation random seed is correct": (
            validation["random_seed"]
            == random_seed
        ),

        "All valid scenarios passed": (
            scenario_results["status"]
            .eq("PASS").all()
            and len(scenario_results)
            == scenario_report[
                "valid_scenarios_tested"
            ]
        ),

        "Student IDs are unique": (
            students["student_id"].is_unique
        ),

        "Pickup nodes are unique": (
            students["pickup_node_id"].is_unique
        ),

        "No missing student values": (
            not students.isna().any().any()
        ),

        "Total demand matches student count": (
            students["demand"].sum()
            == student_count
        ),

        "Student records are synthetic": (
            students["data_type"]
            .eq("Synthetic").all()
        ),

    }

    for name, condition in checks.items():

        status = (
            "PASS" if condition else "FAIL"
        )

        print(f"[{status}] {name}")

    if not all(checks.values()):

        raise ValueError(
            "Student data finalisation failed."
        )

    # --------------------------------------------------
    # 4. Aggregate validation results
    # --------------------------------------------------

    geospatial_checks = int(
        geospatial_validation["total_checks"]
    )

    student_checks = int(
        validation["total_checks"]
    )

    scenario_checks = int(
        scenario_report["total_checks"]
    )

    total_checks = (
        geospatial_checks
        + student_checks
        + scenario_checks
    )

    total_passed = (
        int(geospatial_validation["passed_checks"])
        + int(validation["passed_checks"])
        + int(scenario_report["passed_checks"])
    )

    total_failed = total_checks - total_passed

    if total_failed != 0:

        raise ValueError(
            "Previous validation failures detected."
        )

    finalised_date = (
        datetime.now(timezone.utc)
        .date()
        .isoformat()
    )

    # --------------------------------------------------
    # 5. Create final student dataset summary
    # --------------------------------------------------

    summary_path = (
        SYNTHETIC_DIR
        / "student_dataset_summary.json"
    )

    summary = {

        "status": "Ready",

        "scenario_id": metadata["scenario_id"],

        "school_name": config["school"]["name"],

        "student_count": student_count,

        "random_seed": random_seed,

        "minimum_supported_students": settings[
            "min_count"
        ],

        "maximum_supported_students": settings[
            "max_count"
        ],

        "unique_home_candidates": int(
            students["candidate_id"].nunique()
        ),

        "unique_pickup_nodes": int(
            students["pickup_node_id"].nunique()
        ),

        "total_demand": int(
            students["demand"].sum()
        ),

        "column_count": len(students.columns),

        "missing_values": int(
            students.isna().sum().sum()
        ),

        "mean_home_to_pickup_distance_m": metadata[
            "mean_home_to_pickup_distance_m"
        ],

        "maximum_home_to_pickup_distance_m": metadata[
            "maximum_home_to_pickup_distance_m"
        ],

        "mean_home_to_school_distance_km": metadata[
            "mean_home_to_school_distance_km"
        ],

        "maximum_home_to_school_distance_km": metadata[
            "maximum_home_to_school_distance_km"
        ],

        "validation": {

            "geospatial_checks": geospatial_checks,

            "student_checks": student_checks,

            "scenario_checks": scenario_checks,

            "total_previous_checks": total_checks,

            "total_previous_passed": total_passed,

            "total_previous_failed": total_failed,

            "finalisation_checks": len(checks),

            "finalisation_passed": sum(
                bool(value)
                for value in checks.values()
            ),

            "all_checks_passed": True,

        },

        "scenario_testing": {

            "valid_scenarios_tested": scenario_report[
                "valid_scenarios_tested"
            ],

            "valid_scenarios_passed": scenario_report[
                "valid_scenarios_passed"
            ],

            "invalid_inputs_tested": scenario_report[
                "invalid_inputs_tested"
            ],

            "average_generation_time_seconds": (
                scenario_report[
                    "average_generation_time_seconds"
                ]
            ),

        },

        "files": {

            "student_dataset": relative_path(
                student_path
            ),

            "metadata": relative_path(
                metadata_path
            ),

            "validation_report": relative_path(
                validation_path
            ),

            "scenario_results": relative_path(
                scenario_results_path
            ),

            "scenario_test_report": relative_path(
                scenario_report_path
            ),

            "distribution_map": relative_path(
                map_path
            ),

            "documentation": relative_path(
                documentation_path
            ),

        },

        "data_type": "Synthetic",

        "shared_pickup_enabled": False,

        "route_feasibility_evaluated": False,

        "route_optimisation_completed": False,

        "finalised_date": finalised_date,

        "limitations": [
            "No actual student records are used.",
            "Pickup distances are Euclidean.",
            "Physical pickup safety is not verified.",
            "Route feasibility has not been evaluated.",
        ],

    }

    # --------------------------------------------------
    # 6. Update project configuration
    # --------------------------------------------------

    config["students"].update({

        "generation_status": "Ready",

        "default_scenario_id": metadata[
            "scenario_id"
        ],

        "default_dataset_path": relative_path(
            student_path
        ),

        "metadata_path": relative_path(
            metadata_path
        ),

        "validation_report_path": relative_path(
            validation_path
        ),

        "scenario_test_report_path": relative_path(
            scenario_report_path
        ),

        "summary_path": relative_path(
            summary_path
        ),

        "unique_pickup_per_student": True,

        "reproducible_generation": True,

        "automated_validation_passed": True,

        "supported_range_tested": True,

        "student_validation_checks": student_checks,

        "scenario_validation_checks": scenario_checks,

    })

    config["student_data"] = {

        "status": "Ready",

        "data_type": "Synthetic",

        "default_scenario_id": metadata[
            "scenario_id"
        ],

        "default_student_count": student_count,

        "default_random_seed": random_seed,

        "summary_path": relative_path(
            summary_path
        ),

        "documentation_path": relative_path(
            documentation_path
        ),

        "map_path": relative_path(
            map_path
        ),

        "map_generated": True,

        "route_feasibility_evaluated": False,

        "finalised_date": finalised_date,

    }

    # --------------------------------------------------
    # 7. Update geospatial scenario readiness
    # --------------------------------------------------

    geospatial_summary[
        "scenario_readiness"
    ].update({

        "student_generation_completed": True,

        "student_validation_completed": True,

        "student_scenario_testing_completed": True,

        "default_student_count": student_count,

        "default_scenario_id": metadata[
            "scenario_id"
        ],

        "route_optimisation_completed": False,

    })

    # --------------------------------------------------
    # 8. Save updated files
    # --------------------------------------------------

    save_json(summary, summary_path)

    save_json(config, CONFIG_PATH)

    save_json(
        geospatial_summary,
        geospatial_summary_path,
    )

    # --------------------------------------------------
    # 9. Print final summary
    # --------------------------------------------------

    print("\n===== FINAL STUDENT DATA SUMMARY =====")

    print("Scenario:", metadata["scenario_id"])

    print("Students:", student_count)

    print("Random seed:", random_seed)

    print(
        "Unique home candidates:",
        summary["unique_home_candidates"],
    )

    print(
        "Unique pickup nodes:",
        summary["unique_pickup_nodes"],
    )

    print("Missing values:", summary["missing_values"])

    print(
        "Supported student range:",
        f'{settings["min_count"]}'
        f' - {settings["max_count"]}',
    )

    print("\n===== VALIDATION SUMMARY =====")

    print("Geospatial checks:", geospatial_checks)

    print("Student checks:", student_checks)

    print("Scenario checks:", scenario_checks)

    print(
        "Previous validation checks:",
        f"{total_passed}/{total_checks}",
    )

    print(
        "Finalisation checks:",
        f"{len(checks)}/{len(checks)}",
    )

    print(
        "Combined checks:",
        f"{total_passed + len(checks)}"
        f"/{total_checks + len(checks)}",
    )

    print("\n===== PROJECT READINESS =====")

    print("Geospatial data: Ready")

    print("Synthetic student data: Ready")

    print("Route calculation: Pending")

    print("Route optimisation: Pending")

    print("Route feasibility: Not evaluated")

    print("\n===== UPDATED FILES =====")

    print(summary_path)
    print(CONFIG_PATH)
    print(geospatial_summary_path)

    print(
        "\nSynthetic student data finalisation "
        "completed successfully."
    )


if __name__ == "__main__":
    main()