
import json
import math
from pathlib import Path

import pandas as pd

from src.optimisation.route_models import BusSpec

from src.optimisation.baseline import (
    solve_nearest_neighbour,
)

from src.optimisation.basic_baseline import (
    solve_basic_nearest_neighbour,
)

from src.optimisation.route_evaluator import (
    build_default_fleet,
)

from src.routing.routing_data import (
    load_config,
    load_default_students,
)

from src.routing.matrix_cache import (
    get_scenario_matrices,
)

from src.data_generation.generate_students import (
    generate_students,
)


BASE_DIR = Path(__file__).resolve().parents[2]

RESULTS_DIR = BASE_DIR / "data" / "results"

PROCESSED_DIR = BASE_DIR / "data" / "processed"

CONFIG_PATH = BASE_DIR / "config" / "scenario.json"


def validate_solution(solution, scenario, fleet):

    locations = scenario["locations"]

    distance_matrix = scenario[
        "distance_matrix_m"
    ]

    time_matrix = scenario[
        "travel_time_matrix_seconds"
    ]

    expected = set(
        locations.loc[
            locations["location_type"] == "pickup",
            "student_id",
        ].astype(str)
    )

    journeys = [
        journey
        for route in solution.routes
        for journey in route.student_journeys
    ]

    assigned = [
        journey.student_id
        for journey in journeys
    ]

    assigned_set = set(assigned)

    unassigned_set = set(
        solution.unassigned_students
    )

    route_distances_correct = all(

        math.isclose(
            route.distance_km,
            sum(
                distance_matrix[i, j]
                for i, j in zip(
                    route.stop_sequence[:-1],
                    route.stop_sequence[1:],
                )
            ) / 1000,
            rel_tol=1e-9,
            abs_tol=1e-9,
        )

        for route in solution.routes
    )

    route_times_correct = all(

        math.isclose(
            route.driving_time_minutes,
            sum(
                time_matrix[i, j]
                for i, j in zip(
                    route.stop_sequence[:-1],
                    route.stop_sequence[1:],
                )
            ) / 60,
            rel_tol=1e-9,
            abs_tol=1e-9,
        )

        for route in solution.routes
    )

    ride_times_correct = all(

        math.isclose(
            journey.ride_time_minutes,
            (
                journey.school_arrival_seconds
                - journey.pickup_departure_seconds
            ) / 60,
            rel_tol=1e-9,
            abs_tol=1e-9,
        )

        for journey in journeys
    )

    fleet_by_id = {
        bus.bus_id: bus
        for bus in fleet
    }

    route_bus_ids = [
        route.bus_id
        for route in solution.routes
    ]

    checks = {

        "No duplicate student assignments":
            len(assigned) == len(assigned_set),

        "No unexpected students":
            assigned_set.issubset(expected),

        "Correct unassigned students":
            unassigned_set == expected - assigned_set,

        "Complete assignment accounting":
            assigned_set | unassigned_set == expected,

        "Correct assigned student count":
            solution.assigned_student_count
            == len(assigned_set),

        "Correct total student count":
            solution.student_count == len(expected),

        "Fleet size respected":
            len(solution.routes) <= len(fleet),

        "Unique bus assignments":
            len(route_bus_ids)
            == len(set(route_bus_ids)),

        "Valid bus identities":
            set(route_bus_ids).issubset(fleet_by_id),

        "Capacity respected":
            all(
                route.total_demand
                <= route.bus_capacity
                for route in solution.routes
            ),

        "All routes start at depot":
            all(
                route.stop_sequence[0] == 0
                for route in solution.routes
            ),

        "All routes end at school":
            all(
                route.stop_sequence[-1]
                == len(locations) - 1
                for route in solution.routes
            ),

        "No duplicate route pickups":
            all(
                len(route.stop_sequence[1:-1])
                == len(set(route.stop_sequence[1:-1]))
                for route in solution.routes
            ),

        "Route distances match matrix":
            route_distances_correct,

        "Route driving times match matrix":
            route_times_correct,

        "Student ride times are consistent":
            ride_times_correct,

        "Ride time flags are correct":
            all(
                journey.within_ride_time_limit
                == (
                    journey.ride_time_minutes
                    <= journey.max_allowed_ride_time_minutes
                    + 1e-9
                )
                for journey in journeys
            ),

        "Total distance is consistent":
            math.isclose(
                solution.total_distance_km,
                sum(
                    route.distance_km
                    for route in solution.routes
                ),
            ),

        "Feasibility status is consistent":
            solution.is_feasible
            == (
                not solution.unassigned_students
                and not solution.violations
                and all(
                    route.is_feasible
                    for route in solution.routes
                )
            ),

        "Correct route student counts":
            all(
                route.student_count
                == len(route.student_journeys)
                == len(route.stop_sequence) - 2
                for route in solution.routes
            ),
    }

    return {
        name: bool(passed)
        for name, passed in checks.items()
    }


def solution_metrics(solution):

    journeys = [
        journey
        for route in solution.routes
        for journey in route.student_journeys
    ]

    ride_violations = sum(
        not journey.within_ride_time_limit
        for journey in journeys
    )

    return {

        "algorithm": solution.algorithm,

        "student_count": solution.student_count,

        "assigned_students":
            solution.assigned_student_count,

        "unassigned_students":
            len(solution.unassigned_students),

        "coverage_percent":
            solution.assigned_student_count
            / max(solution.student_count, 1) * 100,

        "available_buses":
            solution.available_bus_count,

        "used_buses":
            solution.used_bus_count,

        "distance_km":
            solution.total_distance_km,

        "mean_ride_time_minutes":
            solution.mean_student_ride_time_minutes,

        "max_ride_time_minutes":
            solution.max_student_ride_time_minutes,

        "ride_time_violations":
            ride_violations,

        "computation_time_seconds":
            solution.computation_time_seconds,

        "complete_coverage":
            not solution.unassigned_students,

        "operationally_feasible":
            solution.is_feasible,
    }


def build_test_fleet(bus_count, capacity=30):

    return [
        BusSpec(
            bus_id=f"BUS-{i + 1:03d}",
            capacity=capacity,
            bus_type="Medium School Bus",
            fuel_consumption_l_per_100km=28,
        )
        for i in range(bus_count)
    ]


def main():

    print("=" * 70)
    print("BASELINE FINAL VALIDATION")
    print("=" * 70)

    config = load_config()

    target = config["school"][
        "target_arrival_time"
    ]

    bell = config["school"][
        "bell_time"
    ]

    students = load_default_students()

    scenario = get_scenario_matrices(students)

    fleet = build_default_fleet(config)

    solvers = [
        solve_basic_nearest_neighbour,
        solve_nearest_neighbour,
    ]

    total_checks = 0

    passed_checks = 0

    default_results = []

    scenario_results = []

    print("\n===== DEFAULT SCENARIO VALIDATION =====")

    for solver in solvers:

        solution = solver(
            scenario,
            fleet,
            target,
            bell,
        )

        checks = validate_solution(
            solution,
            scenario,
            fleet,
        )

        total_checks += len(checks)

        passed_checks += sum(checks.values())

        metrics = solution_metrics(solution)

        metrics["validation_checks"] = len(checks)

        metrics["passed_checks"] = sum(
            checks.values()
        )

        default_results.append(metrics)

        print(
            f"\n{solution.algorithm}: "
            f"{sum(checks.values())}/{len(checks)}"
        )

        print(
            "Coverage:",
            f"{metrics['coverage_percent']:.2f}%",
        )

        print(
            "Distance:",
            f"{metrics['distance_km']:.3f} km",
        )

        print(
            "Ride time violations:",
            metrics["ride_time_violations"],
        )

        for name, passed in checks.items():

            if not passed:
                print("[FAIL]", name)

    print("\n===== MULTI-SCENARIO TESTING =====")

    test_scenarios = [
        (10, 1, 42),
        (30, 2, 42),
        (50, 3, 42),
        (80, 4, 42),
        (100, 5, 42),
        (200, 10, 42),
        (80, 4, 123),
        (80, 2, 42),
    ]

    for student_count, bus_count, seed in test_scenarios:

        test_students = generate_students(
            student_count=student_count,
            random_seed=seed,
        )

        test_scenario = get_scenario_matrices(
            test_students
        )

        test_fleet = build_test_fleet(
            bus_count
        )

        for solver in solvers:

            solution = solver(
                test_scenario,
                test_fleet,
                target,
                bell,
            )

            checks = validate_solution(
                solution,
                test_scenario,
                test_fleet,
            )

            total_checks += len(checks)

            passed_checks += sum(
                checks.values()
            )

            record = solution_metrics(
                solution
            )

            record.update({

                "random_seed": seed,

                "validation_checks":
                    len(checks),

                "passed_checks":
                    sum(checks.values()),

                "validation_passed":
                    all(checks.values()),
            })

            scenario_results.append(record)

            print(
                f"{student_count:3d} students | "
                f"{bus_count:2d} buses | "
                f"{solution.algorithm:30s} | "
                f"Assigned: "
                f"{solution.assigned_student_count:3d} | "
                f"Checks: "
                f"{sum(checks.values())}/{len(checks)}"
            )

            for name, passed in checks.items():

                if not passed:
                    print("[FAIL]", name)

    all_passed = (
        total_checks == passed_checks
    )

    report = {

        "status": (
            "Ready"
            if all_passed
            else "Validation Failed"
        ),

        "algorithms": [
            "Basic Nearest Neighbour",
            "Constrained Nearest Neighbour",
        ],

        "default_results": default_results,

        "tested_scenarios": len(test_scenarios),

        "scenario_algorithm_runs":
            len(scenario_results),

        "total_checks": total_checks,

        "passed_checks": passed_checks,

        "failed_checks":
            total_checks - passed_checks,

        "all_checks_passed": all_passed,

        "limitations": [

            "Basic nearest neighbour does not "
            "enforce the maximum student ride time "
            "during route construction.",

            "Constrained nearest neighbour may "
            "leave students unassigned.",

            "Heuristic failure does not prove "
            "mathematical infeasibility.",

            "Partial-coverage distances must not "
            "be used for direct savings comparisons.",

            "Full-coverage basic baseline may violate "
            "operational service constraints.",
        ],
    }

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    comparison_path = (
        RESULTS_DIR
        / "baseline_comparison.csv"
    )

    scenarios_path = (
        RESULTS_DIR
        / "baseline_scenario_tests.csv"
    )

    report_path = (
        PROCESSED_DIR
        / "baseline_summary.json"
    )

    pd.DataFrame(
        default_results
    ).to_csv(
        comparison_path,
        index=False,
    )

    pd.DataFrame(
        scenario_results
    ).to_csv(
        scenarios_path,
        index=False,
    )

    with report_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )

    print("\n===== FINAL SUMMARY =====")

    print("Default algorithm runs:", len(default_results))

    print("Test scenarios:", len(test_scenarios))

    print(
        "Scenario algorithm runs:",
        len(scenario_results),
    )

    print("Total checks:", total_checks)

    print("Passed checks:", passed_checks)

    print(
        "Failed checks:",
        total_checks - passed_checks,
    )

    if not all_passed:

        raise RuntimeError(
            "Baseline validation failed."
        )

    config["baseline"] = {

        "status": "Ready",

        "primary_comparison_method":
            "Basic Nearest Neighbour",

        "secondary_method":
            "Constrained Nearest Neighbour",

        "summary_path":
            "data/processed/baseline_summary.json",

        "automated_validation_passed": True,

        "validation_checks": total_checks,

        "default_results": default_results,

        "optimised_solver_completed": False,
    }

    with CONFIG_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            config,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\n===== SAVED FILES =====")

    print(comparison_path)

    print(scenarios_path)

    print(report_path)

    print(CONFIG_PATH)

    print(
        "\nBaseline final integration "
        "completed successfully."
    )


if __name__ == "__main__":

    main()
