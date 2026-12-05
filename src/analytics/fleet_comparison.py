import math
import time
from pathlib import Path

import pandas as pd

from src.routing.routing_data import load_config
from src.routing.matrix_cache import get_scenario_matrices

from src.data_generation.generate_students import generate_students

from src.optimisation.route_models import BusSpec
from src.optimisation.ortools_solver import solve_ortools
from src.optimisation.finalize_baseline import validate_solution


BASE_DIR = Path(__file__).resolve().parents[2]


def build_mixed_fleet(counts, config=None):

    if config is None:
        config = load_config()

    bus_types = config["fleet"]["bus_types"]

    if len(counts) != len(bus_types):
        raise ValueError(
            "A count is required for each bus type."
        )

    if any(
        not isinstance(count, int) or count < 0
        for count in counts
    ):
        raise ValueError(
            "Bus counts must be non-negative integers."
        )

    total_buses = sum(counts)

    max_buses = config["fleet"]["max_bus_count"]

    if not 1 <= total_buses <= max_buses:
        raise ValueError(
            f"Fleet must contain 1-{max_buses} buses."
        )

    fleet = []

    for bus_type, count in zip(bus_types, counts):

        for _ in range(count):

            fleet.append(
                BusSpec(
                    bus_id=f"BUS-{len(fleet) + 1:03d}",
                    capacity=bus_type["capacity"],
                    bus_type=bus_type["name"],
                    fuel_consumption_l_per_100km=(
                        bus_type[
                            "fuel_consumption_l_per_100km"
                        ]
                    )
                )
            )

    return fleet


def get_fleet_scenarios(student_count):

    # Target approximately 150% seat availability.
    target_capacity = math.ceil(
        student_count * 1.5
    )

    scenarios = {

        "Standard Fleet": [
            0,
            min(12, math.ceil(target_capacity / 30)),
            0,
            0
        ],

        "Small Bus Fleet": [
            min(12, math.ceil(target_capacity / 20)),
            0,
            0,
            0
        ],

        "Large Bus Fleet": [
            0,
            0,
            min(12, math.ceil(target_capacity / 40)),
            0
        ],

        "Extra Large Fleet": [
            0,
            0,
            0,
            min(
                12,
                max(1, math.floor(target_capacity / 50))
            )
        ]
    }

    # Mixed fleet: 2 small, 1 medium, 1 large
    # per approximately 80 students.

    multiplier = max(
        1,
        math.ceil(student_count / 80)
    )

    scenarios["Mixed Fleet"] = [
        2 * multiplier,
        multiplier,
        multiplier,
        0
    ]

    return scenarios


def calculate_fleet_metrics(
    name,
    fleet,
    solution,
    diesel_price
):

    total_capacity = sum(
        bus.capacity for bus in fleet
    )

    total_fuel = sum(
        route.distance_km
        * route.fuel_consumption_l_per_100km
        / 100
        for route in solution.routes
    )

    total_cost = total_fuel * diesel_price

    used_capacity = sum(
        route.bus_capacity
        for route in solution.routes
    )

    ride_violations = sum(
        not journey.within_ride_time_limit
        for route in solution.routes
        for journey in route.student_journeys
    )

    has_routes = bool(solution.routes)

    return {

        "fleet_name": name,

        "algorithm": solution.algorithm,

        "available_buses": len(fleet),

        "used_buses": solution.used_bus_count,

        "total_capacity": total_capacity,

        "used_capacity": used_capacity,

        "total_students": solution.student_count,

        "assigned_students":
            solution.assigned_student_count,

        "unassigned_students":
            len(solution.unassigned_students),

        "coverage_percent": (
            solution.assigned_student_count
            / solution.student_count * 100
        ),

        "distance_km": (
            solution.total_distance_km
            if has_routes else None
        ),

        "estimated_fuel_liters": (
            total_fuel if has_routes else None
        ),

        "estimated_fuel_cost_qar": (
            total_cost if has_routes else None
        ),

        "mean_ride_time_minutes": (
            solution.mean_student_ride_time_minutes
            if has_routes else None
        ),

        "max_ride_time_minutes": (
            solution.max_student_ride_time_minutes
            if has_routes else None
        ),

        "ride_time_violations": ride_violations,

        "occupancy_percent":
            solution.fleet_occupancy_percent,

        "computation_time_seconds":
            solution.computation_time_seconds,

        "operationally_feasible":
            solution.is_feasible,

        "status": solution.status
    }


def compare_fleets(
    students,
    config=None,
    fleet_scenarios=None,
    search_seconds=15,
    initial_attempts=30
):

    if config is None:
        config = load_config()

    if fleet_scenarios is None:
        fleet_scenarios = get_fleet_scenarios(
            len(students)
        )

    scenario = get_scenario_matrices(students)

    diesel_price = config["fuel"][
        "diesel_price_qar_per_liter"
    ]

    target = config["school"][
        "target_arrival_time"
    ]

    bell = config["school"]["bell_time"]

    results = []
    solutions = {}

    for name, counts in fleet_scenarios.items():

        print("\n" + "=" * 60, flush=True)
        print(f"FLEET: {name}", flush=True)
        print("=" * 60, flush=True)

        fleet = build_mixed_fleet(
            counts,
            config
        )

        total_capacity = sum(
            bus.capacity for bus in fleet
        )

        print(f"Buses: {len(fleet)}")
        print(f"Seats: {total_capacity}")
        print(f"Students: {len(students)}")

        solution = solve_ortools(
            scenario=scenario,
            fleet=fleet,
            target_arrival_time=target,
            bell_time=bell,
            time_limit_seconds=search_seconds,
            use_warm_start=True,
            initial_attempts=initial_attempts
        )

        checks = validate_solution(
            solution,
            scenario,
            fleet
        )

        validation_passed = all(checks.values())

        if not validation_passed:

            failed_checks = [
                key
                for key, passed in checks.items()
                if not passed
            ]

            raise RuntimeError(
                f"{name}: validation failed: "
                f"{failed_checks}"
            )

        metrics = calculate_fleet_metrics(
            name,
            fleet,
            solution,
            diesel_price
        )

        metrics["validation_passed"] = (
            validation_passed
        )

        metrics["validation_checks"] = len(checks)

        metrics["fleet_configuration"] = (
            " + ".join(
                f"{count} x {bus_type['capacity']} seats"
                for count, bus_type in zip(
                    counts,
                    config["fleet"]["bus_types"]
                )
                if count > 0
            )
        )

        results.append(metrics)

        solutions[name] = {
            "fleet": fleet,
            "solution": solution,
            "metrics": metrics
        }

        print("\nRESULT")

        print(
            f"Assigned: "
            f"{solution.assigned_student_count}"
            f"/{solution.student_count}"
        )

        print(
            f"Feasible: {solution.is_feasible}"
        )

        if solution.routes:

            print(
                f"Distance: "
                f"{metrics['distance_km']:.3f} km"
            )

            print(
                f"Fuel: "
                f"{metrics['estimated_fuel_liters']:.3f} L"
            )

            print(
                f"Fuel cost: "
                f"{metrics['estimated_fuel_cost_qar']:.2f} QAR"
            )

            print(
                f"Mean ride: "
                f"{metrics['mean_ride_time_minutes']:.2f} min"
            )

            print(
                f"Max ride: "
                f"{metrics['max_ride_time_minutes']:.2f} min"
            )

        print(
            f"Validation: "
            f"{sum(checks.values())}/{len(checks)}"
        )

    comparison = pd.DataFrame(results)

    comparison["eligible_for_comparison"] = (

        comparison["operationally_feasible"]

        & comparison["validation_passed"]

        & (
            comparison["assigned_students"]
            == comparison["total_students"]
        )
    )

    comparison["fuel_cost_rank"] = (
        comparison["estimated_fuel_cost_qar"]
        .where(comparison["eligible_for_comparison"])
        .rank(method="min")
    )

    comparison["ride_time_rank"] = (
        comparison["mean_ride_time_minutes"]
        .where(comparison["eligible_for_comparison"])
        .rank(method="min")
    )

    return comparison, solutions


def main():

    started = time.perf_counter()

    config = load_config()

    students = generate_students(
        student_count=80,
        random_seed=42
    )

    print("=" * 70)
    print("MIXED FLEET COMPARISON")
    print("=" * 70)

    comparison, solutions = compare_fleets(
        students=students,
        config=config,
        search_seconds=15,
        initial_attempts=30
    )

    print("\n===== FLEET COMPARISON =====")

    columns = [
        "fleet_name",
        "available_buses",
        "used_buses",
        "total_capacity",
        "assigned_students",
        "distance_km",
        "estimated_fuel_liters",
        "estimated_fuel_cost_qar",
        "mean_ride_time_minutes",
        "max_ride_time_minutes",
        "operationally_feasible"
    ]

    print(
        comparison[columns]
        .round(2)
        .to_string(index=False)
    )

    feasible = comparison.loc[
        comparison["eligible_for_comparison"]
    ]

    print("\n===== BEST FEASIBLE RESULTS =====")

    if feasible.empty:

        print(
            "No complete feasible fleet solution found."
        )

    else:

        lowest_cost = feasible.loc[
            feasible[
                "estimated_fuel_cost_qar"
            ].idxmin()
        ]

        shortest_ride = feasible.loc[
            feasible[
                "mean_ride_time_minutes"
            ].idxmin()
        ]

        shortest_distance = feasible.loc[
            feasible[
                "distance_km"
            ].idxmin()
        ]

        print(
            f"Lowest estimated fuel cost: "
            f"{lowest_cost['fleet_name']} | "
            f"{lowest_cost['estimated_fuel_cost_qar']:.2f} QAR"
        )

        print(
            f"Shortest mean ride: "
            f"{shortest_ride['fleet_name']} | "
            f"{shortest_ride['mean_ride_time_minutes']:.2f} min"
        )

        print(
            f"Shortest distance: "
            f"{shortest_distance['fleet_name']} | "
            f"{shortest_distance['distance_km']:.3f} km"
        )

    print("\n===== FINAL VALIDATION =====")

    checks = {

        "Five fleet scenarios evaluated":
            len(comparison) == 5,

        "Unique fleet names":
            comparison["fleet_name"].is_unique,

        "Same student population":
            comparison["total_students"].eq(
                len(students)
            ).all(),

        "All structural validations passed":
            comparison["validation_passed"].all(),

        "Fleet size respected":
            (
                comparison["used_buses"]
                <= comparison["available_buses"]
            ).all(),

        "Fleet capacity respected":
            (
                comparison["assigned_students"]
                <= comparison["total_capacity"]
            ).all(),

        "Complete student accounting":
            (
                comparison["assigned_students"]
                + comparison["unassigned_students"]
                == comparison["total_students"]
            ).all(),

        "Only feasible solutions ranked":
            comparison.loc[
                ~comparison["eligible_for_comparison"],
                "fuel_cost_rank"
            ].isna().all(),

        "Feasible solutions respect ride limits":
            feasible["ride_time_violations"].eq(0).all(),

        "Fuel cost calculations consistent":
            (
                (
                    comparison["estimated_fuel_liters"]
                    * config["fuel"][
                        "diesel_price_qar_per_liter"
                    ]
                    - comparison["estimated_fuel_cost_qar"]
                ).dropna().abs() < 1e-8
            ).all()
    }

    for name, passed in checks.items():

        status = "PASS" if passed else "FAIL"

        print(f"[{status}] {name}")

    output_dir = BASE_DIR / "data" / "results"

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_dir / "fleet_comparison.csv"
    )

    comparison.to_csv(
        output_path,
        index=False
    )

    print("\n===== FINAL SUMMARY =====")

    print(f"Fleet scenarios: {len(comparison)}")

    print(f"Feasible fleets: {len(feasible)}")

    print(
        f"Structural checks: "
        f"{comparison['validation_checks'].sum()}"
    )

    print(f"Final checks: {len(checks)}")

    print(f"Passed: {sum(checks.values())}")

    print(
        f"Failed: "
        f"{len(checks) - sum(checks.values())}"
    )

    print(
        f"Runtime: "
        f"{time.perf_counter() - started:.2f} seconds"
    )

    print(f"\nSaved to: {output_path}")

    if not all(checks.values()):

        raise RuntimeError(
            "Fleet comparison validation failed."
        )

    print(
        "\nMIXED FLEET COMPARISON COMPLETED"
    )


if __name__ == "__main__":
    main()