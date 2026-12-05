import time
from pathlib import Path

import pandas as pd

from src.routing.routing_data import load_config

from src.data_generation.generate_students import (
    generate_students
)

from src.data_generation.pickup_preferences import (
    ensure_pickup_preferences,
    generate_synthetic_preferences
)

from src.data_generation.shared_pickup import (
    assign_shared_pickups,
    calculate_pickup_summary
)

from src.routing.shared_routing_data import (
    build_shared_scenario
)

from src.optimisation.route_evaluator import (
    build_default_fleet
)

from src.optimisation.shared_solver import (
    solve_shared_pickups,
    validate_shared_solution
)


BASE_DIR = Path(__file__).resolve().parents[2]


def calculate_strategy_metrics(
    strategy_name,
    assigned,
    solution,
    validation,
    diesel_price
):

    pickup_summary = calculate_pickup_summary(
        assigned
    )

    feasible = (
        solution.is_feasible
        and all(validation.values())
        and solution.assigned_student_count
        == len(assigned)
    )

    metrics = {

        "strategy": strategy_name,

        "total_students": len(assigned),

        "assigned_students":
            solution.assigned_student_count,

        "unassigned_students":
            len(solution.unassigned_students),

        "consenting_students": int(
            assigned["shared_pickup_allowed"].sum()
        ),

        "shared_students":
            pickup_summary["shared_students"],

        "individual_students":
            pickup_summary["individual_students"],

        "shared_stops":
            pickup_summary["shared_stops"],

        "individual_stops":
            pickup_summary["individual_stops"],

        "total_stops":
            pickup_summary["total_stops"],

        "stops_saved":
            pickup_summary["stops_saved"],

        "stop_reduction_percent":
            pickup_summary["stop_reduction_percent"],

        "available_buses":
            solution.available_bus_count,

        "used_buses":
            solution.used_bus_count,

        "coverage_percent": (
            solution.assigned_student_count
            / len(assigned) * 100
        ),

        "distance_km": None,

        "estimated_fuel_liters": None,

        "estimated_fuel_cost_qar": None,

        "mean_ride_time_minutes": None,

        "max_ride_time_minutes": None,

        "mean_shared_walking_distance_m":
            pickup_summary[
                "mean_shared_walking_distance_m"
            ],

        "max_shared_walking_distance_m":
            pickup_summary[
                "max_shared_walking_distance_m"
            ],

        "ride_time_violations": None,

        "fleet_occupancy_percent": None,

        "computation_time_seconds":
            solution.computation_time_seconds,

        "validation_passed":
            sum(validation.values()),

        "validation_checks":
            len(validation),

        "operationally_feasible": feasible,

        "algorithm": solution.algorithm,

        "status": solution.status
    }

    if feasible:

        fuel_liters = sum(

            route.distance_km
            * route.fuel_consumption_l_per_100km
            / 100

            for route in solution.routes
        )

        ride_violations = sum(

            not journey.within_ride_time_limit

            for route in solution.routes

            for journey in route.student_journeys
        )

        metrics.update({

            "distance_km":
                solution.total_distance_km,

            "estimated_fuel_liters":
                fuel_liters,

            "estimated_fuel_cost_qar":
                fuel_liters * diesel_price,

            "mean_ride_time_minutes":
                solution.mean_student_ride_time_minutes,

            "max_ride_time_minutes":
                solution.max_student_ride_time_minutes,

            "ride_time_violations":
                ride_violations,

            "fleet_occupancy_percent":
                solution.fleet_occupancy_percent
        })

    return metrics


def add_strategy_savings(results):

    results = results.copy()

    comparisons = {

        "distance_km":
            "distance_saving_percent",

        "estimated_fuel_liters":
            "fuel_saving_percent",

        "estimated_fuel_cost_qar":
            "fuel_cost_saving_percent",

        "mean_ride_time_minutes":
            "mean_ride_improvement_percent"
    }

    for output_column in comparisons.values():

        results[output_column] = float("nan")

    baseline = results.loc[

        results["strategy"].eq(
            "Individual Pickup"
        )

        & results["operationally_feasible"]
    ]

    if baseline.empty:

        return results

    baseline = baseline.iloc[0]

    eligible = results[
        "operationally_feasible"
    ]

    for metric, output_column in comparisons.items():

        baseline_value = baseline[metric]

        if (
            pd.notna(baseline_value)
            and baseline_value > 0
        ):

            results.loc[
                eligible,
                output_column
            ] = (

                (
                    baseline_value
                    - results.loc[eligible, metric]
                )

                / baseline_value * 100
            )

    return results


def compare_pickup_strategies(
    students,
    fleet,
    config=None,
    hybrid_consent_percent=70,
    max_walking_distance_m=300,
    max_students_per_stop=5,
    search_seconds=30,
    initial_attempts=150,
    random_seed=42,
    simulate_consent=False
):

    started = time.perf_counter()

    if config is None:

        config = load_config()

    if students.empty:

        raise ValueError(
            "Student dataset cannot be empty."
        )

    if not fleet:

        raise ValueError(
            "Fleet cannot be empty."
        )

    students = ensure_pickup_preferences(
        students
    )

    diesel_price = float(
        config["fuel"][
            "diesel_price_qar_per_liter"
        ]
    )

    if diesel_price <= 0:

        raise ValueError(
            "Diesel price must be positive."
        )

    target = config["school"][
        "target_arrival_time"
    ]

    bell = config["school"][
        "bell_time"
    ]

    # Preserve actual student preferences.
    # Simulated consent is only permitted
    # for fully synthetic datasets.

    shared_students = students.copy()

    hybrid_students = students.copy()

    if simulate_consent:

        if not students["data_type"].eq(
            "Synthetic"
        ).all():

            raise ValueError(
                "Simulated consent is only allowed "
                "for synthetic student datasets."
            )

        shared_students = (
            generate_synthetic_preferences(
                students,
                consent_percent=100,
                random_seed=random_seed
            )
        )

        hybrid_students = (
            generate_synthetic_preferences(
                students,
                consent_percent=hybrid_consent_percent,
                random_seed=random_seed
            )
        )

    strategies = [

        (
            "Individual Pickup",
            "individual",
            students
        ),

        (
            "Shared Pickup",
            "shared",
            shared_students
        ),

        (
            "Hybrid Pickup",
            "hybrid",
            hybrid_students
        )
    ]

    records = []

    details = {}

    for name, mode, strategy_students in strategies:

        print("\n" + "=" * 65)

        print(f"STRATEGY: {name}")

        print("=" * 65)

        assigned = assign_shared_pickups(
            strategy_students,
            mode=mode,
            max_walking_distance_m=(
                max_walking_distance_m
            ),
            max_students_per_stop=(
                max_students_per_stop
            )
        )

        scenario = build_shared_scenario(
            assigned
        )

        solution = solve_shared_pickups(
            scenario=scenario,
            fleet=fleet,
            target_arrival_time=target,
            bell_time=bell,
            time_limit_seconds=search_seconds,
            use_warm_start=True,
            initial_attempts=initial_attempts
        )

        validation = validate_shared_solution(
            solution,
            scenario,
            fleet
        )

        metrics = calculate_strategy_metrics(
            strategy_name=name,
            assigned=assigned,
            solution=solution,
            validation=validation,
            diesel_price=diesel_price
        )

        records.append(metrics)

        details[name] = {

            "students": assigned,

            "scenario": scenario,

            "solution": solution,

            "validation": validation,

            "metrics": metrics
        }

        print("\n===== STRATEGY RESULT =====")

        print(
            f"Assigned: "
            f"{solution.assigned_student_count}"
            f"/{len(students)}"
        )

        print(
            f"Pickup stops: "
            f"{metrics['total_stops']}"
        )

        print(
            f"Shared students: "
            f"{metrics['shared_students']}"
        )

        print(
            f"Distance: "
            f"{metrics['distance_km']}"
        )

        print(
            f"Feasible: "
            f"{metrics['operationally_feasible']}"
        )

    results = pd.DataFrame(records)

    results = add_strategy_savings(
        results
    )

    print(
        f"\nComparison runtime: "
        f"{time.perf_counter() - started:.2f}s"
    )

    return results, details


def validate_comparison(
    results,
    details,
    original_students,
    fleet,
    max_walking_distance_m,
    max_students_per_stop
):

    expected_ids = set(
        original_students["student_id"]
    )

    expected_strategies = {

        "Individual Pickup",

        "Shared Pickup",

        "Hybrid Pickup"
    }

    checks = {

        "Three strategies evaluated":
            len(results) == 3,

        "Correct strategy names":
            set(results["strategy"])
            == expected_strategies,

        "Same student count":
            results["total_students"]
            .eq(len(original_students)).all(),

        "Same available fleet":
            results["available_buses"]
            .eq(len(fleet)).all(),

        "Individual pickup has no shared students":
            results.loc[
                results["strategy"].eq(
                    "Individual Pickup"
                ),
                "shared_students"
            ].eq(0).all(),

        "Individual pickup has one stop per student":
            results.loc[
                results["strategy"].eq(
                    "Individual Pickup"
                ),
                "total_stops"
            ].eq(len(original_students)).all(),

        "Pickup stops do not exceed student count":
            (
                results["total_stops"]
                <= results["total_students"]
            ).all(),

        "Correct student accounting":
            (
                results["shared_students"]
                + results["individual_students"]
                == results["total_students"]
            ).all(),

        "Correct stop accounting":
            (
                results["shared_stops"]
                + results["individual_stops"]
                == results["total_stops"]
            ).all(),

        "Correct stop savings":
            (
                results["total_students"]
                - results["total_stops"]
                == results["stops_saved"]
            ).all(),

        "All structural solver checks passed":
            all(
                all(item["validation"].values())
                for item in details.values()
            )
    }

    for name, item in details.items():

        assigned = item["students"]

        shared = assigned.loc[
            assigned["assigned_pickup_type"]
            .eq("Shared")
        ]

        checks.update({

            f"{name}: Same student identities":

                set(assigned["student_id"])
                == expected_ids,

            f"{name}: No duplicate students":

                assigned["student_id"].is_unique,

            f"{name}: Consent respected":

                shared["shared_pickup_allowed"]
                .eq(True).all(),

            f"{name}: Walking limits respected":

                shared["walking_distance_m"]
                .le(max_walking_distance_m)
                .all(),

            f"{name}: Group size respected":

                shared.groupby(
                    "pickup_location_id"
                ).size().le(
                    max_students_per_stop
                ).all(),

            f"{name}: All students assigned":

                item["solution"]
                .assigned_student_count
                == len(original_students),

            f"{name}: Operationally feasible":

                item["solution"].is_feasible,

            f"{name}: Bus capacity respected":

                all(
                    route.total_demand
                    <= route.bus_capacity

                    for route
                    in item["solution"].routes
                ),

            f"{name}: Individual ride limits respected":

                all(
                    journey.within_ride_time_limit

                    for route
                    in item["solution"].routes

                    for journey
                    in route.student_journeys
                )
        })

    return checks


def main():

    print("=" * 65)

    print("PICKUP STRATEGY COMPARISON")

    print("=" * 65)

    config = load_config()

    students = generate_students(
        student_count=80,
        random_seed=42
    )

    fleet = build_default_fleet(
        config
    )

    results, details = (
        compare_pickup_strategies(
            students=students,
            fleet=fleet,
            config=config,
            hybrid_consent_percent=70,
            max_walking_distance_m=300,
            max_students_per_stop=5,
            search_seconds=30,
            initial_attempts=150,
            random_seed=42,
            simulate_consent=True
        )
    )

    display_columns = [

        "strategy",

        "consenting_students",

        "shared_students",

        "total_stops",

        "stops_saved",

        "used_buses",

        "assigned_students",

        "distance_km",

        "estimated_fuel_liters",

        "estimated_fuel_cost_qar",

        "mean_ride_time_minutes",

        "max_ride_time_minutes",

        "operationally_feasible"
    ]

    print("\n===== FINAL STRATEGY COMPARISON =====")

    print(
        results[display_columns]
        .round(2)
        .to_string(index=False)
    )

    savings_columns = [

        "strategy",

        "stop_reduction_percent",

        "distance_saving_percent",

        "fuel_saving_percent",

        "fuel_cost_saving_percent",

        "mean_ride_improvement_percent"
    ]

    print("\n===== SAVINGS VS INDIVIDUAL PICKUP =====")

    print(
        results[savings_columns]
        .round(2)
        .to_string(index=False)
    )

    checks = validate_comparison(
        results=results,
        details=details,
        original_students=students,
        fleet=fleet,
        max_walking_distance_m=300,
        max_students_per_stop=5
    )

    print("\n===== VALIDATION =====")

    for name, passed in checks.items():

        status = "PASS" if passed else "FAIL"

        print(f"[{status}] {name}")

    passed_count = sum(
        bool(value)
        for value in checks.values()
    )

    print(
        f"\nValidation: "
        f"{passed_count}/{len(checks)}"
    )

    output_dir = (
        BASE_DIR / "data" / "results"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_dir
        / "pickup_strategy_comparison.csv"
    )

    results.to_csv(
        output_path,
        index=False
    )

    for name, item in details.items():

        prefix = name.lower().replace(
            " ", "_"
        )

        item["students"].to_csv(
            output_dir
            / f"{prefix}_assignments.csv",
            index=False
        )

    print(f"\nSaved to: {output_path}")

    if all(checks.values()):

        print(
            "\nPICKUP STRATEGY COMPARISON COMPLETED"
        )

    else:

        print(
            "\nCOMPARISON COMPLETED WITH "
            "VALIDATION WARNINGS"
        )


if __name__ == "__main__":
    main()