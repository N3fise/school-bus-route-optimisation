
import json
import math
from pathlib import Path

import pandas as pd

from src.routing.routing_data import load_config


BASE_DIR = Path(__file__).resolve().parents[2]

RESULTS_DIR = BASE_DIR / "data" / "results"

PROCESSED_DIR = BASE_DIR / "data" / "processed"


def to_dictionary(value):

    if isinstance(value, dict):
        return value

    return value.to_dict()


def calculate_route_fuel_cost(
    route,
    diesel_price_qar_per_liter=2.05,
):

    route = to_dictionary(route)

    distance = float(
        route["distance_km"]
    )

    consumption = float(
        route["fuel_consumption_l_per_100km"]
    )

    price = float(
        diesel_price_qar_per_liter
    )

    if not all(
        math.isfinite(value)
        for value in [
            distance,
            consumption,
            price,
        ]
    ):
        raise ValueError(
            "Fuel calculation inputs must be finite."
        )

    if distance < 0:
        raise ValueError(
            "Distance cannot be negative."
        )

    if consumption <= 0:
        raise ValueError(
            "Fuel consumption must be positive."
        )

    if price < 0:
        raise ValueError(
            "Fuel price cannot be negative."
        )

    fuel_liters = (
        distance * consumption / 100
    )

    fuel_cost_qar = (
        fuel_liters * price
    )

    student_count = int(
        route["student_count"]
    )

    return {

        "route_id": route["route_id"],

        "bus_id": route["bus_id"],

        "bus_type": route["bus_type"],

        "bus_capacity": route["bus_capacity"],

        "student_count": student_count,

        "distance_km": distance,

        "fuel_consumption_l_per_100km":
            consumption,

        "diesel_price_qar_per_liter":
            price,

        "estimated_fuel_liters":
            fuel_liters,

        "estimated_fuel_cost_qar":
            fuel_cost_qar,

        "fuel_cost_per_student_qar": (
            fuel_cost_qar / student_count
            if student_count > 0
            else None
        ),

        "fuel_cost_per_km_qar": (
            fuel_cost_qar / distance
            if distance > 0
            else None
        ),

        "route_feasible":
            route["is_feasible"],
    }


def calculate_solution_fuel_cost(
    solution,
    diesel_price_qar_per_liter=2.05,
):

    solution = to_dictionary(solution)

    route_records = [

        calculate_route_fuel_cost(
            route,
            diesel_price_qar_per_liter,
        )

        for route in solution["routes"]
    ]

    total_fuel = sum(
        record["estimated_fuel_liters"]
        for record in route_records
    )

    total_cost = sum(
        record["estimated_fuel_cost_qar"]
        for record in route_records
    )

    total_distance = sum(
        record["distance_km"]
        for record in route_records
    )

    assigned_students = int(
        solution["assigned_student_count"]
    )

    student_count = int(
        solution["student_count"]
    )

    complete_coverage = (
        assigned_students == student_count
        and not solution["unassigned_students"]
    )

    student_ids = sorted(

        str(journey["student_id"])

        for route in solution["routes"]

        for journey in route[
            "student_journeys"
        ]
    )

    summary = {

        "algorithm":
            solution["algorithm"],

        "student_count":
            student_count,

        "assigned_students":
            assigned_students,

        "assigned_student_ids":
            student_ids,

        "used_buses":
            solution["used_bus_count"],

        "total_distance_km":
            total_distance,

        "estimated_fuel_liters":
            total_fuel,

        "estimated_fuel_cost_qar":
            total_cost,

        "fuel_cost_per_student_qar": (
            total_cost / assigned_students
            if assigned_students > 0
            else None
        ),

        "fuel_cost_per_km_qar": (
            total_cost / total_distance
            if total_distance > 0
            else None
        ),

        "mean_ride_time_minutes":
            solution[
                "mean_student_ride_time_minutes"
            ],

        "max_ride_time_minutes":
            solution[
                "max_student_ride_time_minutes"
            ],

        "complete_coverage":
            complete_coverage,

        "operationally_feasible":
            solution["is_feasible"],

        "diesel_price_qar_per_liter":
            diesel_price_qar_per_liter,

        "cost_scope":
            "Estimated morning pickup fuel cost",

        "idling_included":
            False,

        "driver_cost_included":
            False,

        "maintenance_included":
            False,
    }

    return {

        "summary": summary,

        "routes": route_records,
    }


def calculate_savings(
    baseline,
    optimised,
):

    baseline = baseline["summary"]

    optimised = optimised["summary"]

    comparable = (

        baseline["complete_coverage"]

        and optimised["complete_coverage"]

        and baseline["student_count"]
        == optimised["student_count"]

        and baseline["assigned_student_ids"]
        == optimised["assigned_student_ids"]

        and baseline[
            "diesel_price_qar_per_liter"
        ]
        == optimised[
            "diesel_price_qar_per_liter"
        ]
    )

    result = {

        "baseline_algorithm":
            baseline["algorithm"],

        "optimised_algorithm":
            optimised["algorithm"],

        "comparable_student_coverage":
            comparable,

        "baseline_operationally_feasible":
            baseline["operationally_feasible"],

        "optimised_operationally_feasible":
            optimised["operationally_feasible"],

        "both_operationally_feasible": (
            baseline["operationally_feasible"]
            and optimised["operationally_feasible"]
        ),
    }

    if not comparable:

        result["comparison_status"] = (
            "Not comparable"
        )

        result["comparison_note"] = (
            "Student coverage, student identities "
            "or fuel price differ."
        )

        return result

    if not result["both_operationally_feasible"]:

        result["comparison_status"] = (
            "Descriptive comparison"
        )

        result["comparison_note"] = (
            "Both solutions cover the same students, "
            "but at least one violates operational "
            "constraints. Savings are descriptive, "
            "not a like-for-like feasible comparison."
        )

    else:

        result["comparison_status"] = (
            "Feasible solution comparison"
        )

        result["comparison_note"] = (
            "Both solutions cover the same students "
            "and satisfy modelled operational constraints. "
            "Assumes identical scenario inputs."
        )

    metrics = {

        "distance":
            "total_distance_km",

        "fuel":
            "estimated_fuel_liters",

        "cost":
            "estimated_fuel_cost_qar",

        "mean_ride_time":
            "mean_ride_time_minutes",

        "max_ride_time":
            "max_ride_time_minutes",
    }

    for name, key in metrics.items():

        before = float(
            baseline[key]
        )

        after = float(
            optimised[key]
        )

        saving = before - after

        result[
            f"{name}_saving"
        ] = saving

        result[
            f"{name}_saving_percent"
        ] = (
            saving / before * 100
            if before > 0
            else None
        )

    return result


def project_fuel_cost(
    daily_fuel_cost_qar,
    operating_days=180,
):

    if (
        not math.isfinite(daily_fuel_cost_qar)
        or daily_fuel_cost_qar < 0
    ):
        raise ValueError(
            "Invalid daily fuel cost."
        )

    if (
        int(operating_days) != operating_days
        or operating_days <= 0
    ):
        raise ValueError(
            "Operating days must be a positive integer."
        )

    return {

        "operating_days":
            int(operating_days),

        "daily_morning_fuel_cost_qar":
            daily_fuel_cost_qar,

        "projected_morning_fuel_cost_qar":
            daily_fuel_cost_qar * operating_days,
    }


def load_solution(prefix):

    path = (
        RESULTS_DIR
        / f"{prefix}_solution.json"
    )

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(file)


def validate_fuel_calculation(
    solution,
    analysis,
    price,
):

    summary = analysis["summary"]

    routes = analysis["routes"]

    expected_fuel = sum(

        route["distance_km"]

        * route[
            "fuel_consumption_l_per_100km"
        ] / 100

        for route in solution["routes"]
    )

    checks = {

        "Correct number of routes":
            len(routes)
            == len(solution["routes"]),

        "Correct total distance":
            math.isclose(
                summary["total_distance_km"],
                solution["total_distance_km"],
                rel_tol=1e-9,
                abs_tol=1e-9,
            ),

        "Correct fuel consumption":
            math.isclose(
                summary["estimated_fuel_liters"],
                expected_fuel,
                rel_tol=1e-9,
                abs_tol=1e-9,
            ),

        "Correct total fuel cost":
            math.isclose(
                summary["estimated_fuel_cost_qar"],
                expected_fuel * price,
                rel_tol=1e-9,
                abs_tol=1e-9,
            ),

        "Non-negative fuel consumption":
            all(
                route["estimated_fuel_liters"] >= 0
                for route in routes
            ),

        "Non-negative fuel costs":
            all(
                route["estimated_fuel_cost_qar"] >= 0
                for route in routes
            ),

        "Correct student count":
            sum(
                route["student_count"]
                for route in routes
            )
            == solution["assigned_student_count"],

        "Correct feasibility status":
            summary["operationally_feasible"]
            == solution["is_feasible"],
    }

    return checks


def main():

    print("=" * 70)
    print("FUEL AND COST ANALYSIS")
    print("=" * 70)

    config = load_config()

    price = config["fuel"][
        "diesel_price_qar_per_liter"
    ]

    print(
        "Diesel price:",
        f"{price:.2f} QAR/L",
    )

    prefixes = [

        "basic_baseline",

        "baseline",

        "initial",

        "optimised",
    ]

    analyses = {}

    summary_records = []

    route_records = []

    total_checks = 0

    passed_checks = 0

    print("\n===== ALGORITHM FUEL COSTS =====")

    for prefix in prefixes:

        solution = load_solution(prefix)

        analysis = calculate_solution_fuel_cost(
            solution,
            price,
        )

        analyses[prefix] = analysis

        summary = analysis["summary"]

        summary_records.append(summary)

        for route in analysis["routes"]:

            route_records.append({

                "algorithm":
                    summary["algorithm"],

                **route,
            })

        checks = validate_fuel_calculation(
            solution,
            analysis,
            price,
        )

        total_checks += len(checks)

        passed_checks += sum(
            checks.values()
        )

        print("\n" + "-" * 55)

        print(
            "Algorithm:",
            summary["algorithm"],
        )

        print(
            "Students:",
            summary["assigned_students"],
            "/",
            summary["student_count"],
        )

        print(
            "Distance:",
            f"{summary['total_distance_km']:.3f} km",
        )

        print(
            "Fuel:",
            f"{summary['estimated_fuel_liters']:.3f} L",
        )

        print(
            "Estimated fuel cost:",
            f"{summary['estimated_fuel_cost_qar']:.2f} QAR",
        )

        print(
            "Operationally feasible:",
            summary["operationally_feasible"],
        )

        print(
            "Validation:",
            f"{sum(checks.values())}/{len(checks)}",
        )

    print("\n===== OPTIMISED ROUTE COSTS =====")

    for route in analyses[
        "optimised"
    ]["routes"]:

        print(
            f"{route['bus_id']} | "
            f"{route['student_count']} students | "
            f"{route['distance_km']:.3f} km | "
            f"{route['estimated_fuel_liters']:.3f} L | "
            f"{route['estimated_fuel_cost_qar']:.2f} QAR"
        )

    print("\n===== SAVINGS COMPARISON =====")

    comparisons = []

    for prefix in [
        "basic_baseline",
        "baseline",
        "initial",
    ]:

        comparison = calculate_savings(
            analyses[prefix],
            analyses["optimised"],
        )

        comparisons.append(comparison)

        print("\n" + "-" * 55)

        print(
            "Baseline:",
            comparison["baseline_algorithm"],
        )

        print(
            "Status:",
            comparison["comparison_status"],
        )

        if not comparison[
            "comparable_student_coverage"
        ]:

            print(
                comparison["comparison_note"]
            )

            continue

        print(
            "Distance saving:",
            f"{comparison['distance_saving']:.3f} km",
        )

        print(
            "Fuel saving:",
            f"{comparison['fuel_saving']:.3f} L",
        )

        print(
            "Cost saving:",
            f"{comparison['cost_saving']:.2f} QAR",
        )

        print(
            "Cost saving percentage:",
            f"{comparison['cost_saving_percent']:.2f}%",
        )

        print(
            comparison["comparison_note"]
        )

    print("\n===== ANNUAL COST PROJECTION =====")

    operating_days = 180

    projection_records = []

    for prefix in [
        "basic_baseline",
        "initial",
        "optimised",
    ]:

        summary = analyses[prefix]["summary"]

        projection = project_fuel_cost(
            summary["estimated_fuel_cost_qar"],
            operating_days,
        )

        projection["algorithm"] = (
            summary["algorithm"]
        )

        projection[
            "operationally_feasible"
        ] = summary[
            "operationally_feasible"
        ]

        projection_records.append(projection)

        print(
            f"{summary['algorithm']} | "
            f"{projection['projected_morning_fuel_cost_qar']:.2f} QAR"
        )

    print(
        "Projection assumes 180 identical "
        "morning pickup operations."
    )

    comparison_checks = {

        "Basic baseline coverage comparable":
            comparisons[0][
                "comparable_student_coverage"
            ],

        "Basic baseline correctly flagged":
            not comparisons[0][
                "both_operationally_feasible"
            ],

        "Partial baseline comparison blocked":
            not comparisons[1][
                "comparable_student_coverage"
            ],

        "Initial solution coverage comparable":
            comparisons[2][
                "comparable_student_coverage"
            ],

        "Feasible comparison available":
            comparisons[2][
                "both_operationally_feasible"
            ],

        "Optimised cost not above initial cost":
            analyses["optimised"]["summary"][
                "estimated_fuel_cost_qar"
            ]
            <= analyses["initial"]["summary"][
                "estimated_fuel_cost_qar"
            ] + 1e-9,

        "Annual projection consistent":
            all(
                math.isclose(
                    record[
                        "projected_morning_fuel_cost_qar"
                    ],
                    record[
                        "daily_morning_fuel_cost_qar"
                    ] * operating_days,
                )
                for record in projection_records
            ),
    }

    print("\n===== COMPARISON VALIDATION =====")

    for name, passed in comparison_checks.items():

        print(
            f"[{'PASS' if passed else 'FAIL'}] "
            f"{name}"
        )

    total_checks += len(
        comparison_checks
    )

    passed_checks += sum(
        comparison_checks.values()
    )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_path = (
        RESULTS_DIR
        / "fuel_cost_comparison.csv"
    )

    routes_path = (
        RESULTS_DIR
        / "fuel_cost_by_route.csv"
    )

    savings_path = (
        RESULTS_DIR
        / "fuel_cost_savings.csv"
    )

    projections_path = (
        RESULTS_DIR
        / "annual_fuel_cost_projection.csv"
    )

    report_path = (
        PROCESSED_DIR
        / "fuel_cost_summary.json"
    )

    pd.DataFrame(
        summary_records
    ).drop(
        columns=["assigned_student_ids"]
    ).to_csv(
        summary_path,
        index=False,
    )

    pd.DataFrame(
        route_records
    ).to_csv(
        routes_path,
        index=False,
    )

    pd.DataFrame(
        comparisons
    ).to_csv(
        savings_path,
        index=False,
    )

    pd.DataFrame(
        projection_records
    ).to_csv(
        projections_path,
        index=False,
    )

    report = {

        "status": (
            "Ready"
            if total_checks == passed_checks
            else "Validation Failed"
        ),

        "diesel_price_qar_per_liter":
            price,

        "currency":
            "QAR",

        "analyses":
            summary_records,

        "comparisons":
            comparisons,

        "annual_projections":
            projection_records,

        "total_checks":
            total_checks,

        "passed_checks":
            passed_checks,

        "failed_checks":
            total_checks - passed_checks,

        "all_checks_passed":
            total_checks == passed_checks,

        "assumptions": [

            "Distance-based diesel consumption.",

            "Vehicle consumption rates are "
            "illustrative modelling assumptions.",

            "Morning pickup operation only.",

            "No separate idling or AC fuel model.",

            "No driver, maintenance or capital costs.",

            "Annual projection uses 180 identical "
            "morning operations.",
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
            allow_nan=False,
        )

    print("\n===== FINAL SUMMARY =====")

    print("Total checks:", total_checks)

    print("Passed checks:", passed_checks)

    print(
        "Failed checks:",
        total_checks - passed_checks,
    )

    print("\n===== SAVED FILES =====")

    for path in [

        summary_path,

        routes_path,

        savings_path,

        projections_path,

        report_path,
    ]:

        print(path)

    if total_checks != passed_checks:

        raise RuntimeError(
            "Fuel cost validation failed."
        )

    print(
        "\nFuel and cost analysis "
        "completed successfully."
    )


if __name__ == "__main__":

    main()
