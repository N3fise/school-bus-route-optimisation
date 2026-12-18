import numpy as np
import pandas as pd

from src.analytics.disruption_scenarios import (
    build_scenarios,
    validate_scenarios,
)

from src.data_generation.generate_students import (
    generate_students,
)

from src.optimisation.ortools_solver import (
    solve_ortools,
)

from src.optimisation.route_evaluator import (
    build_default_fleet,
    evaluate_route,
    clock_to_seconds,
)

from src.optimisation.finalize_baseline import (
    validate_solution,
)

from src.routing.routing_data import (
    load_config,
    load_default_students,
)

from src.routing.matrix_cache import (
    get_scenario_matrices,
)


# ============================================================
# 1. SYNTHETIC DEMAND EXPANSION
# ============================================================

def expand_students(students, target_count, config):

    if target_count < len(students):
        raise ValueError(
            "Demand reduction is not supported."
        )

    if target_count == len(students):
        return students.copy()

    if not students["data_type"].eq("Synthetic").all():
        raise ValueError(
            "Demand expansion requires synthetic students."
        )

    settings = config["students"]

    if target_count > settings["max_count"]:
        raise ValueError(
            "Requested student count exceeds supported range."
        )

    additional_count = target_count - len(students)

    pool = generate_students(
        student_count=settings["max_count"],
        random_seed=settings["random_seed"] + 1,
    )

    pool = pool.loc[
        ~pool["pickup_node_id"].isin(
            students["pickup_node_id"]
        )
        & ~pool["candidate_id"].isin(
            students["candidate_id"]
        )
    ].copy()

    if len(pool) < additional_count:
        raise ValueError(
            "Insufficient unused synthetic pickup locations."
        )

    additional = pool.head(additional_count).copy()

    additional["student_id"] = [
        f"EXTRA-STUDENT-{i + 1:04d}"
        for i in range(additional_count)
    ]

    expanded = pd.concat(
        [students, additional],
        ignore_index=True,
    )

    if len(expanded) != target_count:
        raise ValueError("Incorrect expanded demand.")

    for column in [
        "student_id",
        "candidate_id",
        "pickup_node_id",
    ]:
        if not expanded[column].is_unique:
            raise ValueError(f"Duplicate {column}.")

    return expanded


# ============================================================
# 2. TRAFFIC DISRUPTION
# ============================================================

def apply_traffic_delay(scenario, multiplier):

    if not np.isfinite(multiplier) or multiplier < 1:
        raise ValueError("Invalid traffic multiplier.")

    disrupted = dict(scenario)

    disrupted["travel_time_matrix_seconds"] = (
        np.asarray(
            scenario["travel_time_matrix_seconds"],
            dtype=float,
        ) * multiplier
    )

    return disrupted


# ============================================================
# 3. FLEET DISRUPTION
# ============================================================

def select_available_fleet(
    fleet,
    baseline_solution,
    unavailable_buses,
):

    if not 0 <= unavailable_buses <= len(fleet):
        raise ValueError("Invalid unavailable bus count.")

    route_loads = {
        route.bus_id: route.student_count
        for route in baseline_solution.routes
    }

    # Conservative stress scenario:
    # remove the most heavily loaded buses first.

    ranked = sorted(
        fleet,
        key=lambda bus: (
            -route_loads.get(bus.bus_id, 0),
            bus.bus_id,
        ),
    )

    removed_ids = {
        bus.bus_id
        for bus in ranked[:unavailable_buses]
    }

    available = [
        bus
        for bus in fleet
        if bus.bus_id not in removed_ids
    ]

    return available, sorted(removed_ids)


# ============================================================
# 4. EXISTING PLAN WITHOUT REPLANNING
# ============================================================

def evaluate_existing_plan(
    baseline_solution,
    scenario,
    fleet,
    target,
    bell,
):

    available = {
        bus.bus_id: bus
        for bus in fleet
    }

    location_index = {
        str(location_id): i
        for i, location_id in enumerate(
            scenario["locations"]["location_id"]
        )
    }

    routes = []
    arrivals = []

    for original in baseline_solution.routes:

        if original.bus_id not in available:
            continue

        stops = [
            location_index[location_id]
            for location_id in original.location_sequence
        ]

        route = evaluate_route(
            stop_sequence=stops,
            bus=available[original.bus_id],
            scenario=scenario,
            target_arrival_time=target,
            bell_time=bell,
            route_id=original.route_id,
        )

        # Preserve the original departure schedule.
        # Only additional travel time delays arrival.

        extra_seconds = (
            route.operation_time_minutes
            - original.operation_time_minutes
        ) * 60

        arrival = (
            clock_to_seconds(target)
            + extra_seconds
        )

        routes.append(route)
        arrivals.append(arrival)

    return routes, arrivals


# ============================================================
# 5. PERFORMANCE METRICS
# ============================================================

def calculate_metrics(
    routes,
    arrivals,
    student_count,
    fleet,
    target,
    bell,
    diesel_price,
    status,
):

    target_seconds = clock_to_seconds(target)
    bell_seconds = clock_to_seconds(bell)

    journeys = [
        journey
        for route in routes
        for journey in route.student_journeys
    ]

    assigned = len(journeys)

    if len({j.student_id for j in journeys}) != assigned:
        raise ValueError("Duplicate student assignment.")

    if assigned > student_count:
        raise ValueError("Assignment exceeds student count.")

    late_target = sum(
        route.student_count
        for route, arrival in zip(routes, arrivals)
        if arrival > target_seconds + 1e-6
    )

    late_bell = sum(
        route.student_count
        for route, arrival in zip(routes, arrivals)
        if arrival >= bell_seconds - 1e-6
    )

    ride_violations = sum(
        not journey.within_ride_time_limit
        for journey in journeys
    )

    service_compliant = sum(
        journey.within_ride_time_limit
        for route, arrival in zip(routes, arrivals)
        if arrival < bell_seconds - 1e-6
        and route.is_feasible
        for journey in route.student_journeys
    )

    distance = sum(
        route.distance_km
        for route in routes
    )

    fuel = sum(
        route.distance_km
        * route.fuel_consumption_l_per_100km
        / 100
        for route in routes
    )

    ride_times = [
        j.ride_time_minutes
        for j in journeys
    ]

    return {
        "status": status,
        "total_students": student_count,
        "available_buses": len(fleet),
        "used_buses": len(routes),
        "total_capacity": sum(
            bus.capacity for bus in fleet
        ),
        "assigned_students": assigned,
        "unassigned_students": student_count - assigned,
        "coverage_pct": assigned / student_count * 100,
        "late_target_students": late_target,
        "late_bell_students": late_bell,
        "ride_time_violations": ride_violations,
        "service_compliant_students": service_compliant,
        "service_compliance_pct": (
            service_compliant / student_count * 100
        ),
        "distance_km": distance,
        "estimated_fuel_liters": fuel,
        "estimated_fuel_cost_qar": fuel * diesel_price,
        "mean_ride_time_minutes": (
            float(np.mean(ride_times))
            if ride_times else None
        ),
        "max_ride_time_minutes": (
            float(max(ride_times))
            if ride_times else None
        ),
        "max_arrival_delay_minutes": (
            max(
                0.0,
                (max(arrivals) - target_seconds) / 60,
            )
            if arrivals else None
        ),
        "operationally_feasible": (
            assigned == student_count
            and ride_violations == 0
            and late_bell == 0
            and all(route.is_feasible for route in routes)
        ),
    }


# ============================================================
# 6. VALIDATED OPTIMISATION
# ============================================================

def optimise(
    scenario,
    fleet,
    target,
    bell,
    search_seconds,
):

    if not fleet:
        return None

    solution = solve_ortools(
        scenario=scenario,
        fleet=fleet,
        target_arrival_time=target,
        bell_time=bell,
        time_limit_seconds=search_seconds,
        use_warm_start=True,
        initial_attempts=100,
    )

    if solution.is_feasible:

        checks = validate_solution(
            solution,
            scenario,
            fleet,
        )

        failed = [
            name
            for name, passed in checks.items()
            if not passed
        ]

        if failed:
            raise RuntimeError(
                f"Solution validation failed: {failed}"
            )

    return solution


# ============================================================
# 7. RELIABILITY EXPERIMENT
# ============================================================

def run_reliability_analysis(search_seconds=15):

    config = load_config()

    students = load_default_students()

    if not students["data_type"].eq("Synthetic").all():
        raise ValueError("Synthetic scenario required.")

    fleet = build_default_fleet(config)

    target = config["school"]["target_arrival_time"]

    bell = config["school"]["bell_time"]

    diesel_price = config["fuel"][
        "diesel_price_qar_per_liter"
    ]

    baseline_scenario = get_scenario_matrices(students)

    scenarios = build_scenarios()
    validate_scenarios(scenarios)

    print("\n===== BASELINE OPTIMISATION =====")

    baseline = optimise(
        baseline_scenario,
        fleet,
        target,
        bell,
        search_seconds,
    )

    if (
        baseline is None
        or not baseline.is_feasible
        or baseline.assigned_student_count != len(students)
    ):
        raise RuntimeError(
            "No complete feasible baseline solution found."
        )

    results = []

    for item in scenarios:

        params = item.resolve(
            len(students),
            len(fleet),
        )

        print(
            f"\n===== {params['scenario_id']} =====",
            flush=True,
        )

        scenario_students = expand_students(
            students,
            params["student_count"],
            config,
        )

        scenario = get_scenario_matrices(
            scenario_students
        )

        scenario = apply_traffic_delay(
            scenario,
            params["travel_time_multiplier"],
        )

        available_fleet, removed = select_available_fleet(
            fleet,
            baseline,
            params["unavailable_buses"],
        )

        common = {
            **params,
            "unavailable_bus_ids": ", ".join(removed),
            "synthetic_only": True,
            "live_traffic_included": False,
        }

        # ----------------------------------------
        # Existing route plan
        # ----------------------------------------

        routes, arrivals = evaluate_existing_plan(
            baseline,
            scenario,
            available_fleet,
            target,
            bell,
        )

        fixed = calculate_metrics(
            routes,
            arrivals,
            len(scenario_students),
            available_fleet,
            target,
            bell,
            diesel_price,
            status="Existing Plan Evaluated",
        )

        results.append({
            **common,
            "strategy": "Without Replanning",
            **fixed,
        })

        # ----------------------------------------
        # Recovery optimisation
        # ----------------------------------------

        if params["scenario_id"] == "baseline":

            recovery = baseline

        else:

            recovery = optimise(
                scenario,
                available_fleet,
                target,
                bell,
                search_seconds,
            )

        if (
            recovery is not None
            and recovery.is_feasible
            and recovery.assigned_student_count
            == len(scenario_students)
        ):

            recovered = calculate_metrics(
                recovery.routes,
                [
                    clock_to_seconds(target)
                    for _ in recovery.routes
                ],
                len(scenario_students),
                available_fleet,
                target,
                bell,
                diesel_price,
                recovery.status,
            )

        else:

            # The existing solver requires complete coverage.
            # Missing solution does not mean zero achievable
            # student coverage in a real operation.

            recovered = {
                key: None
                for key in fixed
            }

            recovered.update({
                "status": (
                    recovery.status
                    if recovery is not None
                    else "No Available Buses"
                ),
                "total_students": len(scenario_students),
                "available_buses": len(available_fleet),
                "total_capacity": sum(
                    bus.capacity
                    for bus in available_fleet
                ),
                "operationally_feasible": False,
            })

        results.append({
            **common,
            "strategy": "With Replanning",
            **recovered,
        })

    df = pd.DataFrame(results)

    if len(df) != len(scenarios) * 2:
        raise RuntimeError("Incomplete experiment results.")

    if df.duplicated(
        ["scenario_id", "strategy"]
    ).any():
        raise RuntimeError("Duplicate experiment result.")

    return df


# ============================================================
# 8. SMOKE TEST
# ============================================================

def main():

    results = run_reliability_analysis(
        search_seconds=15
    )

    columns = [
        "scenario_id",
        "strategy",
        "total_students",
        "assigned_students",
        "coverage_pct",
        "late_bell_students",
        "ride_time_violations",
        "operationally_feasible",
    ]

    print("\n===== RELIABILITY ANALYSIS =====")

    print(
        results[columns]
        .round(2)
        .to_string(index=False)
    )

    print("\nScenarios:", results["scenario_id"].nunique())

    print("Strategy evaluations:", len(results))

    print("RELIABILITY ANALYSIS: SUCCESS")


if __name__ == "__main__":
    main()