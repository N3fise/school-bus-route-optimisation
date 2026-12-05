
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.optimisation.route_models import (
    RoutingSolution,
)

from src.optimisation.route_evaluator import (
    build_default_fleet,
    evaluate_route,
)

from src.routing.routing_data import (
    load_config,
    load_default_students,
)

from src.routing.matrix_cache import (
    get_scenario_matrices,
)


BASE_DIR = Path(__file__).resolve().parents[2]

RESULTS_DIR = BASE_DIR / "data" / "results"


def build_routing_solution(
    algorithm,
    routes,
    fleet,
    scenario,
    computation_time_seconds,
):

    locations = scenario["locations"]

    expected_students = set(
        locations.loc[
            locations["location_type"] == "pickup",
            "student_id",
        ].astype(str)
    )

    journeys = [
        journey
        for route in routes
        for journey in route.student_journeys
    ]

    assigned_ids = [
        journey.student_id
        for journey in journeys
    ]

    assigned_students = set(assigned_ids)

    unassigned = sorted(
        expected_students - assigned_students
    )

    unexpected = sorted(
        assigned_students - expected_students
    )

    violations = []

    if unassigned:
        violations.append(
            f"{len(unassigned)} students remain unassigned."
        )

    if unexpected:
        violations.append(
            "Unexpected students found in routes."
        )

    if len(assigned_ids) != len(assigned_students):
        violations.append(
            "Duplicate student assignments detected."
        )

    used_bus_ids = [
        route.bus_id
        for route in routes
    ]

    available_bus_ids = {
        bus.bus_id
        for bus in fleet
    }

    if len(used_bus_ids) != len(set(used_bus_ids)):
        violations.append(
            "A bus is assigned to multiple routes."
        )

    if not set(used_bus_ids).issubset(
        available_bus_ids
    ):
        violations.append(
            "Unknown bus assigned to a route."
        )

    if len(routes) > len(fleet):
        violations.append(
            "Available fleet size exceeded."
        )

    for route in routes:

        if not route.is_feasible:

            violations.extend(
                f"{route.route_id}: {message}"
                for message in route.violations
            )

            if not route.violations:
                violations.append(
                    f"{route.route_id} is infeasible."
                )

    ride_times = [
        journey.ride_time_minutes
        for journey in journeys
    ]

    used_capacity = sum(
        route.bus_capacity
        for route in routes
    )

    total_demand = sum(
        route.total_demand
        for route in routes
    )

    occupancy = (
        total_demand / used_capacity * 100
        if used_capacity > 0
        else 0.0
    )

    feasible = not violations

    return RoutingSolution(

        algorithm=algorithm,

        status=(
            "Feasible"
            if feasible
            else "No Feasible Solution Found"
        ),

        student_count=len(expected_students),

        assigned_student_count=len(
            assigned_students & expected_students
        ),

        available_bus_count=len(fleet),

        used_bus_count=len(routes),

        total_distance_km=sum(
            route.distance_km
            for route in routes
        ),

        total_driving_time_minutes=sum(
            route.driving_time_minutes
            for route in routes
        ),

        total_operation_time_minutes=sum(
            route.operation_time_minutes
            for route in routes
        ),

        mean_student_ride_time_minutes=(
            float(np.mean(ride_times))
            if ride_times
            else 0.0
        ),

        max_student_ride_time_minutes=(
            float(max(ride_times))
            if ride_times
            else 0.0
        ),

        fleet_occupancy_percent=occupancy,

        computation_time_seconds=(
            computation_time_seconds
        ),

        is_feasible=feasible,

        routes=routes,

        unassigned_students=unassigned,

        violations=violations,
    )


def solve_nearest_neighbour(
    scenario,
    fleet,
    target_arrival_time="06:50",
    bell_time="07:00",
):

    start_time = time.perf_counter()

    locations = scenario["locations"]

    distance_matrix = scenario[
        "distance_matrix_m"
    ]

    location_count = len(locations)

    depot_index = 0

    school_index = location_count - 1

    if locations.iloc[depot_index][
        "location_type"
    ] != "depot":
        raise ValueError(
            "First location must be the depot."
        )

    if locations.iloc[school_index][
        "location_type"
    ] != "school":
        raise ValueError(
            "Last location must be the school."
        )

    if distance_matrix.shape != (
        location_count,
        location_count,
    ):
        raise ValueError(
            "Invalid distance matrix dimensions."
        )

    if not fleet:
        raise ValueError(
            "At least one bus is required."
        )

    if len({bus.bus_id for bus in fleet}) != len(fleet):
        raise ValueError(
            "Bus IDs must be unique."
        )

    unassigned = {
        index
        for index in range(1, school_index)
        if locations.iloc[index][
            "location_type"
        ] == "pickup"
    }

    demands = locations[
        "demand"
    ].to_numpy(dtype=int)

    routes = []

    for bus in fleet:

        if not unassigned:
            break

        route_stops = [depot_index]

        current_index = depot_index

        current_demand = 0

        accepted_route = None

        while unassigned:

            candidates = sorted(
                unassigned,
                key=lambda index: (
                    distance_matrix[
                        current_index,
                        index,
                    ],
                    index,
                ),
            )

            selected_index = None

            selected_route = None

            for candidate in candidates:

                candidate_demand = int(
                    demands[candidate]
                )

                # Capacity constraint.
                if (
                    current_demand
                    + candidate_demand
                    > bus.capacity
                ):
                    continue

                # Evaluate the complete candidate
                # route, including school arrival.
                proposed_stops = (
                    route_stops
                    + [candidate, school_index]
                )

                proposed_route = evaluate_route(
                    stop_sequence=proposed_stops,
                    bus=bus,
                    scenario=scenario,
                    target_arrival_time=(
                        target_arrival_time
                    ),
                    bell_time=bell_time,
                    route_id=(
                        f"BASELINE-{bus.bus_id}"
                    ),
                )

                # Check all students already on
                # the bus, not only the new student.
                if not proposed_route.is_feasible:
                    continue

                selected_index = candidate

                selected_route = proposed_route

                break

            # No remaining student can be added
            # without violating constraints.
            if selected_index is None:
                break

            route_stops.append(
                selected_index
            )

            current_demand += int(
                demands[selected_index]
            )

            unassigned.remove(
                selected_index
            )

            current_index = selected_index

            accepted_route = selected_route

            if current_demand >= bus.capacity:
                break

        # Empty buses are not counted as used.
        if accepted_route is not None:

            routes.append(
                accepted_route
            )

    elapsed = (
        time.perf_counter() - start_time
    )

    return build_routing_solution(
        algorithm=(
            "Constrained Nearest Neighbour"
        ),
        routes=routes,
        fleet=fleet,
        scenario=scenario,
        computation_time_seconds=elapsed,
    )


def save_solution(
    solution,
    output_prefix="baseline",
):

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    json_path = (
        RESULTS_DIR
        / f"{output_prefix}_solution.json"
    )

    routes_path = (
        RESULTS_DIR
        / f"{output_prefix}_routes.csv"
    )

    journeys_path = (
        RESULTS_DIR
        / f"{output_prefix}_student_journeys.csv"
    )

    with json_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            solution.to_dict(),
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )

    route_records = []

    journey_records = []

    for route in solution.routes:

        record = route.to_dict()

        record.pop("student_journeys")

        record["stop_sequence"] = json.dumps(
            record["stop_sequence"]
        )

        record["location_sequence"] = json.dumps(
            record["location_sequence"]
        )

        record["violations"] = json.dumps(
            record["violations"]
        )

        route_records.append(record)

        for journey in route.student_journeys:

            journey_record = journey.to_dict()

            journey_record["route_id"] = (
                route.route_id
            )

            journey_records.append(
                journey_record
            )

    pd.DataFrame(
        route_records
    ).to_csv(
        routes_path,
        index=False,
    )

    pd.DataFrame(
        journey_records
    ).to_csv(
        journeys_path,
        index=False,
    )

    return {
        "solution": json_path,
        "routes": routes_path,
        "student_journeys": journeys_path,
    }


def print_solution(solution):

    print("\n===== SOLUTION SUMMARY =====")

    print("Algorithm:", solution.algorithm)
    print("Status:", solution.status)

    print(
        "Total students:",
        solution.student_count,
    )

    print(
        "Assigned students:",
        solution.assigned_student_count,
    )

    print(
        "Unassigned students:",
        len(solution.unassigned_students),
    )

    print(
        "Available buses:",
        solution.available_bus_count,
    )

    print(
        "Used buses:",
        solution.used_bus_count,
    )

    print(
        "Total distance:",
        f"{solution.total_distance_km:.3f} km",
    )

    print(
        "Total driving time:",
        f"{solution.total_driving_time_minutes:.2f} min",
    )

    print(
        "Total operation time:",
        f"{solution.total_operation_time_minutes:.2f} min",
    )

    print(
        "Mean student ride time:",
        f"{solution.mean_student_ride_time_minutes:.2f} min",
    )

    print(
        "Maximum student ride time:",
        f"{solution.max_student_ride_time_minutes:.2f} min",
    )

    print(
        "Used fleet occupancy:",
        f"{solution.fleet_occupancy_percent:.2f}%",
    )

    print(
        "Computation time:",
        f"{solution.computation_time_seconds:.4f} seconds",
    )

    print(
        "Feasible:",
        solution.is_feasible,
    )

    print("\n===== INDIVIDUAL BUS ROUTES =====")

    for route in solution.routes:

        print("\n" + "-" * 55)

        print("Route:", route.route_id)
        print("Bus:", route.bus_id)

        print(
            "Students:",
            f"{route.student_count}/{route.bus_capacity}",
        )

        print(
            "Distance:",
            f"{route.distance_km:.3f} km",
        )

        print(
            "Driving time:",
            f"{route.driving_time_minutes:.2f} min",
        )

        print(
            "Operation time:",
            f"{route.operation_time_minutes:.2f} min",
        )

        print(
            "Mean ride time:",
            f"{route.mean_ride_time_minutes:.2f} min",
        )

        print(
            "Maximum ride time:",
            f"{route.max_ride_time_minutes:.2f} min",
        )

        print(
            "Occupancy:",
            f"{route.occupancy_percent:.2f}%",
        )

        print(
            "Departure:",
            route.departure_time,
        )

        print(
            "Arrival:",
            route.arrival_time,
        )

        print(
            "Feasible:",
            route.is_feasible,
        )

        print(
            "Stop sequence:",
            route.stop_sequence,
        )

    if solution.unassigned_students:

        print("\n===== UNASSIGNED STUDENTS =====")

        for student in solution.unassigned_students:
            print(student)

    if solution.violations:

        print("\n===== VIOLATIONS =====")

        for violation in solution.violations:
            print(violation)


def main():

    print("=" * 70)
    print("BASELINE SCHOOL BUS ROUTE OPTIMISATION")
    print("=" * 70)

    config = load_config()

    students = load_default_students()

    scenario = get_scenario_matrices(
        students
    )

    fleet = build_default_fleet(
        config
    )

    target = config["school"][
        "target_arrival_time"
    ]

    bell = config["school"][
        "bell_time"
    ]

    print("\n===== SCENARIO CONFIGURATION =====")

    print("Students:", len(students))
    print("Available buses:", len(fleet))

    print(
        "Total fleet capacity:",
        sum(bus.capacity for bus in fleet),
    )

    print(
        "Maximum student ride time:",
        config["students"][
            "max_ride_time_minutes"
        ],
        "minutes",
    )

    print("Target arrival:", target)
    print("School bell:", bell)

    print("\nCalculating baseline routes...")

    solution = solve_nearest_neighbour(
        scenario=scenario,
        fleet=fleet,
        target_arrival_time=target,
        bell_time=bell,
    )

    print_solution(solution)

    files = save_solution(
        solution,
        output_prefix="baseline",
    )

    print("\n===== SAVED FILES =====")

    for path in files.values():
        print(path)

    if solution.is_feasible:

        print(
            "\nBaseline route optimisation "
            "completed successfully."
        )

    else:

        print(
            "\nBaseline heuristic did not find "
            "a complete feasible solution."
        )

        print(
            "Partial results have been saved "
            "for analysis."
        )


if __name__ == "__main__":

    main()
