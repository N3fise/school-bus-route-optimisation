import math
import time
from dataclasses import replace

import numpy as np

from ortools.constraint_solver import (
    pywrapcp,
    routing_enums_pb2
)

from src.routing.routing_data import load_config

from src.routing.shared_routing_data import (
    build_shared_scenario,
    validate_shared_scenario
)

from src.data_generation.generate_students import (
    generate_students
)

from src.data_generation.pickup_preferences import (
    generate_synthetic_preferences
)

from src.data_generation.shared_pickup import (
    assign_shared_pickups
)

from src.optimisation.route_evaluator import (
    evaluate_route,
    build_default_fleet,
    clock_to_seconds
)

from src.optimisation.route_models import (
    RoutingSolution
)
from src.optimisation.shared_initial_solution import (
    find_shared_initial_routes
)


def evaluate_shared_route(
    stop_sequence,
    bus,
    scenario,
    target_arrival_time="06:50",
    bell_time="07:00",
    route_id=None
):

    # Reuse the existing route evaluator for
    # distance, time and capacity calculations.

    route = evaluate_route(
        stop_sequence=stop_sequence,
        bus=bus,
        scenario=scenario,
        target_arrival_time=target_arrival_time,
        bell_time=bell_time,
        route_id=route_id
    )

    expanded_journeys = []

    pickup_indices = stop_sequence[1:-1]

    if len(route.student_journeys) != len(pickup_indices):
        raise RuntimeError(
            "Unexpected stop-level journey count."
        )

    for stop_index, journey in zip(
        pickup_indices,
        route.student_journeys
    ):

        members = scenario["stop_members"][stop_index]

        for member in members:

            ride_limit = float(
                member["max_ride_time_minutes"]
            )

            expanded_journeys.append(
                replace(
                    journey,
                    student_id=member["student_id"],
                    max_allowed_ride_time_minutes=ride_limit,
                    within_ride_time_limit=(
                        journey.ride_time_minutes
                        <= ride_limit + 1e-9
                    )
                )
            )

    ride_times = [
        journey.ride_time_minutes
        for journey in expanded_journeys
    ]

    violations = list(route.violations)

    for journey in expanded_journeys:

        if not journey.within_ride_time_limit:

            violations.append(
                f"{journey.student_id}: "
                "Maximum ride time exceeded."
            )

    return replace(
        route,
        student_count=len(expanded_journeys),
        student_journeys=expanded_journeys,
        mean_ride_time_minutes=(
            float(np.mean(ride_times))
            if ride_times else 0.0
        ),
        max_ride_time_minutes=(
            max(ride_times)
            if ride_times else 0.0
        ),
        violations=violations,
        is_feasible=not violations
    )


def build_shared_solution(
    scenario,
    fleet,
    routes,
    elapsed,
    failure_reason=None
):

    expected_ids = set(
        scenario["students"]["student_id"]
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

    assigned_set = set(assigned_ids)

    unassigned = sorted(
        expected_ids - assigned_set
    )

    violations = []

    if failure_reason:
        violations.append(failure_reason)

    if unassigned:

        violations.append(
            f"{len(unassigned)} students unassigned."
        )

    if len(assigned_ids) != len(assigned_set):

        violations.append(
            "Duplicate student assignments."
        )

    if assigned_set - expected_ids:

        violations.append(
            "Unexpected student assignments."
        )

    for route in routes:

        violations.extend(route.violations)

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

    feasible = (
        not violations
        and assigned_set == expected_ids
    )

    return RoutingSolution(

        algorithm="Google OR-Tools (Shared Pickup)",

        status=(
            "Feasible"
            if feasible
            else "No Feasible Solution Found"
        ),

        student_count=len(expected_ids),

        assigned_student_count=len(
            assigned_set & expected_ids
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
            if ride_times else 0.0
        ),

        max_student_ride_time_minutes=(
            max(ride_times)
            if ride_times else 0.0
        ),

        fleet_occupancy_percent=(
            total_demand / used_capacity * 100
            if used_capacity else 0.0
        ),

        computation_time_seconds=elapsed,

        is_feasible=feasible,

        routes=routes,

        unassigned_students=unassigned,

        violations=violations
    )


def solve_shared_pickups(
    scenario,
    fleet,
    target_arrival_time="06:50",
    bell_time="07:00",
    time_limit_seconds=30,
    use_warm_start=True,
    initial_attempts=150
):

    started = time.perf_counter()

    checks = validate_shared_scenario(scenario)

    if not all(checks.values()):

        raise ValueError(
            "Shared scenario validation failed."
        )

    if not fleet:
        raise ValueError("Fleet cannot be empty.")

    if time_limit_seconds < 1:
        raise ValueError("Invalid search time.")

    if len({bus.bus_id for bus in fleet}) != len(fleet):
        raise ValueError("Duplicate bus IDs.")

    locations = scenario["locations"]

    location_count = len(locations)

    depot_index = 0

    school_index = location_count - 1

    vehicle_count = len(fleet)

    demands = locations[
        "demand"
    ].astype(int).tolist()

    capacities = [
        int(bus.capacity)
        for bus in fleet
    ]

    target_seconds = clock_to_seconds(
        target_arrival_time
    )

    bell_seconds = clock_to_seconds(
        bell_time
    )

    def failed(reason):

        return build_shared_solution(
            scenario=scenario,
            fleet=fleet,
            routes=[],
            elapsed=time.perf_counter() - started,
            failure_reason=reason
        )

    if sum(capacities) < sum(demands):

        return failed(
            "Insufficient total fleet capacity."
        )

    if max(demands) > max(capacities):

        return failed(
            "A pickup group exceeds every bus capacity."
        )

    if not 0 < target_seconds < bell_seconds:

        return failed(
            "Invalid school arrival schedule."
        )

    distance_costs = np.rint(
        scenario["distance_matrix_m"]
    ).astype(np.int64)

    travel_ms = np.ceil(
        scenario["travel_time_matrix_seconds"] * 1000
    ).astype(np.int64)

    service_ms = np.ceil(
        locations["service_seconds"].to_numpy() * 1000
    ).astype(np.int64)

    ride_limit_ms = np.floor(
        locations[
            "max_ride_time_minutes"
        ].to_numpy() * 60 * 1000
    ).astype(np.int64)

    target_ms = int(target_seconds * 1000)

    manager = pywrapcp.RoutingIndexManager(
        location_count,
        vehicle_count,
        [depot_index] * vehicle_count,
        [school_index] * vehicle_count
    )

    routing = pywrapcp.RoutingModel(manager)

    def distance_callback(from_index, to_index):

        origin = manager.IndexToNode(from_index)

        destination = manager.IndexToNode(to_index)

        if (
            origin == depot_index
            and destination == school_index
        ):
            return 0

        return int(
            distance_costs[origin, destination]
        )

    distance_index = routing.RegisterTransitCallback(
        distance_callback
    )

    routing.SetArcCostEvaluatorOfAllVehicles(
        distance_index
    )

    # Capacity is based on students, not stops.

    def demand_callback(index):

        node = manager.IndexToNode(index)

        return int(demands[node])

    demand_index = (
        routing.RegisterUnaryTransitCallback(
            demand_callback
        )
    )

    routing.AddDimensionWithVehicleCapacity(
        demand_index,
        0,
        capacities,
        True,
        "Capacity"
    )

    # Travel and boarding time.

    def time_callback(from_index, to_index):

        origin = manager.IndexToNode(from_index)

        destination = manager.IndexToNode(to_index)

        if (
            origin == depot_index
            and destination == school_index
        ):
            return 0

        return int(
            travel_ms[origin, destination]
            + service_ms[origin]
        )

    time_index = routing.RegisterTransitCallback(
        time_callback
    )

    routing.AddDimension(
        time_index,
        0,
        target_ms,
        False,
        "Time"
    )

    time_dimension = routing.GetDimensionOrDie(
        "Time"
    )

    for vehicle in range(vehicle_count):

        time_dimension.CumulVar(
            routing.Start(vehicle)
        ).SetRange(
            0,
            target_ms
        )

        time_dimension.CumulVar(
            routing.End(vehicle)
        ).SetRange(
            target_ms,
            target_ms
        )

    for node in range(1, school_index):

        index = manager.NodeToIndex(node)

        earliest_arrival = max(
            0,
            target_ms
            - int(service_ms[node])
            - int(ride_limit_ms[node])
        )

        time_dimension.CumulVar(
            index
        ).SetRange(
            earliest_arrival,
            target_ms
        )

    # All pickup stops are mandatory.
    # No optional-node disjunctions are added.

    parameters = (
        pywrapcp.DefaultRoutingSearchParameters()
    )

    parameters.first_solution_strategy = (
        routing_enums_pb2.FirstSolutionStrategy
        .PARALLEL_CHEAPEST_INSERTION
    )

    parameters.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic
        .GUIDED_LOCAL_SEARCH
    )

    parameters.time_limit.seconds = int(
        time_limit_seconds
    )

    print(
        f"Optimising {scenario['student_count']} students "
        f"across {scenario['pickup_count']} pickup stops...",
        flush=True
    )

    assignment = None

    initial_solution = None

    if use_warm_start:

        initial_routes = find_shared_initial_routes(
            scenario=scenario,
            fleet=fleet,
            target_arrival_time=target_arrival_time,
            attempts=initial_attempts
        )

        if initial_routes is not None:

            evaluated_routes = []

            for vehicle, sequence in enumerate(
                initial_routes
            ):

                if not sequence:
                    continue

                route = evaluate_shared_route(
                    stop_sequence=(
                        [depot_index]
                        + list(sequence)
                        + [school_index]
                    ),
                    bus=fleet[vehicle],
                    scenario=scenario,
                    target_arrival_time=target_arrival_time,
                    bell_time=bell_time,
                    route_id=(
                        f"INITIAL-{vehicle + 1:03d}"
                    )
                )

                evaluated_routes.append(route)

            initial_solution = build_shared_solution(
                scenario=scenario,
                fleet=fleet,
                routes=evaluated_routes,
                elapsed=time.perf_counter() - started
            )

            initial_checks = validate_shared_solution(
                initial_solution,
                scenario,
                fleet
            )

            if (
                initial_solution.is_feasible
                and all(initial_checks.values())
            ):

                print(
                    "\nFeasible weighted initial solution found.",
                    flush=True
                )

                print(
                    f"Initial distance: "
                    f"{initial_solution.total_distance_km:.3f} km"
                )

                routing.CloseModelWithParameters(
                    parameters
                )

                initial_assignment = (
                    routing.ReadAssignmentFromRoutes(
                        initial_routes,
                        True
                    )
                )

                if initial_assignment is not None:

                    print(
                        "Warm start accepted by OR-Tools.",
                        flush=True
                    )

                    print(
                        "Improving initial routes...",
                        flush=True
                    )

                    assignment = (
                        routing.SolveFromAssignmentWithParameters(
                            initial_assignment,
                            parameters
                        )
                    )

                    if assignment is None:

                        print(
                            "No improved assignment found. "
                            "Retaining initial assignment."
                        )

                        assignment = initial_assignment

                else:

                    print(
                        "Warm start rejected by OR-Tools. "
                        "Retaining validated heuristic "
                        "solution as fallback."
                    )

            else:

                initial_solution = None

                print(
                    "Initial solution failed validation."
                )

    if assignment is None:

        print(
            "Running standard OR-Tools search...",
            flush=True
        )

        assignment = routing.SolveWithParameters(
            parameters
        )

    if (
        assignment is None
        and initial_solution is not None
    ):

        print(
            "Returning feasible heuristic fallback."
        )

        return replace(
            initial_solution,
            algorithm=(
                "Weighted Geographical Clustering "
                "+ Local Search (Fallback)"
            ),
            computation_time_seconds=(
                time.perf_counter() - started
            )
        )

    if assignment is None:

        return failed(
            "No feasible assignment found "
            "within the search limit."
        )

    routes = []

    for vehicle, bus in enumerate(fleet):

        if not routing.IsVehicleUsed(
            assignment,
            vehicle
        ):
            continue

        index = routing.Start(vehicle)

        sequence = []

        while not routing.IsEnd(index):

            sequence.append(
                manager.IndexToNode(index)
            )

            index = assignment.Value(
                routing.NextVar(index)
            )

        sequence.append(
            manager.IndexToNode(index)
        )

        route = evaluate_shared_route(
            stop_sequence=sequence,
            bus=bus,
            scenario=scenario,
            target_arrival_time=target_arrival_time,
            bell_time=bell_time,
            route_id=f"SHARED-ROUTE-{vehicle + 1:03d}"
        )

        routes.append(route)

    solution = build_shared_solution(
        scenario=scenario,
        fleet=fleet,
        routes=routes,
        elapsed=time.perf_counter() - started
    )

    final_checks = validate_shared_solution(
        solution,
        scenario,
        fleet
    )

    if initial_solution is not None:

        if (
            not solution.is_feasible
            or not all(final_checks.values())
            or solution.total_distance_km
            > initial_solution.total_distance_km + 1e-8
        ):

            print(
                "Optimised solution did not improve "
                "the validated initial solution."
            )

            print(
                "Retaining feasible initial solution."
            )

            return replace(
                initial_solution,
                algorithm=(
                    "Weighted Geographical Clustering "
                    "+ Local Search (Fallback)"
                ),
                computation_time_seconds=(
                    time.perf_counter() - started
                )
            )

        initial_distance = (
            initial_solution.total_distance_km
        )

        optimised_distance = (
            solution.total_distance_km
        )

        improvement = (
            (
                initial_distance
                - optimised_distance
            )
            / initial_distance * 100

            if initial_distance > 0
            else 0.0
        )

        print("\n===== WARM START IMPROVEMENT =====")

        print(
            f"Initial distance: "
            f"{initial_distance:.3f} km"
        )

        print(
            f"Optimised distance: "
            f"{optimised_distance:.3f} km"
        )

        print(
            f"Distance improvement: "
            f"{improvement:.2f}%"
        )

        solution = replace(
            solution,
            algorithm=(
                "Google OR-Tools "
                "(Weighted Warm Start)"
            )
        )

    return solution


def validate_shared_solution(
    solution,
    scenario,
    fleet
):

    journeys = [

        journey

        for route in solution.routes

        for journey in route.student_journeys
    ]

    assigned_ids = [
        journey.student_id
        for journey in journeys
    ]

    expected_ids = set(
        scenario["students"]["student_id"]
    )

    assigned_set = set(assigned_ids)

    fleet_ids = {
        bus.bus_id for bus in fleet
    }

    visited_stops = [

        index

        for route in solution.routes

        for index in route.stop_sequence[1:-1]
    ]

    expected_stops = set(
        scenario["stop_members"]
    )

    student_bus = {
        journey.student_id: journey.bus_id
        for journey in journeys
    }

    return {

        "Student count correct":
            solution.student_count == len(expected_ids),

        "No duplicate students":
            len(assigned_ids) == len(assigned_set),

        "No unexpected students":
            assigned_set.issubset(expected_ids),

        "Correct assigned count":
            solution.assigned_student_count
            == len(assigned_set),

        "Complete student accounting":
            set(solution.unassigned_students)
            == expected_ids - assigned_set,

        "All bus IDs valid":
            all(
                route.bus_id in fleet_ids
                for route in solution.routes
            ),

        "Fleet size respected":
            solution.used_bus_count <= len(fleet),

        "No duplicate buses":
            len({
                route.bus_id
                for route in solution.routes
            }) == len(solution.routes),

        "Bus capacities respected":
            all(
                route.total_demand <= route.bus_capacity
                for route in solution.routes
            ),

        "Student demand matches journeys":
            all(
                route.total_demand
                == len(route.student_journeys)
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
                == len(scenario["locations"]) - 1
                for route in solution.routes
            ),

        "No duplicate visited stops":
            len(visited_stops) == len(set(visited_stops)),

        "All visited stops valid":
            set(visited_stops).issubset(expected_stops),

        "Shared groups remain on same bus":
            all(
                len({
                    student_bus[member["student_id"]]

                    for member in group

                    if member["student_id"] in student_bus
                }) <= 1

                for group in scenario["stop_members"].values()
            ),

        "No partially assigned pickup groups":
            all(
                sum(
                    member["student_id"] in assigned_set
                    for member in group
                ) in (0, len(group))

                for group in scenario["stop_members"].values()
            ),

        "Ride-time flags consistent":
            all(
                journey.within_ride_time_limit
                == (
                    journey.ride_time_minutes
                    <= journey.max_allowed_ride_time_minutes
                    + 1e-9
                )
                for journey in journeys
            ),

        "Distance totals consistent":
            math.isclose(
                solution.total_distance_km,
                sum(
                    route.distance_km
                    for route in solution.routes
                ),
                abs_tol=1e-8
            ),

        "Feasible solution serves all students":
            (
                not solution.is_feasible
                or assigned_set == expected_ids
            ),

        "Feasible solution visits all stops":
            (
                not solution.is_feasible
                or set(visited_stops) == expected_stops
            ),

        "Feasible solution respects ride limits":
            (
                not solution.is_feasible
                or all(
                    journey.within_ride_time_limit
                    for journey in journeys
                )
            ),

        "Feasible solution has feasible routes":
            (
                not solution.is_feasible
                or all(
                    route.is_feasible
                    for route in solution.routes
                )
            )
    }


def main():

    print("=" * 65)
    print("SHARED PICKUP OR-TOOLS OPTIMISATION")
    print("=" * 65)

    config = load_config()

    students = generate_students(
        student_count=80,
        random_seed=42
    )

    students = generate_synthetic_preferences(
        students,
        consent_percent=70,
        random_seed=42
    )

    assigned = assign_shared_pickups(
        students,
        mode="hybrid",
        max_walking_distance_m=300,
        max_students_per_stop=5
    )

    scenario = build_shared_scenario(
        assigned
    )

    fleet = build_default_fleet(config)

    solution = solve_shared_pickups(
        scenario=scenario,
        fleet=fleet,
        target_arrival_time=config["school"][
            "target_arrival_time"
        ],
        bell_time=config["school"]["bell_time"],
        time_limit_seconds=60
    )

    print("\n===== OPTIMISATION RESULTS =====")

    print(f"Students: {solution.student_count}")

    print(f"Pickup stops: {scenario['pickup_count']}")

    print(
        f"Assigned students: "
        f"{solution.assigned_student_count}"
    )

    print(
        f"Unassigned students: "
        f"{len(solution.unassigned_students)}"
    )

    print(f"Used buses: {solution.used_bus_count}")

    print(
        f"Total distance: "
        f"{solution.total_distance_km:.3f} km"
    )

    print(
        f"Mean student ride: "
        f"{solution.mean_student_ride_time_minutes:.2f} min"
    )

    print(
        f"Maximum student ride: "
        f"{solution.max_student_ride_time_minutes:.2f} min"
    )

    print(f"Feasible: {solution.is_feasible}")

    print("\n===== BUS ROUTES =====")

    for route in solution.routes:

        print(
            f"{route.bus_id} | "
            f"Students: {route.student_count} | "
            f"Stops: {len(route.stop_sequence) - 2} | "
            f"Capacity: {route.bus_capacity} | "
            f"Distance: {route.distance_km:.2f} km | "
            f"Max ride: {route.max_ride_time_minutes:.2f} min"
        )

    print("\n===== SHARED GROUP ASSIGNMENTS =====")

    student_bus = {

        journey.student_id: journey.bus_id

        for route in solution.routes

        for journey in route.student_journeys
    }

    for index, members in scenario["stop_members"].items():

        if len(members) < 2:
            continue

        location_id = scenario["locations"].iloc[
            index
        ]["location_id"]

        print(f"\n{location_id}")

        for member in members:

            student_id = member["student_id"]

            print(
                f"  {student_id} -> "
                f"{student_bus.get(student_id, 'Unassigned')}"
            )

    checks = validate_shared_solution(
        solution,
        scenario,
        fleet
    )

    print("\n===== VALIDATION =====")

    for name, passed in checks.items():

        status = "PASS" if passed else "FAIL"

        print(f"[{status}] {name}")

    print(
        f"\nValidation: "
        f"{sum(checks.values())}/{len(checks)}"
    )

    if not all(checks.values()):

        raise RuntimeError(
            "Shared solution validation failed."
        )

    if not solution.is_feasible:

        print("\n===== SOLVER WARNINGS =====")

        for violation in solution.violations:
            print(violation)

        print(
            "\nSTRUCTURAL VALIDATION PASSED, "
            "BUT NO FEASIBLE SOLUTION FOUND"
        )

        return

    from src.optimisation.baseline import save_solution

    save_solution(
        solution,
        output_prefix="shared_optimised"
    )

    print(
        f"\nRuntime: "
        f"{solution.computation_time_seconds:.2f} seconds"
    )

    print("\nSHARED PICKUP OPTIMISATION COMPLETED")


if __name__ == "__main__":
    main()