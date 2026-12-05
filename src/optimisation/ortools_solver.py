
import math
import time

import numpy as np

from ortools.constraint_solver import (
    pywrapcp,
    routing_enums_pb2,
)

from src.optimisation.baseline import (
    build_routing_solution,
    save_solution,
    print_solution,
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
from src.optimisation.initial_solution import (
    find_initial_solution,
)


def solve_ortools(
    scenario,
    fleet,
    target_arrival_time="06:50",
    bell_time="07:00",
    time_limit_seconds=30,
    use_warm_start=True,
    initial_attempts=100,
):

    started = time.perf_counter()

    locations = scenario["locations"]

    distance_matrix = np.asarray(
        scenario["distance_matrix_m"],
        dtype=float,
    )

    time_matrix = np.asarray(
        scenario["travel_time_matrix_seconds"],
        dtype=float,
    )

    location_count = len(locations)

    vehicle_count = len(fleet)

    depot_index = 0

    school_index = location_count - 1

    algorithm = "Google OR-Tools"

    if vehicle_count == 0:
        raise ValueError("Fleet cannot be empty.")

    if len({bus.bus_id for bus in fleet}) != vehicle_count:
        raise ValueError("Bus IDs must be unique.")

    if int(time_limit_seconds) < 1:
        raise ValueError("Time limit must be positive.")

    if location_count < 3:
        raise ValueError("At least one pickup is required.")

    if locations.iloc[0]["location_type"] != "depot":
        raise ValueError("First location must be depot.")

    if locations.iloc[-1]["location_type"] != "school":
        raise ValueError("Last location must be school.")

    if not all(
        locations.iloc[i]["location_type"] == "pickup"
        for i in range(1, school_index)
    ):
        raise ValueError("Invalid pickup locations.")

    for matrix in [distance_matrix, time_matrix]:

        if matrix.shape != (
            location_count,
            location_count,
        ):
            raise ValueError("Invalid matrix shape.")

        if not np.isfinite(matrix).all():
            raise ValueError("Non-finite matrix values.")

        if (matrix < 0).any():
            raise ValueError("Negative matrix values.")

    demands = locations[
        "demand"
    ].to_numpy(dtype=int)

    service_times = locations[
        "service_seconds"
    ].to_numpy(dtype=float)

    ride_limits = locations[
        "max_ride_time_minutes"
    ].to_numpy(dtype=float)

    capacities = [
        int(bus.capacity)
        for bus in fleet
    ]

    def failed_solution(reason, status):

        result = build_routing_solution(
            algorithm=algorithm,
            routes=[],
            fleet=fleet,
            scenario=scenario,
            computation_time_seconds=(
                time.perf_counter() - started
            ),
        )

        result.status = status

        result.violations.append(reason)

        result.is_feasible = False

        return result

    # -----------------------------------------
    # 1. Preliminary feasibility checks
    # -----------------------------------------

    if int(demands.sum()) > sum(capacities):

        return failed_solution(
            "Total fleet capacity is insufficient.",
            "Insufficient Capacity",
        )

    target_seconds = clock_to_seconds(
        target_arrival_time
    )

    bell_seconds = clock_to_seconds(
        bell_time
    )

    if target_seconds >= bell_seconds:

        return failed_solution(
            "Target arrival must be before bell time.",
            "Invalid Arrival Schedule",
        )

    # Use integer metres for the objective.
    # Use integer milliseconds for time constraints.
    # Round time conservatively.

    distance_costs = np.rint(
        distance_matrix
    ).astype(np.int64)

    travel_ms = np.ceil(
        time_matrix * 1000
    ).astype(np.int64)

    service_ms = np.ceil(
        service_times * 1000
    ).astype(np.int64)

    ride_limit_ms = np.floor(
        ride_limits * 60 * 1000
    ).astype(np.int64)

    target_ms = target_seconds * 1000

    # -----------------------------------------
    # 2. Routing model
    # -----------------------------------------

    manager = pywrapcp.RoutingIndexManager(
        location_count,
        vehicle_count,
        [depot_index] * vehicle_count,
        [school_index] * vehicle_count,
    )

    routing = pywrapcp.RoutingModel(
        manager
    )

    # -----------------------------------------
    # 3. Distance objective
    # -----------------------------------------

    def distance_callback(from_index, to_index):

        origin = manager.IndexToNode(
            from_index
        )

        destination = manager.IndexToNode(
            to_index
        )

        # Unused buses perform no journey.
        if (
            origin == depot_index
            and destination == school_index
        ):
            return 0

        return int(
            distance_costs[origin, destination]
        )

    distance_callback_index = (
        routing.RegisterTransitCallback(
            distance_callback
        )
    )

    routing.SetArcCostEvaluatorOfAllVehicles(
        distance_callback_index
    )

    # -----------------------------------------
    # 4. Vehicle capacity constraints
    # -----------------------------------------

    def demand_callback(from_index):

        node = manager.IndexToNode(
            from_index
        )

        return int(demands[node])

    demand_callback_index = (
        routing.RegisterUnaryTransitCallback(
            demand_callback
        )
    )

    routing.AddDimensionWithVehicleCapacity(
        demand_callback_index,
        0,
        capacities,
        True,
        "Capacity",
    )

    # -----------------------------------------
    # 5. Travel time dimension
    # -----------------------------------------

    def time_callback(from_index, to_index):

        origin = manager.IndexToNode(
            from_index
        )

        destination = manager.IndexToNode(
            to_index
        )

        if (
            origin == depot_index
            and destination == school_index
        ):
            return 0

        return int(
            travel_ms[origin, destination]
            + service_ms[origin]
        )

    time_callback_index = (
        routing.RegisterTransitCallback(
            time_callback
        )
    )

    routing.AddDimension(
        time_callback_index,
        0,
        target_ms,
        False,
        "Time",
    )

    time_dimension = (
        routing.GetDimensionOrDie("Time")
    )

    # All used buses finish at the same
    # target school arrival time.
    # Departure times are calculated by the solver.

    for vehicle_id in range(vehicle_count):

        start_index = routing.Start(
            vehicle_id
        )

        end_index = routing.End(
            vehicle_id
        )

        time_dimension.CumulVar(
            start_index
        ).SetRange(
            0,
            target_ms,
        )

        time_dimension.CumulVar(
            end_index
        ).SetRange(
            target_ms,
            target_ms,
        )

    # -----------------------------------------
    # 6. Individual student ride time
    # -----------------------------------------

    # Ride time is measured after the student's
    # own boarding service until school arrival.
    #
    # Since all routes end at target_ms:
    #
    # target_ms - pickup_arrival_ms
    # - pickup_service_ms <= ride_limit_ms

    for node in range(1, school_index):

        routing_index = manager.NodeToIndex(
            node
        )

        earliest_pickup_arrival = max(
            0,
            target_ms
            - int(service_ms[node])
            - int(ride_limit_ms[node]),
        )

        time_dimension.CumulVar(
            routing_index
        ).SetRange(
            earliest_pickup_arrival,
            target_ms,
        )

    # No disjunctions are added.
    # Every student must be visited exactly once.

    # -----------------------------------------
    # 7. Search configuration
    # -----------------------------------------

    search_parameters = (
        pywrapcp.DefaultRoutingSearchParameters()
    )

    search_parameters.first_solution_strategy = (
    routing_enums_pb2.FirstSolutionStrategy
    .PARALLEL_CHEAPEST_INSERTION
    )

    search_parameters.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic
        .GUIDED_LOCAL_SEARCH
    )

    search_parameters.time_limit.seconds = int(
        time_limit_seconds
    )

    search_parameters.log_search = False

    # -----------------------------------------
    # 8. Solve
    # -----------------------------------------


    # -----------------------------------------
    # 8. Warm-start solution
    # -----------------------------------------

    assignment = None

    initial_solution = None

    warm_start_used = False

    if use_warm_start:

        print(
            "\nGenerating feasible initial routes...",
            flush=True,
        )

        initial_solution = find_initial_solution(
            scenario=scenario,
            fleet=fleet,
            target_arrival_time=target_arrival_time,
            bell_time=bell_time,
            attempts=initial_attempts,
        )

        if (
            initial_solution is not None
            and initial_solution.is_feasible
        ):

            initial_routes_by_bus = {
                route.bus_id:
                    route.stop_sequence[1:-1]
                for route in initial_solution.routes
            }

            initial_routes = [
                initial_routes_by_bus.get(
                    bus.bus_id,
                    [],
                )
                for bus in fleet
            ]

            print(
                "\n===== WARM START ====="
            )

            print(
                "Initial assigned students:",
                initial_solution.assigned_student_count,
            )

            print(
                "Initial distance:",
                f"{initial_solution.total_distance_km:.3f} km",
            )

            print(
                "Initial maximum ride time:",
                f"{initial_solution.max_student_ride_time_minutes:.2f} min",
            )

            routing.CloseModelWithParameters(
                search_parameters
            )

            initial_assignment = (
                routing.ReadAssignmentFromRoutes(
                    initial_routes,
                    True,
                )
            )

            if initial_assignment is not None:

                warm_start_used = True

                print(
                    "Initial assignment accepted "
                    "by OR-Tools.",
                    flush=True,
                )

                print(
                    "Improving initial routes...",
                    flush=True,
                )

                assignment = (
                    routing.SolveFromAssignmentWithParameters(
                        initial_assignment,
                        search_parameters,
                    )
                )

                if assignment is None:

                    print(
                        "No improved assignment returned. "
                        "Retaining accepted initial assignment."
                    )

                    assignment = initial_assignment

            else:

                print(
                    "Initial assignment rejected "
                    "by OR-Tools."
                )

    if assignment is None:

        print(
            "\nRunning standard OR-Tools search...",
            flush=True,
        )

        assignment = routing.SolveWithParameters(
            search_parameters
        )

    solver_status = int(routing.status())
    
    if assignment is None:

        if (
            initial_solution is not None
            and initial_solution.is_feasible
        ):

            initial_solution.computation_time_seconds = (
                time.perf_counter() - started
            )

            return initial_solution

    if assignment is None:

        return failed_solution(
            (
                "No complete solution returned by "
                f"OR-Tools. Solver status: {solver_status}."
            ),
            "No Feasible Solution Found",
        )

    # -----------------------------------------
    # 9. Extract and evaluate routes
    # -----------------------------------------

    routes = []

    for vehicle_id, bus in enumerate(fleet):

        if not routing.IsVehicleUsed(
            assignment,
            vehicle_id,
        ):
            continue

        index = routing.Start(
            vehicle_id
        )

        stop_sequence = []

        while not routing.IsEnd(index):

            stop_sequence.append(
                manager.IndexToNode(index)
            )

            index = assignment.Value(
                routing.NextVar(index)
            )

        stop_sequence.append(
            manager.IndexToNode(index)
        )

        route = evaluate_route(
            stop_sequence=stop_sequence,
            bus=bus,
            scenario=scenario,
            target_arrival_time=target_arrival_time,
            bell_time=bell_time,
            route_id=f"OPTIMISED-{bus.bus_id}",
        )

        routes.append(route)

    elapsed = time.perf_counter() - started

    solution = build_routing_solution(
        algorithm=algorithm,
        routes=routes,
        fleet=fleet,
        scenario=scenario,
        computation_time_seconds=elapsed,
    )


    # Preserve the best independently
    # validated feasible solution.

    if (
        initial_solution is not None
        and initial_solution.is_feasible
    ):

        if (
            not solution.is_feasible
            or solution.total_distance_km
            > initial_solution.total_distance_km + 1e-9
        ):

            print(
                "Retaining the better feasible "
                "clustering solution."
            )

            initial_solution.computation_time_seconds = (
                time.perf_counter() - started
            )

            return initial_solution

    if warm_start_used:

        solution.algorithm = (
            "Google OR-Tools (Warm Start)"
        )

    return solution


def main():

    print("=" * 70)
    print("GOOGLE OR-TOOLS ROUTE OPTIMISATION")
    print("=" * 70)

    config = load_config()

    students = load_default_students()

    scenario = get_scenario_matrices(
        students
    )

    fleet = build_default_fleet(config)

    target = config["school"][
        "target_arrival_time"
    ]

    bell = config["school"][
        "bell_time"
    ]

    time_limit = config["optimisation"][
        "time_limit_seconds"
    ]

    print("\n===== SOLVER CONFIGURATION =====")

    print("Students:", len(students))
    print("Available buses:", len(fleet))

    print(
        "Total capacity:",
        sum(bus.capacity for bus in fleet),
    )

    print("Target arrival:", target)
    print("Bell time:", bell)
    print("Search time limit:", time_limit, "seconds")

    print("\nSolving vehicle routing problem...")

    solution = solve_ortools(
        scenario=scenario,
        fleet=fleet,
        target_arrival_time=target,
        bell_time=bell,
        time_limit_seconds=time_limit,
    )

    print_solution(solution)

    checks = validate_solution(
        solution,
        scenario,
        fleet,
    )

    checks.update({

        "All students assigned":
            solution.assigned_student_count
            == len(students),

        "No unassigned students":
            len(solution.unassigned_students) == 0,

        "All routes operationally feasible":
            bool(solution.routes)
            and all(
                route.is_feasible
                for route in solution.routes
            ),

        "All student ride limits respected":
            solution.assigned_student_count
            == len(students)
            and all(
                journey.within_ride_time_limit
                for route in solution.routes
                for journey in route.student_journeys
            ),

        "School arrival before bell":
            bool(solution.routes)
            and all(
                journey.school_arrival_seconds
                < clock_to_seconds(bell)
                for route in solution.routes
                for journey in route.student_journeys
            ),

        "Complete feasible solution":
            solution.is_feasible,
    })

    print("\n===== VALIDATION CHECKS =====")

    for name, passed in checks.items():

        print(
            f"[{'PASS' if passed else 'FAIL'}] "
            f"{name}"
        )

    print("\n===== FINAL SUMMARY =====")

    print("Total checks:", len(checks))
    print("Passed checks:", sum(checks.values()))

    print(
        "Failed checks:",
        len(checks) - sum(checks.values()),
    )

    files = save_solution(
        solution,
        output_prefix="optimised",
    )

    print("\n===== SAVED FILES =====")

    for path in files.values():
        print(path)

    if solution.is_feasible and all(checks.values()):

        print(
            "\nOR-Tools route optimisation "
            "completed successfully."
        )

    else:

        print(
            "\nA complete validated feasible solution "
            "has not yet been obtained."
        )


if __name__ == "__main__":

    main()
