
import time

from src.optimisation.baseline import (
    build_routing_solution,
    save_solution,
    print_solution,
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


def solve_basic_nearest_neighbour(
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

    depot_index = 0

    school_index = len(locations) - 1

    demands = locations[
        "demand"
    ].to_numpy(dtype=int)

    unassigned = {
        i
        for i in range(1, school_index)
        if locations.iloc[i][
            "location_type"
        ] == "pickup"
    }

    routes = []

    for bus in fleet:

        if not unassigned:
            break

        stops = [depot_index]

        current_index = depot_index

        current_demand = 0

        while unassigned:

            candidates = [
                i
                for i in unassigned
                if current_demand + demands[i]
                <= bus.capacity
            ]

            if not candidates:
                break

            nearest = min(
                candidates,
                key=lambda i: (
                    distance_matrix[
                        current_index, i
                    ],
                    i,
                ),
            )

            stops.append(nearest)

            current_demand += int(
                demands[nearest]
            )

            unassigned.remove(nearest)

            current_index = nearest

        if len(stops) == 1:
            continue

        stops.append(school_index)

        # Ride time is measured and reported,
        # but does not restrict student selection.

        route = evaluate_route(
            stop_sequence=stops,
            bus=bus,
            scenario=scenario,
            target_arrival_time=target_arrival_time,
            bell_time=bell_time,
            route_id=f"BASIC-{bus.bus_id}",
        )

        routes.append(route)

    elapsed = (
        time.perf_counter() - start_time
    )

    return build_routing_solution(
        algorithm="Basic Nearest Neighbour",
        routes=routes,
        fleet=fleet,
        scenario=scenario,
        computation_time_seconds=elapsed,
    )


def main():

    print("=" * 70)
    print("BASIC NEAREST NEIGHBOUR BASELINE")
    print("=" * 70)

    config = load_config()

    students = load_default_students()

    scenario = get_scenario_matrices(
        students
    )

    fleet = build_default_fleet(config)

    solution = solve_basic_nearest_neighbour(
        scenario=scenario,
        fleet=fleet,
        target_arrival_time=config["school"][
            "target_arrival_time"
        ],
        bell_time=config["school"][
            "bell_time"
        ],
    )

    print_solution(solution)

    journeys = [
        journey
        for route in solution.routes
        for journey in route.student_journeys
    ]

    ride_violations = [
        journey
        for journey in journeys
        if not journey.within_ride_time_limit
    ]

    assigned_ids = [
        journey.student_id
        for journey in journeys
    ]

    expected_ids = set(
        students["student_id"].astype(str)
    )

    checks = {

        "All students assigned":
            solution.assigned_student_count
            == len(students),

        "No duplicate assignments":
            len(assigned_ids)
            == len(set(assigned_ids)),

        "Correct student identities":
            set(assigned_ids) == expected_ids,

        "No unassigned students":
            len(solution.unassigned_students) == 0,

        "Fleet limit respected":
            solution.used_bus_count <= len(fleet),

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
                == len(scenario["locations"]) - 1
                for route in solution.routes
            ),

        "Positive route distances":
            all(
                route.distance_km > 0
                for route in solution.routes
            ),

        "Non-negative ride times":
            all(
                journey.ride_time_minutes >= 0
                for journey in journeys
            ),

        "Ride time violations correctly recorded":
            all(
                journey.within_ride_time_limit
                == (
                    journey.ride_time_minutes
                    <= journey.max_allowed_ride_time_minutes
                    + 1e-9
                )
                for journey in journeys
            ),

        "Correct total student demand":
            sum(
                route.total_demand
                for route in solution.routes
            ) == int(students["demand"].sum()),
    }

    print("\n===== BASELINE SERVICE QUALITY =====")

    print(
        "Student coverage:",
        f"{solution.assigned_student_count / len(students) * 100:.2f}%",
    )

    print(
        "Students within ride time limit:",
        len(journeys) - len(ride_violations),
    )

    print(
        "Students exceeding ride time limit:",
        len(ride_violations),
    )

    print(
        "Ride time violation rate:",
        f"{len(ride_violations) / len(students) * 100:.2f}%",
    )

    print(
        "Complete student coverage:",
        solution.assigned_student_count == len(students),
    )

    print(
        "Operationally feasible:",
        solution.is_feasible,
    )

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
        output_prefix="basic_baseline",
    )

    print("\n===== SAVED FILES =====")

    for path in files.values():
        print(path)

    if not all(checks.values()):

        raise RuntimeError(
            "Basic baseline validation failed."
        )

    print(
        "\nBasic baseline generation "
        "completed successfully."
    )

    if not solution.is_feasible:

        print(
            "Note: Complete coverage does not imply "
            "operational feasibility."
        )


if __name__ == "__main__":

    main()
