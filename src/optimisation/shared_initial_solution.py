import time

import numpy as np

from sklearn.cluster import KMeans

from src.optimisation.route_evaluator import (
    clock_to_seconds
)


def find_shared_initial_routes(
    scenario,
    fleet,
    target_arrival_time="06:50",
    attempts=150,
    random_seed=42
):

    started = time.perf_counter()

    locations = scenario["locations"]

    distance = scenario["distance_matrix_m"]

    travel = scenario["travel_time_matrix_seconds"]

    demands = locations["demand"].to_numpy(
        dtype=int
    )

    service = locations["service_seconds"].to_numpy(
        dtype=float
    )

    limits = locations[
        "max_ride_time_minutes"
    ].to_numpy(dtype=float) * 60

    capacities = np.array(
        [bus.capacity for bus in fleet],
        dtype=int
    )

    depot = 0

    school = len(locations) - 1

    pickups = list(range(1, school))

    bus_count = len(fleet)

    target_seconds = clock_to_seconds(
        target_arrival_time
    )

    if not fleet or not pickups:
        return None

    if sum(capacities) < sum(demands):
        return None

    if max(demands) > max(capacities):
        return None

    rng = np.random.default_rng(
        random_seed
    )

    coordinates = locations.iloc[
        pickups
    ][
        ["latitude", "longitude"]
    ].to_numpy(
        dtype=float,
        copy=True
    )

    coordinates[:, 1] *= np.cos(
        np.radians(
            coordinates[:, 0].mean()
        )
    )

    coordinates *= 111000

    coordinate_map = {
        node: coordinates[index]
        for index, node in enumerate(pickups)
    }

    def route_metrics(sequence):

        if not sequence:
            return 0.0, 0.0, 0.0, 0.0

        full = [depot] + list(sequence) + [school]

        origins = np.array(full[:-1])

        destinations = np.array(full[1:])

        leg_times = (
            travel[origins, destinations]
            + service[origins]
        )

        remaining_times = np.cumsum(
            leg_times[::-1]
        )[::-1]

        nodes = np.array(sequence)

        ride_times = (
            remaining_times[1:]
            - service[nodes]
        )

        excess = np.maximum(
            ride_times - limits[nodes],
            0
        )

        route_distance = float(
            distance[origins, destinations].sum()
        )

        max_ride = float(
            ride_times.max()
        )

        operation_time = float(
            leg_times.sum()
        )

        departure_violation = max(
            operation_time - target_seconds,
            0
        )

        total_violation = float(
            excess.sum()
        ) + departure_violation

        return (
            route_distance,
            total_violation,
            max_ride,
            operation_time
        )

    def route_score(sequence):

        route_distance, violation, _, _ = (
            route_metrics(sequence)
        )

        return (
            violation * 10000
            + route_distance
        )

    def nearest_route(group, reverse=False):

        remaining = set(group)

        sequence = []

        current = school if reverse else depot

        while remaining:

            if reverse:

                selected = min(
                    remaining,
                    key=lambda node: (
                        distance[node, current],
                        node
                    )
                )

            else:

                selected = min(
                    remaining,
                    key=lambda node: (
                        distance[current, node],
                        node
                    )
                )

            sequence.append(selected)

            remaining.remove(selected)

            current = selected

        if reverse:
            sequence.reverse()

        return sequence

    def improve_route(sequence, passes=8):

        best = list(sequence)

        best_score = route_score(best)

        for _ in range(passes):

            improved = False

            for i in range(len(best) - 1):

                for j in range(i + 1, len(best)):

                    candidate = (

                        best[:i]

                        + best[i:j + 1][::-1]

                        + best[j + 1:]
                    )

                    score = route_score(
                        candidate
                    )

                    if score < best_score - 1e-8:

                        best = candidate

                        best_score = score

                        improved = True

            if not improved:
                break

        return best

    def create_groups(attempt):

        active_count = min(
            bus_count,
            len(pickups)
        )

        if attempt % 3 != 0:

            model = KMeans(
                n_clusters=active_count,
                n_init=5,
                random_state=random_seed + attempt
            )

            model.fit(
                coordinates,
                sample_weight=demands[pickups]
            )

            centers = model.cluster_centers_

        else:

            selected = rng.choice(
                len(pickups),
                size=active_count,
                replace=False
            )

            centers = coordinates[selected]

        groups = [
            [] for _ in range(bus_count)
        ]

        loads = np.zeros(
            bus_count,
            dtype=int
        )

        active_buses = sorted(
            range(bus_count),
            key=lambda index: (
                -capacities[index],
                index
            )
        )[:active_count]

        if attempt % 2 == 0:

            rng.shuffle(active_buses)

        center_map = {
            bus_index: centers[position]

            for position, bus_index
            in enumerate(active_buses)
        }

        # Assign larger pickup groups first.
        # This prevents multi-student stops
        # from being split between buses.

        priorities = []

        for node in pickups:

            center_distances = sorted(
                float(
                    np.linalg.norm(
                        coordinate_map[node] - center
                    )
                )
                for center in centers
            )

            regret = (
                center_distances[1]
                - center_distances[0]

                if len(center_distances) > 1

                else 0.0
            )

            priorities.append(
                (
                    node,
                    demands[node],
                    regret + rng.uniform(0, 100)
                )
            )

        priorities.sort(
            key=lambda item: (
                -item[1],
                -item[2]
            )
        )

        balance_weight = (
            200 + (attempt % 10) * 150
        )

        for node, demand, _ in priorities:

            available = [

                bus_index

                for bus_index in active_buses

                if (
                    loads[bus_index] + demand
                    <= capacities[bus_index]
                )
            ]

            if not available:
                return None

            def assignment_cost(bus_index):

                geographic_cost = float(
                    np.linalg.norm(
                        coordinate_map[node]
                        - center_map[bus_index]
                    )
                )

                occupancy = (
                    loads[bus_index] + demand
                ) / capacities[bus_index]

                balance_cost = (
                    balance_weight
                    * occupancy ** 2
                )

                return (
                    geographic_cost + balance_cost
                )

            selected_bus = min(
                available,
                key=assignment_cost
            )

            groups[selected_bus].append(node)

            loads[selected_bus] += demand

        return groups

    best_violation = float("inf")

    print(
        "Searching for weighted initial solution...",
        flush=True
    )

    for attempt in range(1, attempts + 1):

        groups = create_groups(attempt)

        if groups is None:
            continue

        routes = []

        for group in groups:

            if not group:

                routes.append([])

                continue

            forward = improve_route(
                nearest_route(group)
            )

            backward = improve_route(
                nearest_route(
                    group,
                    reverse=True
                )
            )

            selected = min(
                [forward, backward],
                key=route_score
            )

            routes.append(selected)

        # Verify every pickup is visited exactly once.

        visited = [
            node
            for route in routes
            for node in route
        ]

        if sorted(visited) != sorted(pickups):
            continue

        # Verify weighted bus capacities.

        if any(
            sum(demands[node] for node in route)
            > capacities[index]

            for index, route in enumerate(routes)
        ):
            continue

        metrics = [
            route_metrics(route)
            for route in routes
        ]

        total_distance = sum(
            item[0] for item in metrics
        )

        total_violation = sum(
            item[1] for item in metrics
        )

        maximum_ride = max(
            item[2] for item in metrics
        )

        best_violation = min(
            best_violation,
            total_violation
        )

        if total_violation <= 1e-8:

            print(
                f"Attempt {attempt}: SUCCESS"
            )

            print(
                f"Initial distance: "
                f"{total_distance / 1000:.3f} km"
            )

            print(
                f"Maximum ride: "
                f"{maximum_ride / 60:.2f} min"
            )

            print(
                f"Initial solution runtime: "
                f"{time.perf_counter() - started:.2f}s"
            )

            return routes

        if attempt % 5 == 0:

            print(
                f"Attempt {attempt}/{attempts} | "
                f"Ride/schedule violation: "
                f"{total_violation / 60:.2f} min | "
                f"Max ride: "
                f"{maximum_ride / 60:.2f} min",
                flush=True
            )

    print(
        "No feasible weighted initial solution found."
    )

    print(
        f"Best violation: "
        f"{best_violation / 60:.2f} min"
    )

    return None


def main():

    from src.routing.routing_data import (
        load_config
    )

    from src.routing.shared_routing_data import (
        build_shared_scenario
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
        build_default_fleet
    )

    from src.optimisation.shared_solver import (
        evaluate_shared_route,
        build_shared_solution,
        validate_shared_solution
    )

    print("=" * 65)
    print("WEIGHTED SHARED PICKUP INITIAL SOLUTION")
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

    target = config["school"][
        "target_arrival_time"
    ]

    bell = config["school"]["bell_time"]

    started = time.perf_counter()

    initial_routes = find_shared_initial_routes(
        scenario=scenario,
        fleet=fleet,
        target_arrival_time=target,
        attempts=150
    )

    if initial_routes is None:

        print(
            "\nINITIAL SOLUTION NOT FOUND"
        )

        return

    school = len(
        scenario["locations"]
    ) - 1

    routes = []

    for index, sequence in enumerate(initial_routes):

        if not sequence:
            continue

        route = evaluate_shared_route(
            stop_sequence=[0] + sequence + [school],
            bus=fleet[index],
            scenario=scenario,
            target_arrival_time=target,
            bell_time=bell,
            route_id=f"INITIAL-{index + 1:03d}"
        )

        routes.append(route)

    solution = build_shared_solution(
        scenario=scenario,
        fleet=fleet,
        routes=routes,
        elapsed=time.perf_counter() - started
    )

    print("\n===== INITIAL SOLUTION RESULTS =====")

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
        f"Mean ride: "
        f"{solution.mean_student_ride_time_minutes:.2f} min"
    )

    print(
        f"Maximum ride: "
        f"{solution.max_student_ride_time_minutes:.2f} min"
    )

    print(f"Feasible: {solution.is_feasible}")

    print("\n===== BUS ASSIGNMENTS =====")

    for route in routes:

        print(
            f"{route.bus_id} | "
            f"Students: {route.student_count} | "
            f"Stops: {len(route.stop_sequence) - 2} | "
            f"Capacity: {route.bus_capacity} | "
            f"Max ride: "
            f"{route.max_ride_time_minutes:.2f} min"
        )

    checks = validate_shared_solution(
        solution,
        scenario,
        fleet
    )

    checks.update({

        "All students assigned":
            solution.assigned_student_count
            == scenario["student_count"],

        "No unassigned students":
            not solution.unassigned_students,

        "Operationally feasible":
            solution.is_feasible,

        "All individual ride limits respected":
            all(
                journey.within_ride_time_limit
                for route in routes
                for journey in route.student_journeys
            )
    })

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
            "Initial solution validation failed."
        )

    print("\nWEIGHTED INITIAL SOLUTION READY")


if __name__ == "__main__":
    main()