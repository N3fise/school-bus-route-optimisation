
import time

import numpy as np

from sklearn.cluster import KMeans
from scipy.optimize import linear_sum_assignment

from src.optimisation.route_evaluator import (
    evaluate_route,
    build_default_fleet,
)

from src.optimisation.baseline import (
    build_routing_solution,
    print_solution,
    save_solution,
)

from src.routing.routing_data import (
    load_config,
    load_default_students,
)

from src.routing.matrix_cache import (
    get_scenario_matrices,
)


def find_initial_solution(
    scenario,
    fleet,
    target_arrival_time="06:50",
    bell_time="07:00",
    attempts=100,
):

    started = time.perf_counter()

    locations = scenario["locations"]

    distances = scenario["distance_matrix_m"]

    travel_times = scenario[
        "travel_time_matrix_seconds"
    ]

    service = locations[
        "service_seconds"
    ].to_numpy(dtype=float)

    limits = locations[
        "max_ride_time_minutes"
    ].to_numpy(dtype=float) * 60

    demands = locations[
        "demand"
    ].to_numpy(dtype=int)

    school = len(locations) - 1

    pickups = np.arange(1, school)

    bus_count = len(fleet)

    if bus_count == 0:
        return None

    if demands.sum() > sum(
        bus.capacity for bus in fleet
    ):
        return None

    if not np.all(demands[pickups] == 1):
        raise ValueError(
            "Initial clustering currently "
            "requires unit student demand."
        )

    coordinates = locations.iloc[
    pickups
    ][
    ["latitude", "longitude"]
    ].to_numpy(dtype=float, copy=True)

    coordinates[:, 1] *= np.cos(
        np.radians(
            coordinates[:, 0].mean()
        )
    )

    rng = np.random.default_rng(42)

    best_solution = None

    def route_score(sequence):

        nodes = np.asarray(
            [0] + list(sequence) + [school],
            dtype=int,
        )

        leg_times = (
            travel_times[
                nodes[:-1], nodes[1:]
            ]
            + service[nodes[:-1]]
        )

        remaining = np.cumsum(
            leg_times[::-1]
        )[::-1]

        ride_times = (
            remaining[1:]
            - service[nodes[1:-1]]
        )

        excess = np.maximum(
            ride_times - limits[nodes[1:-1]],
            0,
        )

        distance = distances[
            nodes[:-1], nodes[1:]
        ].sum()

        return (
            float(excess.sum()) * 10000
            + float(distance)
        )

    def nearest_route(group, reverse=False):

        remaining = set(
            int(node) for node in group
        )

        sequence = []

        current = school if reverse else 0

        while remaining:

            if reverse:

                selected = min(
                    remaining,
                    key=lambda node: (
                        distances[node, current],
                        node,
                    ),
                )

            else:

                selected = min(
                    remaining,
                    key=lambda node: (
                        distances[current, node],
                        node,
                    ),
                )

            sequence.append(selected)

            remaining.remove(selected)

            current = selected

        if reverse:
            sequence.reverse()

        return sequence

    def improve_route(sequence):

        sequence = list(sequence)

        best_score = route_score(sequence)

        for _ in range(8):

            improved = False

            for i in range(len(sequence) - 1):

                for j in range(
                    i + 1, len(sequence)
                ):

                    candidate = (
                        sequence[:i]
                        + sequence[i:j + 1][::-1]
                        + sequence[j + 1:]
                    )

                    score = route_score(candidate)

                    if score + 1e-6 < best_score:

                        sequence = candidate

                        best_score = score

                        improved = True

            if not improved:
                break

        return sequence

    def make_groups(attempt):

        active_count = min(
            bus_count,
            len(pickups),
        )

        if attempt % 2 == 0:

            # Geographic K-Means clustering.

            model = KMeans(
                n_clusters=active_count,
                n_init=5,
                random_state=attempt + 42,
            )

            model.fit(coordinates)

            centers = model.cluster_centers_

        else:

            # Alternative spatial cluster centres.

            chosen = rng.choice(
                len(coordinates),
                size=active_count,
                replace=False,
            )

            centers = coordinates[chosen]

        # Capacity-aware assignment to clusters.

        slot_owners = []

        for bus_index in range(active_count):

            slot_owners.extend(
                [bus_index]
                * fleet[bus_index].capacity
            )

        if len(slot_owners) < len(pickups):
            return None

        slot_owners = np.asarray(
            slot_owners,
            dtype=int,
        )

        delta = (
            coordinates[:, None, :]
            - centers[None, :, :]
        )

        costs = np.sum(
            delta ** 2,
            axis=2,
        )

        # Encourage more balanced routes
        # without exceeding vehicle capacity.

        slot_penalties = []

        for bus_index in range(active_count):

            capacity = fleet[
                bus_index
            ].capacity

            slot_penalties.extend(
                np.arange(capacity) ** 2
                * 0.0000002
                * (1 + attempt % 5)
            )

        assignment_costs = (
            costs[:, slot_owners]
            + np.asarray(slot_penalties)[None, :]
        )

        rows, columns = linear_sum_assignment(
            assignment_costs
        )

        groups = [
            [] for _ in fleet
        ]

        for row, column in zip(rows, columns):

            owner = slot_owners[column]

            groups[owner].append(
                int(pickups[row])
            )

        return groups

    for attempt in range(attempts):

        groups = make_groups(attempt)

        if groups is None:
            continue

        routes = []

        for bus, group in zip(fleet, groups):

            if not group:
                continue

            forward = improve_route(
                nearest_route(group)
            )

            backward = improve_route(
                nearest_route(
                    group,
                    reverse=True,
                )
            )

            sequence = min(
                [forward, backward],
                key=route_score,
            )

            route = evaluate_route(
                stop_sequence=(
                    [0] + sequence + [school]
                ),
                bus=bus,
                scenario=scenario,
                target_arrival_time=(
                    target_arrival_time
                ),
                bell_time=bell_time,
                route_id=f"INITIAL-{bus.bus_id}",
            )

            routes.append(route)

        solution = build_routing_solution(
            algorithm=(
                "Geographical Clustering "
                "+ Local Search"
            ),
            routes=routes,
            fleet=fleet,
            scenario=scenario,
            computation_time_seconds=(
                time.perf_counter() - started
            ),
        )

        if solution.is_feasible:

            print(
                f"[SUCCESS] Attempt {attempt + 1} | "
                f"{solution.assigned_student_count} "
                f"students | "
                f"{solution.total_distance_km:.3f} km | "
                f"Max ride: "
                f"{solution.max_student_ride_time_minutes:.2f} min"
            )

            return solution

        violation_count = sum(
            not journey.within_ride_time_limit
            for route in solution.routes
            for journey in route.student_journeys
        )

        if attempt % 5 == 0:

            print(
                f"Attempt {attempt + 1}/{attempts} | "
                f"Ride violations: {violation_count} | "
                f"Max ride: "
                f"{solution.max_student_ride_time_minutes:.2f} min",
                flush=True,
            )

        if (
            best_solution is None
            or solution.max_student_ride_time_minutes
            < best_solution.max_student_ride_time_minutes
        ):

            best_solution = solution

    if best_solution is not None:

        best_solution.computation_time_seconds = (
            time.perf_counter() - started
        )

    return best_solution


def main():

    print("=" * 70)
    print("GEOGRAPHICAL INITIAL SOLUTION")
    print("=" * 70)

    config = load_config()

    students = load_default_students()

    scenario = get_scenario_matrices(
        students
    )

    fleet = build_default_fleet(config)

    print("Students:", len(students))
    print("Buses:", len(fleet))
    print("Maximum attempts: 100")

    solution = find_initial_solution(
        scenario=scenario,
        fleet=fleet,
        target_arrival_time=config["school"][
            "target_arrival_time"
        ],
        bell_time=config["school"][
            "bell_time"
        ],
        attempts=100,
    )

    if solution is None:

        print("No initial solution generated.")

        return

    print_solution(solution)

    files = save_solution(
        solution,
        output_prefix="initial",
    )

    print("\n===== SAVED FILES =====")

    for path in files.values():
        print(path)

    if solution.is_feasible:

        print(
            "\nFeasible initial solution ready "
            "for OR-Tools warm start."
        )

    else:

        print(
            "\nNo feasible initial solution found. "
            "Best attempted solution saved."
        )


if __name__ == "__main__":

    main()
