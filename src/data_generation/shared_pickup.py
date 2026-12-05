import math
import time

import numpy as np
import pandas as pd
import networkx as nx
import osmnx as ox

from src.routing.routing_data import load_routing_locations

from src.routing.pedestrian_network import (
    load_pedestrian_network
)

from src.data_generation.generate_students import (
    generate_students
)

from src.data_generation.pickup_preferences import (
    apply_pickup_mode,
    generate_synthetic_preferences
)


def assign_shared_pickups(
    students,
    mode="individual",
    max_walking_distance_m=300,
    max_students_per_stop=5,
    max_snap_distance_m=50
):

    if not 150 <= max_walking_distance_m <= 500:
        raise ValueError(
            "Walking distance must be 150-500 m."
        )

    if not 2 <= max_students_per_stop <= 10:
        raise ValueError(
            "Students per stop must be 2-10."
        )

    result = apply_pickup_mode(
        students,
        mode=mode
    ).reset_index(drop=True)

    if not result["pickup_node_id"].is_unique:
        raise ValueError(
            "Input must contain original individual pickups."
        )

    # Preserve original pickup assignments.

    original_columns = [
        "pickup_location_id",
        "pickup_node_id",
        "pickup_latitude",
        "pickup_longitude",
        "home_to_pickup_distance_m"
    ]

    for column in original_columns:
        result[f"original_{column}"] = result[column]

    result["assigned_pickup_type"] = "Individual"

    result["shared_group_id"] = ""

    result["students_at_stop"] = 1

    result["walking_distance_m"] = np.nan

    result["walking_distance_verified"] = False

    result["assignment_reason"] = np.where(
        result["shared_pickup_eligible"],
        "No suitable shared group",
        "Individual pickup required"
    )

    eligible = result.index[
        result["shared_pickup_eligible"]
    ].tolist()

    # Individual mode does not require the walking graph.

    if len(eligible) < 2:
        return result

    graph = load_pedestrian_network()

    locations = load_routing_locations()

    pickups = locations.loc[
        locations["location_type"] == "pickup"
    ].copy().reset_index(drop=True)

    # Snap all candidate stops in one operation.

    stop_nodes, stop_connectors = (
        ox.distance.nearest_nodes(
            graph,
            X=pickups["longitude"].to_numpy(),
            Y=pickups["latitude"].to_numpy(),
            return_dist=True
        )
    )

    pickups["walk_node"] = stop_nodes

    pickups["connector_m"] = stop_connectors

    # Snap eligible student homes.

    home_nodes, home_connectors = (
        ox.distance.nearest_nodes(
            graph,
            X=result.loc[
                eligible, "home_longitude"
            ].to_numpy(),
            Y=result.loc[
                eligible, "home_latitude"
            ].to_numpy(),
            return_dist=True
        )
    )

    # candidate stop -> student -> walking distance

    candidates = {}

    print(
        f"Evaluating {len(eligible)} eligible students...",
        flush=True
    )

    for position, student_index in enumerate(eligible):

        home_connector = float(
            home_connectors[position]
        )

        if home_connector > max_snap_distance_m:

            result.loc[
                student_index,
                "assignment_reason"
            ] = "Home too far from pedestrian network"

            continue

        remaining_distance = (
            max_walking_distance_m - home_connector
        )

        if remaining_distance < 0:
            continue

        distances = nx.single_source_dijkstra_path_length(
            graph,
            source=int(home_nodes[position]),
            cutoff=remaining_distance,
            weight="length"
        )

        for stop_index, stop in pickups.iterrows():

            stop_connector = float(
                stop["connector_m"]
            )

            if stop_connector > max_snap_distance_m:
                continue

            walk_node = int(stop["walk_node"])

            if walk_node not in distances:
                continue

            walking_distance = (
                home_connector
                + float(distances[walk_node])
                + stop_connector
            )

            if walking_distance > max_walking_distance_m:
                continue

            candidates.setdefault(
                stop_index, {}
            )[student_index] = walking_distance

    # Reserve every original pickup for its owner.
    # A shared group may use an occupied pickup only
    # if its original owner is included in that group.

    original_owners = {
        int(row["pickup_node_id"]): index
        for index, row in result.iterrows()
    }

    remaining = set(eligible)

    used_shared_nodes = set()

    group_number = 0

    while remaining:

        best_group = None

        best_stop = None

        best_score = None

        for stop_index, distances in candidates.items():

            stop = pickups.iloc[stop_index]

            node_id = int(stop["node_id"])

            if node_id in used_shared_nodes:
                continue

            available = [
                index
                for index in distances
                if index in remaining
            ]

            if len(available) < 2:
                continue

            owner = original_owners.get(node_id)

            # Protect original individual stops.

            if owner is not None and owner not in available:
                continue

            available.sort(
                key=lambda index: (
                    distances[index],
                    index
                )
            )

            selected = available[
                :max_students_per_stop
            ]

            if owner is not None and owner not in selected:

                selected[-1] = owner

            if len(selected) < 2:
                continue

            mean_walk = float(
                np.mean([
                    distances[index]
                    for index in selected
                ])
            )

            # First maximise group size.
            # Then minimise mean walking distance.

            score = (
                -len(selected),
                mean_walk,
                stop_index
            )

            if best_score is None or score < best_score:

                best_score = score

                best_group = selected

                best_stop = stop_index

        if best_group is None:
            break

        stop = pickups.iloc[best_stop]

        node_id = int(stop["node_id"])

        group_number += 1

        group_id = f"SHARED-{group_number:03d}"

        for student_index in best_group:

            walking_distance = candidates[
                best_stop
            ][student_index]

            result.loc[
                student_index,
                "pickup_location_id"
            ] = stop["location_id"]

            result.loc[
                student_index,
                "pickup_node_id"
            ] = node_id

            result.loc[
                student_index,
                "pickup_latitude"
            ] = float(stop["latitude"])

            result.loc[
                student_index,
                "pickup_longitude"
            ] = float(stop["longitude"])

            # Preserve the meaning of the original
            # geometric home-to-pickup distance column.

            geometric_distance = ox.distance.great_circle(
                float(result.loc[
                    student_index, "home_latitude"
                ]),
                float(result.loc[
                    student_index, "home_longitude"
                ]),
                float(stop["latitude"]),
                float(stop["longitude"])
            )

            result.loc[
                student_index,
                "home_to_pickup_distance_m"
            ] = float(geometric_distance)

            result.loc[
                student_index,
                "assigned_pickup_type"
            ] = "Shared"

            result.loc[
                student_index,
                "shared_group_id"
            ] = group_id

            result.loc[
                student_index,
                "students_at_stop"
            ] = len(best_group)

            result.loc[
                student_index,
                "walking_distance_m"
            ] = walking_distance

            result.loc[
                student_index,
                "walking_distance_verified"
            ] = True

            result.loc[
                student_index,
                "assignment_reason"
            ] = "Suitable shared pickup assigned"

        remaining.difference_update(best_group)

        used_shared_nodes.add(node_id)

    return result


def calculate_pickup_summary(students):

    shared = students.loc[
        students["assigned_pickup_type"] == "Shared"
    ]

    individual = students.loc[
        students["assigned_pickup_type"] == "Individual"
    ]

    total_students = len(students)

    total_stops = students[
        "pickup_node_id"
    ].nunique()

    return {

        "total_students": total_students,

        "eligible_students": int(
            students["shared_pickup_eligible"].sum()
        ),

        "shared_students": len(shared),

        "individual_students": len(individual),

        "shared_stops": shared[
            "pickup_node_id"
        ].nunique(),

        "individual_stops": individual[
            "pickup_node_id"
        ].nunique(),

        "total_stops": total_stops,

        "stops_saved": total_students - total_stops,

        "stop_reduction_percent": (
            (total_students - total_stops)
            / total_students * 100
            if total_students else 0
        ),

        "mean_shared_walking_distance_m": (
            float(shared["walking_distance_m"].mean())
            if len(shared) else None
        ),

        "max_shared_walking_distance_m": (
            float(shared["walking_distance_m"].max())
            if len(shared) else None
        )
    }


def validate_shared_assignments(
    original,
    assigned,
    max_walking_distance_m=300,
    max_students_per_stop=5
):

    shared = assigned.loc[
        assigned["assigned_pickup_type"] == "Shared"
    ]

    individual = assigned.loc[
        assigned["assigned_pickup_type"] == "Individual"
    ]

    non_consent = assigned.loc[
        ~assigned["shared_pickup_allowed"]
    ]

    stop_sizes = assigned.groupby(
        "pickup_node_id"
    ).size()

    shared_sizes = shared.groupby(
        "pickup_node_id"
    ).size()

    individual_nodes = set(
        individual["pickup_node_id"]
    )

    shared_nodes = set(
        shared["pickup_node_id"]
    )

    valid_nodes = set(
        load_routing_locations()
        .query("location_type == 'pickup'")["node_id"]
    )

    return {

        "Student count preserved":
            len(original) == len(assigned),

        "Student IDs preserved":
            original["student_id"].reset_index(drop=True)
            .equals(assigned["student_id"]),

        "Unique student IDs":
            assigned["student_id"].is_unique,

        "Home coordinates preserved":
            original[
                ["home_latitude", "home_longitude"]
            ].reset_index(drop=True).equals(
                assigned[
                    ["home_latitude", "home_longitude"]
                ]
            ),

        "Only consenting students grouped":
            shared["shared_pickup_allowed"].all(),

        "Only eligible students grouped":
            shared["shared_pickup_eligible"].all(),

        "Non-consenting pickups unchanged":
            non_consent["pickup_node_id"].eq(
                non_consent["original_pickup_node_id"]
            ).all(),

        "Individual pickups unchanged":
            individual["pickup_node_id"].eq(
                individual["original_pickup_node_id"]
            ).all(),

        "Walking distances available":
            shared["walking_distance_m"].notna().all(),

        "Walking distances within limit":
            shared["walking_distance_m"].le(
                max_walking_distance_m + 1e-8
            ).all(),

        "Walking network validation":
            shared["walking_distance_verified"].all(),

        "Maximum group size respected":
            stop_sizes.le(max_students_per_stop).all(),

        "Shared groups contain multiple students":
            shared_sizes.ge(2).all(),

        "Individual and shared stops do not overlap":
            not individual_nodes.intersection(shared_nodes),

        "All pickup nodes valid":
            set(assigned["pickup_node_id"]).issubset(
                valid_nodes
            ),

        "Student demand preserved":
            original["demand"].sum()
            == assigned["demand"].sum(),

        "Ride-time limits preserved":
            original["max_ride_time_minutes"]
            .reset_index(drop=True).equals(
                assigned["max_ride_time_minutes"]
            ),

        "Stop membership counts consistent":
            assigned["students_at_stop"].eq(
                assigned["pickup_node_id"].map(stop_sizes)
            ).all(),

        "Total stops do not increase":
            assigned["pickup_node_id"].nunique()
            <= original["pickup_node_id"].nunique()
    }


def main():

    started = time.perf_counter()

    print("=" * 65)
    print("SHARED PICKUP ASSIGNMENT ENGINE")
    print("=" * 65)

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

    summary = calculate_pickup_summary(
        assigned
    )

    print("\n===== ASSIGNMENT SUMMARY =====")

    for key, value in summary.items():

        if isinstance(value, float):
            print(f"{key}: {value:.2f}")
        else:
            print(f"{key}: {value}")

    shared = assigned.loc[
        assigned["assigned_pickup_type"] == "Shared"
    ]

    print("\n===== SHARED PICKUP GROUPS =====")

    if shared.empty:

        print("No suitable shared groups found.")

    else:

        groups = shared.groupby(
            [
                "shared_group_id",
                "pickup_location_id"
            ]
        ).agg(

            students=("student_id", "count"),

            mean_walk_m=(
                "walking_distance_m", "mean"
            ),

            max_walk_m=(
                "walking_distance_m", "max"
            )

        ).reset_index()

        print(
            groups.round(2).to_string(index=False)
        )

    checks = validate_shared_assignments(
        students,
        assigned,
        max_walking_distance_m=300,
        max_students_per_stop=5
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
            "Shared pickup validation failed."
        )

    from pathlib import Path

    output_dir = (
        Path(__file__).resolve().parents[2]
        / "data"
        / "results"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_dir / "shared_pickup_assignments.csv"
    )

    assigned.to_csv(
        output_path,
        index=False
    )

    print(f"\nSaved to: {output_path}")

    print(
        f"Runtime: "
        f"{time.perf_counter() - started:.2f} seconds"
    )

    print("\nSHARED PICKUP ASSIGNMENT READY")


if __name__ == "__main__":
    main()