import numpy as np
import pandas as pd

from src.routing.matrix_cache import (
    get_master_matrices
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


def build_shared_scenario(students):

    students = students.copy().reset_index(drop=True)

    if students.empty:
        raise ValueError("Student dataset is empty.")

    if not students["student_id"].is_unique:
        raise ValueError("Duplicate student IDs.")

    required_columns = [
        "student_id",
        "pickup_location_id",
        "pickup_node_id",
        "demand",
        "pickup_service_seconds",
        "max_ride_time_minutes"
    ]

    missing = set(required_columns) - set(students.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if students[required_columns].isna().any().any():
        raise ValueError("Missing routing values.")

    if not students["demand"].eq(1).all():
        raise ValueError("Each student must require one seat.")

    if not np.isfinite(
        students["pickup_service_seconds"]
    ).all():
        raise ValueError("Invalid service times.")

    if not students["pickup_service_seconds"].ge(0).all():
        raise ValueError("Negative service times.")

    if not np.isfinite(
        students["max_ride_time_minutes"]
    ).all():
        raise ValueError("Invalid ride limits.")

    if not students["max_ride_time_minutes"].gt(0).all():
        raise ValueError("Ride limits must be positive.")

    master = get_master_matrices()

    master_locations = master["locations"]

    depot = master_locations.loc[
        master_locations["location_type"] == "depot"
    ]

    school = master_locations.loc[
        master_locations["location_type"] == "school"
    ]

    if len(depot) != 1 or len(school) != 1:
        raise ValueError(
            "Exactly one depot and one school required."
        )

    rows = []

    stop_members = {}

    def terminal_row(location):

        row = location.to_dict()

        row.update({
            "student_id": "",
            "student_ids": [],
            "student_count": 0,
            "demand": 0,
            "service_seconds": 0.0,
            "max_ride_time_minutes": 0.0,
            "assigned_pickup_type": "Terminal"
        })

        return row

    rows.append(
        terminal_row(depot.iloc[0])
    )

    for location_id, group in students.groupby(
        "pickup_location_id",
        sort=False
    ):

        matches = master_locations.loc[
            master_locations["location_id"] == location_id
        ]

        if len(matches) != 1:
            raise ValueError(
                f"Unknown pickup location: {location_id}"
            )

        location = matches.iloc[0]

        if location["location_type"] != "pickup":
            raise ValueError(
                f"Invalid pickup type: {location_id}"
            )

        if not group["pickup_node_id"].eq(
            location["node_id"]
        ).all():
            raise ValueError(
                f"Pickup node mismatch: {location_id}"
            )

        student_ids = group["student_id"].tolist()

        demand = int(group["demand"].sum())

        service_seconds = float(
            group["pickup_service_seconds"].sum()
        )

        # Use the strictest ride limit at each stop.

        ride_limit = float(
            group["max_ride_time_minutes"].min()
        )

        matrix_index = len(rows)

        row = location.to_dict()

        row.update({

            "student_id": student_ids[0],

            "student_ids": student_ids,

            "student_count": len(group),

            "demand": demand,

            "service_seconds": service_seconds,

            "max_ride_time_minutes": ride_limit,

            "assigned_pickup_type": (
                "Shared" if len(group) > 1
                else "Individual"
            )
        })

        rows.append(row)

        stop_members[matrix_index] = (
            group.to_dict("records")
        )

    rows.append(
        terminal_row(school.iloc[0])
    )

    locations = pd.DataFrame(rows)

    locations.insert(
        0,
        "matrix_index",
        range(len(locations))
    )

    if not locations["node_id"].is_unique:
        raise ValueError("Duplicate routing nodes.")

    master_indices = [

        master["location_index"][location_id]

        for location_id in locations["location_id"]
    ]

    distance_matrix = master[
        "distance_matrix"
    ][np.ix_(master_indices, master_indices)].copy()

    time_matrix = master[
        "time_matrix"
    ][np.ix_(master_indices, master_indices)].copy()

    return {

        "locations": locations,

        "distance_matrix_m": distance_matrix,

        "travel_time_matrix_seconds": time_matrix,

        "master_indices": master_indices,

        "student_count": len(students),

        "pickup_count": len(locations) - 2,

        "stop_members": stop_members,

        "students": students,

        "shared_pickup_enabled": bool(
            locations["student_count"].gt(1).any()
        )
    }


def validate_shared_scenario(scenario):

    locations = scenario["locations"]

    students = scenario["students"]

    pickups = locations.loc[
        locations["location_type"] == "pickup"
    ]

    distance = scenario["distance_matrix_m"]

    travel_time = scenario[
        "travel_time_matrix_seconds"
    ]

    location_count = len(locations)

    members = [

        member

        for group in scenario["stop_members"].values()

        for member in group
    ]

    member_ids = [
        member["student_id"]
        for member in members
    ]

    return {

        "Depot is first":
            locations.iloc[0]["location_type"] == "depot",

        "School is last":
            locations.iloc[-1]["location_type"] == "school",

        "Unique routing nodes":
            locations["node_id"].is_unique,

        "Unique location IDs":
            locations["location_id"].is_unique,

        "Correct pickup count":
            len(pickups) == scenario["pickup_count"],

        "Correct student count":
            scenario["student_count"] == len(students),

        "Student demand preserved":
            pickups["demand"].sum()
            == students["demand"].sum(),

        "Boarding time preserved":
            np.isclose(
                pickups["service_seconds"].sum(),
                students["pickup_service_seconds"].sum()
            ),

        "All students represented":
            set(member_ids) == set(students["student_id"]),

        "No duplicate student memberships":
            len(member_ids) == len(set(member_ids)),

        "Stop membership counts correct":
            all(
                len(group)
                == locations.iloc[index]["student_count"]

                for index, group
                in scenario["stop_members"].items()
            ),

        "Stop demands correct":
            all(
                sum(member["demand"] for member in group)
                == locations.iloc[index]["demand"]

                for index, group
                in scenario["stop_members"].items()
            ),

        "Stop service times correct":
            all(
                np.isclose(
                    sum(
                        member["pickup_service_seconds"]
                        for member in group
                    ),
                    locations.iloc[index]["service_seconds"]
                )

                for index, group
                in scenario["stop_members"].items()
            ),

        "Ride limits preserved conservatively":
            all(
                min(
                    member["max_ride_time_minutes"]
                    for member in group
                )
                == locations.iloc[index][
                    "max_ride_time_minutes"
                ]

                for index, group
                in scenario["stop_members"].items()
            ),

        "Distance matrix shape correct":
            distance.shape == (
                location_count, location_count
            ),

        "Time matrix shape correct":
            travel_time.shape == (
                location_count, location_count
            ),

        "Distance values valid":
            np.isfinite(distance).all()
            and (distance >= 0).all(),

        "Travel time values valid":
            np.isfinite(travel_time).all()
            and (travel_time >= 0).all(),

        "Distance diagonal is zero":
            np.allclose(np.diag(distance), 0),

        "Time diagonal is zero":
            np.allclose(np.diag(travel_time), 0)
    }


def main():

    print("=" * 65)
    print("MULTI-STUDENT ROUTING DATA MODEL")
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

    total_checks = 0
    passed_checks = 0

    for mode in ["individual", "hybrid"]:

        print(f"\n===== {mode.upper()} SCENARIO =====")

        assigned = assign_shared_pickups(
            students,
            mode=mode,
            max_walking_distance_m=300,
            max_students_per_stop=5
        )

        scenario = build_shared_scenario(
            assigned
        )

        locations = scenario["locations"]

        print(f"Students: {scenario['student_count']}")

        print(f"Pickup stops: {scenario['pickup_count']}")

        print(f"Routing locations: {len(locations)}")

        print(
            "Distance matrix:",
            scenario["distance_matrix_m"].shape
        )

        print(
            "Travel time matrix:",
            scenario["travel_time_matrix_seconds"].shape
        )

        print(f"Total demand: {locations['demand'].sum()}")

        print(
            "Total boarding time:",
            locations["service_seconds"].sum(),
            "seconds"
        )

        shared = locations.loc[
            locations["student_count"] > 1
        ]

        if not shared.empty:

            print("\nShared stop details:")

            print(
                shared[
                    [
                        "location_id",
                        "student_count",
                        "demand",
                        "service_seconds"
                    ]
                ].to_string(index=False)
            )

        checks = validate_shared_scenario(
            scenario
        )

        print("\n===== VALIDATION =====")

        for name, passed in checks.items():

            status = "PASS" if passed else "FAIL"

            print(f"[{status}] {name}")

        total_checks += len(checks)

        passed_checks += sum(checks.values())

        if not all(checks.values()):

            raise RuntimeError(
                f"{mode} scenario validation failed."
            )

    print("\n===== FINAL SUMMARY =====")

    print(f"Total checks: {total_checks}")

    print(f"Passed: {passed_checks}")

    print(f"Failed: {total_checks - passed_checks}")

    print("\nMULTI-STUDENT ROUTING MODEL READY")


if __name__ == "__main__":
    main()