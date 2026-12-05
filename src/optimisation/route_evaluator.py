import math
import numpy as np

from src.optimisation.route_models import (
    BusSpec,
    BusRoute,
    StudentJourney,
)

from src.routing.routing_data import (
    load_config,
    load_default_students,
)

from src.routing.matrix_cache import (
    get_scenario_matrices,
)


def clock_to_seconds(value):

    hours, minutes = map(int, value.split(":"))

    if not (0 <= hours < 24 and 0 <= minutes < 60):
        raise ValueError("Invalid clock time.")

    return hours * 3600 + minutes * 60


def seconds_to_clock(value):

    value = int(math.floor(value))

    sign = "-" if value < 0 else ""

    value = abs(value)

    hours = value // 3600
    minutes = (value % 3600) // 60
    seconds = value % 60

    return (
        f"{sign}{hours:02d}:"
        f"{minutes:02d}:{seconds:02d}"
    )


def build_default_fleet(config):

    fleet_config = config["fleet"]

    bus_count = int(
        fleet_config["default_bus_count"]
    )

    capacity = int(
        fleet_config["default_capacity"]
    )

    bus_type = next(
        (
            item
            for item in fleet_config["bus_types"]
            if item["capacity"] == capacity
        ),
        None,
    )

    if bus_type is None:
        raise ValueError("No matching bus type.")

    return [
        BusSpec(
            bus_id=f"BUS-{i + 1:03d}",
            capacity=capacity,
            bus_type=bus_type["name"],
            fuel_consumption_l_per_100km=(
                bus_type["fuel_consumption_l_per_100km"]
            ),
        )
        for i in range(bus_count)
    ]


def evaluate_route(
    stop_sequence,
    bus,
    scenario,
    target_arrival_time="06:50",
    bell_time="07:00",
    route_id=None,
):

    locations = scenario["locations"]

    distance_matrix = scenario[
        "distance_matrix_m"
    ]

    time_matrix = scenario[
        "travel_time_matrix_seconds"
    ]

    count = len(locations)

    if distance_matrix.shape != (count, count):
        raise ValueError("Invalid distance matrix shape.")

    if time_matrix.shape != (count, count):
        raise ValueError("Invalid time matrix shape.")

    stops = list(stop_sequence)

    if len(stops) < 3:
        raise ValueError(
            "A used route must contain at least one pickup."
        )

    if any(
        not isinstance(i, (int, np.integer))
        or i < 0
        or i >= count
        for i in stops
    ):
        raise ValueError("Invalid matrix index.")

    stops = [int(i) for i in stops]

    if stops[0] != 0:
        raise ValueError("Route must start at depot.")

    if stops[-1] != count - 1:
        raise ValueError("Route must end at school.")

    pickups = stops[1:-1]

    if len(pickups) != len(set(pickups)):
        raise ValueError("Duplicate pickup in route.")

    if any(
        locations.iloc[i]["location_type"] != "pickup"
        for i in pickups
    ):
        raise ValueError("Invalid intermediate stop.")

    # -----------------------------------------
    # 1. Capacity
    # -----------------------------------------

    total_demand = int(
        locations.iloc[pickups]["demand"].sum()
    )

    violations = []

    if total_demand > bus.capacity:

        violations.append(
            f"Capacity exceeded: "
            f"{total_demand}/{bus.capacity}"
        )

    # -----------------------------------------
    # 2. Distance and driving time
    # -----------------------------------------

    total_distance_m = 0.0
    total_driving_seconds = 0.0
    total_service_seconds = 0.0

    elapsed_seconds = 0.0

    pickup_records = []

    for origin, destination in zip(
        stops[:-1],
        stops[1:],
    ):

        leg_distance = float(
            distance_matrix[origin, destination]
        )

        leg_time = float(
            time_matrix[origin, destination]
        )

        if (
            not math.isfinite(leg_distance)
            or not math.isfinite(leg_time)
            or leg_distance < 0
            or leg_time < 0
        ):

            raise ValueError("Invalid route leg.")

        total_distance_m += leg_distance
        total_driving_seconds += leg_time

        elapsed_seconds += leg_time

        row = locations.iloc[destination]

        if row["location_type"] == "pickup":

            pickup_arrival = elapsed_seconds

            service_seconds = float(
                row["service_seconds"]
            )

            if (
                not math.isfinite(service_seconds)
                or service_seconds < 0
            ):
                raise ValueError(
                    "Invalid pickup service time."
                )

            elapsed_seconds += service_seconds

            total_service_seconds += service_seconds

            pickup_records.append({
                "matrix_index": destination,
                "pickup_arrival": pickup_arrival,
                "pickup_departure": elapsed_seconds,
            })

    operation_seconds = elapsed_seconds

    # -----------------------------------------
    # 3. Arrival and departure schedule
    # -----------------------------------------

    arrival_seconds = clock_to_seconds(
        target_arrival_time
    )

    bell_seconds = clock_to_seconds(
        bell_time
    )

    departure_seconds = (
        arrival_seconds - operation_seconds
    )

    if arrival_seconds >= bell_seconds:

        violations.append(
            "School arrival must be before bell time."
        )

    if departure_seconds < 0:

        violations.append(
            "Route requires departure before midnight."
        )

    # -----------------------------------------
    # 4. Individual student ride times
    # -----------------------------------------

    journeys = []

    for order, record in enumerate(
        pickup_records,
        start=1,
    ):

        index = record["matrix_index"]

        row = locations.iloc[index]

        ride_minutes = (
            operation_seconds
            - record["pickup_departure"]
        ) / 60

        max_allowed = float(
            row["max_ride_time_minutes"]
        )

        if (
            not math.isfinite(max_allowed)
            or max_allowed <= 0
        ):
            raise ValueError(
                "Invalid maximum ride time."
            )

        direct_minutes = float(
            time_matrix[index, count - 1]
        ) / 60

        within_limit = (
            ride_minutes <= max_allowed + 1e-9
        )

        if not within_limit:

            violations.append(
                f"{row['student_id']}: "
                f"ride time {ride_minutes:.2f} min "
                f"exceeds {max_allowed:.2f} min."
            )

        pickup_arrival_absolute = (
            departure_seconds
            + record["pickup_arrival"]
        )

        pickup_departure_absolute = (
            departure_seconds
            + record["pickup_departure"]
        )

        journeys.append(
            StudentJourney(
                student_id=str(row["student_id"]),

                pickup_location_id=str(
                    row["location_id"]
                ),

                bus_id=bus.bus_id,

                pickup_order=order,

                pickup_arrival_seconds=(
                    pickup_arrival_absolute
                ),

                pickup_departure_seconds=(
                    pickup_departure_absolute
                ),

                school_arrival_seconds=arrival_seconds,

                ride_time_minutes=ride_minutes,

                direct_travel_time_minutes=direct_minutes,

                max_allowed_ride_time_minutes=max_allowed,

                pickup_time=seconds_to_clock(
                    pickup_departure_absolute
                ),

                school_arrival_time=seconds_to_clock(
                    arrival_seconds
                ),

                within_ride_time_limit=within_limit,
            )
        )

    ride_times = [
        item.ride_time_minutes
        for item in journeys
    ]

    # -----------------------------------------
    # 5. Common route result
    # -----------------------------------------

    return BusRoute(

        route_id=route_id or f"ROUTE-{bus.bus_id}",

        bus_id=bus.bus_id,

        bus_type=bus.bus_type,

        bus_capacity=bus.capacity,

        stop_sequence=stops,

        location_sequence=[
            str(locations.iloc[i]["location_id"])
            for i in stops
        ],

        student_count=len(journeys),

        total_demand=total_demand,

        distance_km=total_distance_m / 1000,

        driving_time_minutes=(
            total_driving_seconds / 60
        ),

        pickup_service_minutes=(
            total_service_seconds / 60
        ),

        operation_time_minutes=(
            operation_seconds / 60
        ),

        departure_time=seconds_to_clock(
            departure_seconds
        ),

        arrival_time=seconds_to_clock(
            arrival_seconds
        ),

        mean_ride_time_minutes=float(
            np.mean(ride_times)
        ),

        max_ride_time_minutes=float(
            max(ride_times)
        ),

        occupancy_percent=(
            total_demand / bus.capacity * 100
        ),

        fuel_consumption_l_per_100km=(
            bus.fuel_consumption_l_per_100km
        ),

        is_feasible=not violations,

        violations=violations,

        student_journeys=journeys,
    )


def main():

    print("=" * 70)
    print("COMMON ROUTE EVALUATION ENGINE")
    print("=" * 70)

    config = load_config()

    students = load_default_students()

    scenario = get_scenario_matrices(
        students
    )

    fleet = build_default_fleet(config)

    school_index = len(
        scenario["locations"]
    ) - 1

    target = config["school"][
        "target_arrival_time"
    ]

    bell = config["school"][
        "bell_time"
    ]

    print("\n===== DEFAULT SCENARIO =====")

    print("Students:", len(students))
    print("Available buses:", len(fleet))
    print("Bus capacity:", fleet[0].capacity)
    print("Target arrival:", target)
    print("Bell time:", bell)

    # Five-student demonstration route.
    stops = [
        0, 1, 2, 3, 4, 5, school_index
    ]

    route = evaluate_route(
        stop_sequence=stops,
        bus=fleet[0],
        scenario=scenario,
        target_arrival_time=target,
        bell_time=bell,
        route_id="DEMO-001",
    )

    print("\n===== DEMONSTRATION ROUTE =====")

    for key, value in route.to_dict().items():

        if key == "student_journeys":
            continue

        if isinstance(value, float):
            value = round(value, 4)

        print(f"{key}: {value}")

    print("\n===== STUDENT JOURNEYS =====")

    for student in route.student_journeys:

        print(
            f"{student.student_id} | "
            f"Pickup: {student.pickup_time} | "
            f"Ride: {student.ride_time_minutes:.2f} min | "
            f"Within limit: "
            f"{student.within_ride_time_limit}"
        )

    # -----------------------------------------
    # Validation
    # -----------------------------------------

    distance_matrix = scenario[
        "distance_matrix_m"
    ]

    time_matrix = scenario[
        "travel_time_matrix_seconds"
    ]

    expected_distance = sum(
        distance_matrix[i, j]
        for i, j in zip(stops[:-1], stops[1:])
    ) / 1000

    expected_driving_time = sum(
        time_matrix[i, j]
        for i, j in zip(stops[:-1], stops[1:])
    ) / 60

    expected_service_time = sum(
        float(
            scenario["locations"].iloc[i][
                "service_seconds"
            ]
        )
        for i in stops[1:-1]
    ) / 60

    small_bus = BusSpec(
        bus_id="TEST-BUS",
        capacity=2,
        bus_type="Test Bus",
        fuel_consumption_l_per_100km=20,
    )

    overloaded_route = evaluate_route(
        stops,
        small_bus,
        scenario,
        target,
        bell,
    )

    restricted_scenario = dict(scenario)

    restricted_scenario["locations"] = (
        scenario["locations"].copy()
    )

    restricted_scenario["locations"][
        "max_ride_time_minutes"
    ] = restricted_scenario["locations"][
        "max_ride_time_minutes"
    ].astype(float)

    restricted_scenario["locations"].loc[
        restricted_scenario["locations"][
            "location_type"
        ] == "pickup",
        "max_ride_time_minutes",
    ] = 0.01

    restricted_route = evaluate_route(
        stops,
        fleet[0],
        restricted_scenario,
        target,
        bell,
    )

    late_route = evaluate_route(
        stops,
        fleet[0],
        scenario,
        bell,
        bell,
    )

    checks = {

        "Correct student count":
            route.student_count == 5,

        "Correct total demand":
            route.total_demand == 5,

        "Correct depot":
            route.stop_sequence[0] == 0,

        "Correct school":
            route.stop_sequence[-1] == school_index,

        "Distance matches matrix":
            math.isclose(
                route.distance_km,
                expected_distance,
            ),

        "Driving time matches matrix":
            math.isclose(
                route.driving_time_minutes,
                expected_driving_time,
            ),

        "Correct pickup service time":
            math.isclose(
                route.pickup_service_minutes,
                expected_service_time,
            ),

        "Operation time is consistent":
            math.isclose(
                route.operation_time_minutes,
                route.driving_time_minutes
                + route.pickup_service_minutes,
            ),

        "Correct occupancy":
            math.isclose(
                route.occupancy_percent,
                5 / fleet[0].capacity * 100,
            ),

        "Student journey count correct":
            len(route.student_journeys) == 5,

        "Ride times are non-negative":
            all(
                s.ride_time_minutes >= 0
                for s in route.student_journeys
            ),

        "Ride times decrease along route":
            all(
                a.ride_time_minutes
                >= b.ride_time_minutes
                for a, b in zip(
                    route.student_journeys[:-1],
                    route.student_journeys[1:],
                )
            ),

        "Capacity violation detected":
            not overloaded_route.is_feasible,

        "Ride time violation detected":
            not restricted_route.is_feasible,

        "Late arrival detected":
            not late_route.is_feasible,

        "Demonstration route feasible":
            route.is_feasible,
    }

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

    if not all(checks.values()):

        raise RuntimeError(
            "Route evaluation validation failed."
        )

    print(
        "\nRoute evaluation engine "
        "completed successfully."
    )


if __name__ == "__main__":

    main()