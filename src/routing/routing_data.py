import json
import math
from pathlib import Path

import networkx as nx
import osmnx as ox
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[2]

CONFIG_PATH = BASE_DIR / "config" / "scenario.json"
PROCESSED_DIR = BASE_DIR / "data" / "processed"


def load_config():

    with CONFIG_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(file)


def load_road_network():

    config = load_config()

    graph_path = (
        BASE_DIR
        / config["road_network"]["graph_path"]
    )

    if not graph_path.exists():

        raise FileNotFoundError(graph_path)

    G = ox.load_graphml(graph_path)

    if not isinstance(G, nx.MultiDiGraph):

        raise TypeError(
            "Expected a directed MultiDiGraph."
        )

    if G.number_of_nodes() == 0:

        raise ValueError(
            "Road network contains no nodes."
        )

    if G.number_of_edges() == 0:

        raise ValueError(
            "Road network contains no edges."
        )

    if not nx.is_strongly_connected(G):

        raise ValueError(
            "Road network is not strongly connected."
        )

    return G


def validate_edge_attributes(G):

    invalid_length = 0
    invalid_speed = 0
    invalid_travel_time = 0

    inconsistent_travel_time = 0

    def valid_positive(value):

        try:

            value = float(value)

            return (
                math.isfinite(value)
                and value > 0
            )

        except (TypeError, ValueError):

            return False

    for u, v, key, data in G.edges(
        keys=True,
        data=True,
    ):

        length = data.get("length")

        speed = data.get("speed_kph")

        travel_time = data.get("travel_time")

        length_valid = valid_positive(length)

        speed_valid = valid_positive(speed)

        time_valid = valid_positive(travel_time)

        if not length_valid:

            invalid_length += 1

        if not speed_valid:

            invalid_speed += 1

        if not time_valid:

            invalid_travel_time += 1

        if (
            length_valid
            and speed_valid
            and time_valid
        ):

            expected_time = (
                float(length)
                / (float(speed) / 3.6)
            )

            if not math.isclose(
                float(travel_time),
                expected_time,
                rel_tol=0.01,
                abs_tol=0.1,
            ):

                inconsistent_travel_time += 1

    report = {

        "total_edges": G.number_of_edges(),

        "invalid_length_edges": invalid_length,

        "invalid_speed_edges": invalid_speed,

        "invalid_travel_time_edges": (
            invalid_travel_time
        ),

        "inconsistent_travel_time_edges": (
            inconsistent_travel_time
        ),

    }

    report["all_edges_valid"] = (
        invalid_length == 0
        and invalid_speed == 0
        and invalid_travel_time == 0
        and inconsistent_travel_time == 0
    )

    return report


def load_routing_locations():

    config = load_config()

    locations_path = (
        BASE_DIR
        / config["geospatial_data"][
            "routing_locations_path"
        ]
    )

    locations = pd.read_csv(
        locations_path,
        dtype={"node_id": "int64"},
    )

    required_columns = [

        "location_id",

        "location_type",

        "name",

        "node_id",

        "latitude",

        "longitude",

    ]

    if not set(required_columns).issubset(
        locations.columns
    ):

        raise ValueError(
            "Required routing columns are missing."
        )

    if locations[required_columns].isna().any().any():

        raise ValueError(
            "Missing routing location values."
        )

    if not locations["location_id"].is_unique:

        raise ValueError(
            "Duplicate routing location IDs."
        )

    if not locations["node_id"].is_unique:

        raise ValueError(
            "Duplicate routing node IDs."
        )

    if not locations["location_type"].isin(
        ["depot", "school", "pickup"]
    ).all():

        raise ValueError(
            "Invalid routing location type."
        )

    if not locations["latitude"].between(
        -90,
        90,
    ).all():

        raise ValueError(
            "Invalid routing latitude."
        )

    if not locations["longitude"].between(
        -180,
        180,
    ).all():

        raise ValueError(
            "Invalid routing longitude."
        )

    return locations


def load_default_students():

    config = load_config()

    student_path = (
        BASE_DIR
        / config["students"][
            "default_dataset_path"
        ]
    )

    students = pd.read_csv(
        student_path,
        dtype={"pickup_node_id": "int64"},
    )

    if len(students) != config["students"][
        "default_count"
    ]:

        raise ValueError(
            "Default student count mismatch."
        )

    if students.isna().any().any():

        raise ValueError(
            "Missing student values."
        )

    if not students["student_id"].is_unique:

        raise ValueError(
            "Duplicate student IDs."
        )

    return students


def build_scenario_locations(
    students,
    locations,
):

    depot = locations.loc[
        locations["location_type"] == "depot"
    ].copy()

    school = locations.loc[
        locations["location_type"] == "school"
    ].copy()

    pickups = locations.loc[
        locations["location_type"] == "pickup"
    ].copy()

    if len(depot) != 1:

        raise ValueError(
            "Exactly one depot is required."
        )

    if len(school) != 1:

        raise ValueError(
            "Exactly one school is required."
        )

    if not students["pickup_node_id"].is_unique:

        raise ValueError(
            "Individual pickup nodes must be unique."
        )

    pickup_lookup = pickups.set_index(
        "location_id",
        drop=False,
    )

    student_pickup_ids = students[
        "pickup_location_id"
    ].tolist()

    if not set(student_pickup_ids).issubset(
        pickup_lookup.index
    ):

        raise ValueError(
            "Unknown student pickup location."
        )

    selected_pickups = (
        pickup_lookup
        .loc[student_pickup_ids]
        .reset_index(drop=True)
        .copy()
    )

    if not selected_pickups[
        "node_id"
    ].reset_index(drop=True).equals(

        students[
            "pickup_node_id"
        ].reset_index(drop=True)

    ):

        raise ValueError(
            "Student pickup node mapping mismatch."
        )

    depot["student_id"] = ""

    depot["demand"] = 0

    depot["service_seconds"] = 0

    depot["max_ride_time_minutes"] = 0

    selected_pickups["student_id"] = (
        students["student_id"].to_numpy()
    )

    selected_pickups["demand"] = (
        students["demand"].to_numpy()
    )

    selected_pickups["service_seconds"] = (
        students[
            "pickup_service_seconds"
        ].to_numpy()
    )

    selected_pickups["max_ride_time_minutes"] = (
        students[
            "max_ride_time_minutes"
        ].to_numpy()
    )

    school["student_id"] = ""

    school["demand"] = 0

    school["service_seconds"] = 0

    school["max_ride_time_minutes"] = 0

    # Matrix ordering:
    # 0 = depot
    # 1..N = student pickup locations
    # N+1 = school

    scenario_locations = pd.concat(

        [
            depot,
            selected_pickups,
            school,
        ],

        ignore_index=True,

    )

    scenario_locations.insert(

        0,

        "matrix_index",

        range(len(scenario_locations)),

    )

    if len(scenario_locations) != len(students) + 2:

        raise ValueError(
            "Incorrect scenario location count."
        )

    if not scenario_locations["node_id"].is_unique:

        raise ValueError(
            "Duplicate scenario routing nodes."
        )

    return scenario_locations


def validate_scenario_locations(
    G,
    scenario_locations,
    config,
):

    nodes = set(

        scenario_locations[
            "node_id"
        ].astype(int)

    )

    depot_node = int(
        config["depot"]["node_id"]
    )

    school_node = int(
        config["school"]["routing_node_id"]
    )

    depot_reachable = (

        nx.descendants(G, depot_node)
        | {depot_node}

    )

    school_reachable = (

        nx.ancestors(G, school_node)
        | {school_node}

    )

    coordinate_matches = True

    for location in scenario_locations.itertuples(
        index=False
    ):

        node_id = int(location.node_id)

        if node_id not in G:

            coordinate_matches = False

            break

        graph_node = G.nodes[node_id]

        if not math.isclose(
            float(location.latitude),
            float(graph_node["y"]),
            abs_tol=1e-7,
            rel_tol=0,
        ):

            coordinate_matches = False

        if not math.isclose(
            float(location.longitude),
            float(graph_node["x"]),
            abs_tol=1e-7,
            rel_tol=0,
        ):

            coordinate_matches = False

    checks = {

        "All scenario nodes exist in graph": (
            nodes.issubset(G.nodes)
        ),

        "All scenario nodes reachable from depot": (
            nodes.issubset(depot_reachable)
        ),

        "All scenario nodes can reach school": (
            nodes.issubset(school_reachable)
        ),

        "Depot is first matrix location": (
            scenario_locations.iloc[0][
                "location_type"
            ] == "depot"
        ),

        "School is last matrix location": (
            scenario_locations.iloc[-1][
                "location_type"
            ] == "school"
        ),

        "Depot node matches configuration": (
            int(
                scenario_locations.iloc[0][
                    "node_id"
                ]
            ) == depot_node
        ),

        "School node matches configuration": (
            int(
                scenario_locations.iloc[-1][
                    "node_id"
                ]
            ) == school_node
        ),

        "Scenario location IDs are unique": (
            scenario_locations[
                "location_id"
            ].is_unique
        ),

        "Scenario node IDs are unique": (
            scenario_locations[
                "node_id"
            ].is_unique
        ),

        "Matrix indices are sequential": (
            scenario_locations[
                "matrix_index"
            ].tolist()
            == list(range(len(scenario_locations)))
        ),

        "Location coordinates match graph nodes": (
            coordinate_matches
        ),

        "Pickup demand is one seat per student": (

            scenario_locations.loc[

                scenario_locations[
                    "location_type"
                ] == "pickup",

                "demand",

            ].eq(1).all()

        ),

    }

    return checks


def main():

    print("=" * 70)
    print("ROUTING DATA INTEGRATION")
    print("=" * 70)

    config = load_config()

    # --------------------------------------------------
    # 1. Project readiness
    # --------------------------------------------------

    print("\n===== PROJECT READINESS =====")

    if config["geospatial_data"]["status"] != "Ready":

        raise ValueError(
            "Geospatial data is not ready."
        )

    if config["student_data"]["status"] != "Ready":

        raise ValueError(
            "Student data is not ready."
        )

    print("[PASS] Geospatial data ready")

    print("[PASS] Synthetic student data ready")

    # --------------------------------------------------
    # 2. Load road network
    # --------------------------------------------------

    print("\n===== ROAD NETWORK =====")

    G = load_road_network()

    print("Graph type:", type(G).__name__)

    print("Nodes:", G.number_of_nodes())

    print("Edges:", G.number_of_edges())

    print("Directed:", G.is_directed())

    print(
        "Strongly connected:",
        nx.is_strongly_connected(G),
    )

    if G.number_of_nodes() != config[
        "road_network"
    ]["node_count"]:

        raise ValueError(
            "Road network node count mismatch."
        )

    if G.number_of_edges() != config[
        "road_network"
    ]["edge_count"]:

        raise ValueError(
            "Road network edge count mismatch."
        )

    # --------------------------------------------------
    # 3. Validate edge attributes
    # --------------------------------------------------

    print("\n===== EDGE ATTRIBUTE VALIDATION =====")

    edge_report = validate_edge_attributes(G)

    for key, value in edge_report.items():

        print(f"{key}: {value}")

    if not edge_report["all_edges_valid"]:

        raise ValueError(
            "Invalid road edge attributes."
        )

    # --------------------------------------------------
    # 4. Load routing locations
    # --------------------------------------------------

    print("\n===== MASTER ROUTING LOCATIONS =====")

    locations = load_routing_locations()

    print("Total locations:", len(locations))

    print(

        locations[
            "location_type"
        ].value_counts().to_string()

    )

    if len(locations) != config[
        "geospatial_data"
    ]["total_routing_locations"]:

        raise ValueError(
            "Master routing location count mismatch."
        )

    if not set(
        locations["node_id"].astype(int)
    ).issubset(G.nodes):

        raise ValueError(
            "Master routing nodes missing from graph."
        )

    # --------------------------------------------------
    # 5. Load students and build scenario
    # --------------------------------------------------

    print("\n===== DEFAULT STUDENT SCENARIO =====")

    students = load_default_students()

    scenario_locations = build_scenario_locations(

        students,

        locations,

    )

    print("Students:", len(students))

    print(
        "Scenario locations:",
        len(scenario_locations),
    )

    print(
        "Total demand:",
        int(scenario_locations["demand"].sum()),
    )

    print(
        "Matrix dimensions:",
        f"{len(scenario_locations)}"
        f" x {len(scenario_locations)}",
    )

    print("\n===== SCENARIO LOCATION PREVIEW =====")

    preview_columns = [

        "matrix_index",

        "location_id",

        "location_type",

        "student_id",

        "node_id",

        "demand",

    ]

    preview = pd.concat(

        [

            scenario_locations.head(6),

            scenario_locations.tail(3),

        ],

        ignore_index=True,

    )

    print(

        preview[
            preview_columns
        ].to_string(index=False)

    )

    # --------------------------------------------------
    # 6. Validate scenario locations
    # --------------------------------------------------

    print("\n===== ROUTING INTEGRATION CHECKS =====")

    checks = validate_scenario_locations(

        G,

        scenario_locations,

        config,

    )

    for name, condition in checks.items():

        status = "PASS" if condition else "FAIL"

        print(f"[{status}] {name}")

    passed_checks = sum(
        bool(value)
        for value in checks.values()
    )

    if not all(checks.values()):

        raise ValueError(
            "Routing integration validation failed."
        )

    # --------------------------------------------------
    # 7. Save scenario locations
    # --------------------------------------------------

    scenario_path = (

        PROCESSED_DIR
        / "default_scenario_routing_locations.csv"

    )

    scenario_locations.to_csv(

        scenario_path,

        index=False,

        encoding="utf-8",

    )

    # --------------------------------------------------
    # 8. Final summary
    # --------------------------------------------------

    location_count = len(scenario_locations)

    print("\n===== INTEGRATION SUMMARY =====")

    print("Road nodes:", G.number_of_nodes())

    print("Road edges:", G.number_of_edges())

    print("Master locations:", len(locations))

    print("Scenario locations:", location_count)

    print("Student pickup locations:", len(students))

    print("Depot matrix index: 0")

    print(
        "School matrix index:",
        location_count - 1,
    )

    print(
        "Matrix entries:",
        location_count ** 2,
    )

    print(
        "Directed location pairs:",
        location_count * (location_count - 1),
    )

    print(
        "Integration checks:",
        f"{passed_checks}/{len(checks)}",
    )

    print("\n===== SAVED FILE =====")

    print(scenario_path)

    print(
        "\nRouting data integration "
        "completed successfully."
    )


if __name__ == "__main__":
    main()