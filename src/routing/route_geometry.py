import json
import math
import time
from pathlib import Path

import folium
import numpy as np
import pandas as pd

from shapely.geometry import LineString, mapping

from src.routing.routing_data import (
    load_config,
    load_road_network,
    load_routing_locations,
    load_default_students,
    build_scenario_locations,
)

from src.routing.shortest_path import (
    calculate_shortest_path,
    calculate_single_source_paths,
)

from src.routing.distance_matrix import (
    extract_scenario_matrix,
    calculate_file_hash,
)

from src.routing.travel_time_matrix import (
    load_verified_distance_matrix,
)


BASE_DIR = Path(__file__).resolve().parents[2]

PROCESSED_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "data" / "results"

RESULTS_DIR.mkdir(
    parents=True,
    exist_ok=True,
)


# --------------------------------------------------
# 1. Coordinate utilities
# --------------------------------------------------

def get_node_coordinates(G, node_id):

    if node_id not in G:

        raise ValueError(
            f"Unknown road node: {node_id}"
        )

    return (
        float(G.nodes[node_id]["x"]),
        float(G.nodes[node_id]["y"]),
    )


def coordinate_distance(a, b):

    return math.hypot(
        a[0] - b[0],
        a[1] - b[1],
    )


def coordinates_match(
    a,
    b,
    tolerance=1e-6,
):

    return (
        coordinate_distance(a, b)
        <= tolerance
    )


# --------------------------------------------------
# 2. Select directed road edge
# --------------------------------------------------

def select_road_edge(G, u, v):

    edge_options = G.get_edge_data(u, v)

    if not edge_options:

        raise ValueError(
            f"No directed road edge: {u} -> {v}"
        )

    key, data = min(
        edge_options.items(),
        key=lambda item: float(
            item[1]["length"]
        ),
    )

    return key, data


# --------------------------------------------------
# 3. Extract edge geometry
# --------------------------------------------------

def extract_edge_coordinates(
    G,
    u,
    v,
    edge_data,
):

    start = get_node_coordinates(G, u)

    end = get_node_coordinates(G, v)

    geometry = edge_data.get("geometry")

    if geometry is None:

        coordinates = [start, end]

        geometry_source = "Node endpoints"

    else:

        if geometry.geom_type != "LineString":

            raise ValueError(
                f"Unsupported geometry: "
                f"{geometry.geom_type}"
            )

        coordinates = [

            (float(c[0]), float(c[1]))

            for c in geometry.coords

        ]

        geometry_source = "OSM edge geometry"

    if len(coordinates) < 2:

        raise ValueError(
            "Invalid road geometry."
        )

    forward_error = (

        coordinate_distance(
            coordinates[0],
            start,
        )

        + coordinate_distance(
            coordinates[-1],
            end,
        )

    )

    reverse_error = (

        coordinate_distance(
            coordinates[-1],
            start,
        )

        + coordinate_distance(
            coordinates[0],
            end,
        )

    )

    if reverse_error < forward_error:

        coordinates.reverse()

    if not coordinates_match(
        coordinates[0],
        start,
    ):

        raise ValueError(
            f"Edge geometry start mismatch: {u}"
        )

    if not coordinates_match(
        coordinates[-1],
        end,
    ):

        raise ValueError(
            f"Edge geometry end mismatch: {v}"
        )

    return coordinates, geometry_source


# --------------------------------------------------
# 4. Convert a node path to road geometry
# --------------------------------------------------

def build_path_geometry(
    G,
    node_path,
):

    if not node_path:

        raise ValueError(
            "Empty road path."
        )

    if len(node_path) == 1:

        coordinate = get_node_coordinates(
            G,
            node_path[0],
        )

        return {

            "node_path": list(node_path),

            "coordinates": [coordinate],

            "edges": [],

            "distance_m": 0.0,

            "travel_time_seconds": 0.0,

            "edge_count": 0,

            "coordinate_count": 1,

            "osm_geometry_edges": 0,

            "endpoint_geometry_edges": 0,

            "geometry": None,

        }

    route_coordinates = []

    selected_edges = []

    total_distance = 0.0

    total_time = 0.0

    osm_geometry_edges = 0

    endpoint_geometry_edges = 0

    for u, v in zip(
        node_path[:-1],
        node_path[1:],
    ):

        key, data = select_road_edge(
            G,
            u,
            v,
        )

        coordinates, source = (
            extract_edge_coordinates(
                G,
                u,
                v,
                data,
            )
        )

        if route_coordinates:

            if not coordinates_match(
                route_coordinates[-1],
                coordinates[0],
            ):

                raise ValueError(
                    "Disconnected road geometry."
                )

            route_coordinates.extend(
                coordinates[1:]
            )

        else:

            route_coordinates.extend(
                coordinates
            )

        distance = float(data["length"])

        travel_time = float(
            data["travel_time"]
        )

        total_distance += distance

        total_time += travel_time

        if source == "OSM edge geometry":

            osm_geometry_edges += 1

        else:

            endpoint_geometry_edges += 1

        selected_edges.append({

            "u": int(u),

            "v": int(v),

            "key": int(key),

            "distance_m": distance,

            "travel_time_seconds": travel_time,

            "geometry_source": source,

        })

    geometry = LineString(
        route_coordinates
    )

    return {

        "node_path": list(node_path),

        "coordinates": route_coordinates,

        "edges": selected_edges,

        "distance_m": total_distance,

        "travel_time_seconds": total_time,

        "edge_count": len(selected_edges),

        "coordinate_count": len(
            route_coordinates
        ),

        "osm_geometry_edges": (
            osm_geometry_edges
        ),

        "endpoint_geometry_edges": (
            endpoint_geometry_edges
        ),

        "geometry": geometry,

    }


# --------------------------------------------------
# 5. Calculate geometry between two locations
# --------------------------------------------------

def calculate_route_geometry(
    G,
    origin_node,
    destination_node,
):

    distances, paths = (
        calculate_single_source_paths(
            G,
            origin_node,
        )
    )

    if destination_node not in paths:

        raise ValueError(
            "Destination is unreachable."
        )

    result = build_path_geometry(
        G,
        paths[destination_node],
    )

    if not math.isclose(
        result["distance_m"],
        float(distances[destination_node]),
        rel_tol=1e-9,
        abs_tol=1e-6,
    ):

        raise ValueError(
            "Geometry distance differs from "
            "shortest path distance."
        )

    return result


# --------------------------------------------------
# 6. Build multi-stop route geometry
# --------------------------------------------------

def build_multistop_geometry(
    G,
    stop_nodes,
):

    if len(stop_nodes) < 2:

        raise ValueError(
            "At least two stops are required."
        )

    legs = []

    all_coordinates = []

    all_edges = []

    total_distance = 0.0

    total_time = 0.0

    for origin, destination in zip(
        stop_nodes[:-1],
        stop_nodes[1:],
    ):

        leg = calculate_route_geometry(
            G,
            origin,
            destination,
        )

        coordinates = leg["coordinates"]

        if all_coordinates:

            if not coordinates_match(
                all_coordinates[-1],
                coordinates[0],
            ):

                raise ValueError(
                    "Route legs are disconnected."
                )

            all_coordinates.extend(
                coordinates[1:]
            )

        else:

            all_coordinates.extend(
                coordinates
            )

        total_distance += leg["distance_m"]

        total_time += leg[
            "travel_time_seconds"
        ]

        all_edges.extend(
            leg["edges"]
        )

        legs.append({

            "origin_node": int(origin),

            "destination_node": int(
                destination
            ),

            "distance_m": leg["distance_m"],

            "travel_time_seconds": leg[
                "travel_time_seconds"
            ],

            "edge_count": leg["edge_count"],

            "coordinate_count": leg[
                "coordinate_count"
            ],

        })

    geometry = (

        LineString(all_coordinates)

        if len(all_coordinates) >= 2

        else None

    )

    return {

        "stop_nodes": [
            int(node)
            for node in stop_nodes
        ],

        "legs": legs,

        "coordinates": all_coordinates,

        "edges": all_edges,

        "distance_m": total_distance,

        "travel_time_seconds": total_time,

        "leg_count": len(legs),

        "edge_count": len(all_edges),

        "coordinate_count": len(
            all_coordinates
        ),

        "geometry": geometry,

    }


# --------------------------------------------------
# 7. Load verified matrices
# --------------------------------------------------

def load_geometry_matrices(
    config,
    master_locations,
    scenario_locations,
):

    distance_matrix, distance_metadata = (
        load_verified_distance_matrix(
            config,
            master_locations,
        )
    )

    metadata_path = (

        PROCESSED_DIR

        / "travel_time_matrix_metadata.json"

    )

    with metadata_path.open(
        "r",
        encoding="utf-8",
    ) as file:

        metadata = json.load(file)

    if not metadata["all_checks_passed"]:

        raise ValueError(
            "Travel time validation failed."
        )

    fingerprints = metadata[
        "source_fingerprints"
    ]

    for key, value in distance_metadata[
        "source_fingerprints"
    ].items():

        if fingerprints.get(key) != value:

            raise ValueError(
                "Matrix source fingerprint mismatch."
            )

    current_hash = calculate_file_hash(

        PROCESSED_DIR

        / "master_distance_matrix.npz"

    )

    if current_hash != fingerprints[
        "distance_matrix_sha256"
    ]:

        raise ValueError(
            "Distance matrix has changed."
        )

    with np.load(

        PROCESSED_DIR
        / "master_travel_time_matrix.npz",

        allow_pickle=False,

    ) as data:

        time_matrix = data[
            "travel_time_matrix_seconds"
        ].copy()

        location_ids = data[
            "location_ids"
        ].copy()

        node_ids = data[
            "node_ids"
        ].copy()

    expected_ids = master_locations[
        "location_id"
    ].astype(str).to_numpy(dtype=str)

    expected_nodes = master_locations[
        "node_id"
    ].to_numpy(dtype=np.int64)

    if not np.array_equal(
        location_ids,
        expected_ids,
    ):

        raise ValueError(
            "Time matrix location order mismatch."
        )

    if not np.array_equal(
        node_ids,
        expected_nodes,
    ):

        raise ValueError(
            "Time matrix node order mismatch."
        )

    if time_matrix.shape != distance_matrix.shape:

        raise ValueError(
            "Matrix shape mismatch."
        )

    if (
        not np.isfinite(time_matrix).all()
        or (time_matrix < 0).any()
    ):

        raise ValueError(
            "Invalid travel time matrix."
        )

    scenario_distance = extract_scenario_matrix(
        distance_matrix,
        master_locations,
        scenario_locations,
    )

    scenario_time = extract_scenario_matrix(
        time_matrix,
        master_locations,
        scenario_locations,
    )

    return scenario_distance, scenario_time


# --------------------------------------------------
# 8. Validate route geometry
# --------------------------------------------------

def validate_route_geometry(
    G,
    result,
    origin,
    destination,
    expected_distance,
    expected_time,
):

    coordinates = result["coordinates"]

    edges = result["edges"]

    node_path = result["node_path"]

    geometry = result["geometry"]

    same_node = origin == destination

    checks = {

        "Correct origin node": (
            node_path[0] == origin
        ),

        "Correct destination node": (
            node_path[-1] == destination
        ),

        "Correct geometry start": (

            coordinates_match(

                coordinates[0],

                get_node_coordinates(
                    G,
                    origin,
                ),

            )

        ),

        "Correct geometry end": (

            coordinates_match(

                coordinates[-1],

                get_node_coordinates(
                    G,
                    destination,
                ),

            )

        ),

        "All coordinates are finite": (

            np.isfinite(
                np.asarray(coordinates)
            ).all()

        ),

        "All coordinates are geographic": (

            all(

                -180 <= lon <= 180

                and -90 <= lat <= 90

                for lon, lat in coordinates

            )

        ),

        "All selected directed edges exist": (

            all(

                G.has_edge(
                    edge["u"],
                    edge["v"],
                    edge["key"],
                )

                for edge in edges

            )

        ),

        "Edge count matches node path": (

            len(edges)
            == len(node_path) - 1

        ),

        "Distance matches matrix": (

            math.isclose(

                result["distance_m"],

                expected_distance,

                rel_tol=1e-9,

                abs_tol=1e-6,

            )

        ),

        "Travel time matches matrix": (

            math.isclose(

                result["travel_time_seconds"],

                expected_time,

                rel_tol=1e-9,

                abs_tol=1e-6,

            )

        ),

        "Geometry is valid": (

            geometry is None

            if same_node

            else (

                geometry is not None

                and geometry.is_valid

                and not geometry.is_empty

            )

        ),

        "Geometry source counts are consistent": (

            result["osm_geometry_edges"]

            + result["endpoint_geometry_edges"]

            == result["edge_count"]

        ),

    }

    return {
        name: bool(value)
        for name, value in checks.items()
    }


# --------------------------------------------------
# 9. Create GeoJSON feature
# --------------------------------------------------

def create_route_feature(
    result,
    properties,
):

    geometry = result["geometry"]

    if geometry is None:

        return None

    return {

        "type": "Feature",

        "geometry": mapping(geometry),

        "properties": properties,

    }


# --------------------------------------------------
# 10. Create validation map
# --------------------------------------------------

def create_validation_map(
    scenario_locations,
    routes,
    multistop_route,
    stop_indices,
):

    school = scenario_locations.iloc[-1]

    depot = scenario_locations.iloc[0]

    route_map = folium.Map(

        location=[

            float(school["latitude"]),

            float(school["longitude"]),

        ],

        zoom_start=12,

        tiles="OpenStreetMap",

        control_scale=True,

    )

    folium.Marker(

        location=[

            float(school["latitude"]),

            float(school["longitude"]),

        ],

        tooltip="Doha College - Al Wajba Campus",

        icon=folium.Icon(
            color="red",
            icon="graduation-cap",
            prefix="fa",
        ),

    ).add_to(route_map)

    folium.Marker(

        location=[

            float(depot["latitude"]),

            float(depot["longitude"]),

        ],

        tooltip="Synthetic Bus Depot",

        icon=folium.Icon(
            color="purple",
            icon="bus",
            prefix="fa",
        ),

    ).add_to(route_map)

    pickup_layer = folium.FeatureGroup(

        name="Student Pickup Points",

        show=True,

    )

    for _, row in scenario_locations.iloc[
        1:-1
    ].iterrows():

        folium.CircleMarker(

            location=[

                float(row["latitude"]),

                float(row["longitude"]),

            ],

            radius=4,

            color="#0D9488",

            fill=True,

            fill_opacity=0.8,

            tooltip=str(row["student_id"]),

        ).add_to(pickup_layer)

    pickup_layer.add_to(route_map)

    colors = [

        "#2563EB",
        "#F59E0B",
        "#DC2626",
        "#7C3AED",
        "#0891B2",
        "#16A34A",
        "#DB2777",
        "#64748B",

    ]

    for index, item in enumerate(routes):

        result = item["result"]

        if result["geometry"] is None:

            continue

        layer = folium.FeatureGroup(

            name=item["route_id"],

            show=False,

        )

        folium.PolyLine(

            locations=[

                [lat, lon]

                for lon, lat in result[
                    "coordinates"
                ]

            ],

            color=colors[
                index % len(colors)
            ],

            weight=5,

            opacity=0.9,

            tooltip=(

                f"{item['route_id']} | "

                f"{result['distance_m'] / 1000:.3f} km"

            ),

        ).add_to(layer)

        layer.add_to(route_map)

    multistop_layer = folium.FeatureGroup(

        name="Multi-stop Demonstration Route",

        show=True,

    )

    folium.PolyLine(

        locations=[

            [lat, lon]

            for lon, lat in multistop_route[
                "coordinates"
            ]

        ],

        color="#2563EB",

        weight=5,

        opacity=0.9,

        tooltip=(

            "Demonstration route | "

            f"{multistop_route['distance_m'] / 1000:.3f} km"

        ),

    ).add_to(multistop_layer)

    for order, index in enumerate(
        stop_indices
    ):

        row = scenario_locations.iloc[index]

        folium.Marker(

            location=[

                float(row["latitude"]),

                float(row["longitude"]),

            ],

            tooltip=(

                f"Stop {order}: "

                f"{row['location_id']}"

            ),

            icon=folium.DivIcon(

                html=(

                    '<div style="'

                    'background:#2563EB;'

                    'color:white;'

                    'border:2px solid white;'

                    'border-radius:50%;'

                    'width:26px;height:26px;'

                    'text-align:center;'

                    'line-height:22px;'

                    'font-weight:bold;">'

                    f'{order}</div>'

                ),

                icon_size=(26, 26),

                icon_anchor=(13, 13),

            ),

        ).add_to(multistop_layer)

    multistop_layer.add_to(route_map)

    route_map.fit_bounds([

        [lat, lon]

        for lon, lat in multistop_route[
            "coordinates"
        ]

    ])

    folium.LayerControl(
        collapsed=False
    ).add_to(route_map)

    return route_map


# --------------------------------------------------
# 11. Main
# --------------------------------------------------

def main():

    print("=" * 70)

    print("ROAD ROUTE GEOMETRY ENGINE")

    print("=" * 70)

    config = load_config()

    G = load_road_network()

    master_locations = (
        load_routing_locations()
        .reset_index(drop=True)
    )

    students = load_default_students()

    locations = build_scenario_locations(
        students,
        master_locations,
    )

    distance_matrix, time_matrix = (
        load_geometry_matrices(

            config,

            master_locations,

            locations,

        )
    )

    print("\n===== ROUTING DATA =====")

    print("Road nodes:", G.number_of_nodes())

    print("Road edges:", G.number_of_edges())

    print("Scenario locations:", len(locations))

    print("[PASS] Distance and time matrices verified")

    last = len(locations) - 1

    reference_pairs = [

        (0, last),

        (0, 1),

        (1, 2),

        (2, 1),

        (1, last),

        (last - 1, last),

        (last, 0),

        (0, 0),

    ]

    all_checks = {}

    routes = []

    features = []

    comparison = []

    start_time = time.perf_counter()

    # ----------------------------------------------
    # 12. Reference route geometry tests
    # ----------------------------------------------

    for number, (i, j) in enumerate(
        reference_pairs,
        start=1,
    ):

        route_id = f"R{number:02d}"

        origin = int(
            locations.iloc[i]["node_id"]
        )

        destination = int(
            locations.iloc[j]["node_id"]
        )

        result = calculate_route_geometry(
            G,
            origin,
            destination,
        )

        checks = validate_route_geometry(

            G,

            result,

            origin,

            destination,

            float(distance_matrix[i, j]),

            float(time_matrix[i, j]),

        )

        direct_route = calculate_shortest_path(
            G,
            origin,
            destination,
        )

        checks[
            "Distance matches direct route engine"
        ] = math.isclose(

            result["distance_m"],

            direct_route["distance_m"],

            rel_tol=1e-9,

            abs_tol=1e-6,

        )

        checks[
            "Time matches direct route engine"
        ] = math.isclose(

            result["travel_time_seconds"],

            direct_route["travel_time_seconds"],

            rel_tol=1e-9,

            abs_tol=1e-6,

        )

        print(f"\n===== {route_id} =====")

        print(
            "Origin:",
            locations.iloc[i]["location_id"],
        )

        print(
            "Destination:",
            locations.iloc[j]["location_id"],
        )

        print(
            "Distance:",
            f"{result['distance_m'] / 1000:.3f} km",
        )

        print(
            "Travel time:",
            f"{result['travel_time_seconds'] / 60:.3f} min",
        )

        print(
            "Road edges:",
            result["edge_count"],
        )

        print(
            "Geometry coordinates:",
            result["coordinate_count"],
        )

        print(
            "OSM geometry edges:",
            result["osm_geometry_edges"],
        )

        print(
            "Endpoint geometry edges:",
            result["endpoint_geometry_edges"],
        )

        for name, passed in checks.items():

            all_checks[
                f"{route_id}: {name}"
            ] = bool(passed)

            print(

                f"[{'PASS' if passed else 'FAIL'}] "

                f"{name}"

            )

        routes.append({

            "route_id": route_id,

            "result": result,

        })

        properties = {

            "route_id": route_id,

            "origin_location": str(
                locations.iloc[i]["location_id"]
            ),

            "destination_location": str(
                locations.iloc[j]["location_id"]
            ),

            "distance_km": (
                result["distance_m"] / 1000
            ),

            "travel_time_minutes": (
                result["travel_time_seconds"] / 60
            ),

            "edge_count": result["edge_count"],

            "coordinate_count": result[
                "coordinate_count"
            ],

            "status": (

                "PASS"

                if all(checks.values())

                else "FAIL"

            ),

        }

        comparison.append(properties)

        feature = create_route_feature(
            result,
            properties,
        )

        if feature is not None:

            features.append(feature)

    # ----------------------------------------------
    # 13. Multi-stop demonstration route
    # ----------------------------------------------

    print("\n===== MULTI-STOP ROUTE TEST =====")

    stop_indices = [
        0,
        1,
        2,
        3,
        4,
        5,
        last,
    ]

    stop_nodes = [

        int(locations.iloc[i]["node_id"])

        for i in stop_indices

    ]

    multistop = build_multistop_geometry(
        G,
        stop_nodes,
    )

    expected_distance = sum(

        float(distance_matrix[i, j])

        for i, j in zip(

            stop_indices[:-1],

            stop_indices[1:],

        )

    )

    expected_time = sum(

        float(time_matrix[i, j])

        for i, j in zip(

            stop_indices[:-1],

            stop_indices[1:],

        )

    )

    service_seconds = int(
        config["students"][
            "pickup_service_seconds"
        ]
    )

    student_count = len(stop_indices) - 2

    total_service_time = (
        student_count * service_seconds
    )

    total_operation_time = (

        multistop["travel_time_seconds"]

        + total_service_time

    )

    multistop_checks = {

        "Correct stop sequence": (

            multistop["stop_nodes"]
            == stop_nodes

        ),

        "Correct number of route legs": (

            multistop["leg_count"]
            == len(stop_nodes) - 1

        ),

        "Starts at depot": (

            coordinates_match(

                multistop["coordinates"][0],

                get_node_coordinates(
                    G,
                    stop_nodes[0],
                ),

            )

        ),

        "Ends at school": (

            coordinates_match(

                multistop["coordinates"][-1],

                get_node_coordinates(
                    G,
                    stop_nodes[-1],
                ),

            )

        ),

        "Total distance matches matrix": (

            math.isclose(

                multistop["distance_m"],

                expected_distance,

                rel_tol=1e-9,

                abs_tol=1e-6,

            )

        ),

        "Total travel time matches matrix": (

            math.isclose(

                multistop["travel_time_seconds"],

                expected_time,

                rel_tol=1e-9,

                abs_tol=1e-6,

            )

        ),

        "All road edges exist": (

            all(

                G.has_edge(

                    edge["u"],

                    edge["v"],

                    edge["key"],

                )

                for edge in multistop["edges"]

            )

        ),

        "All coordinates are finite": (

            np.isfinite(

                np.asarray(
                    multistop["coordinates"]
                )

            ).all()

        ),

        "Geometry is valid": (

            multistop["geometry"] is not None

            and multistop["geometry"].is_valid

        ),

        "Leg distances sum correctly": (

            math.isclose(

                sum(

                    leg["distance_m"]

                    for leg in multistop["legs"]

                ),

                multistop["distance_m"],

                abs_tol=1e-6,

            )

        ),

        "Leg travel times sum correctly": (

            math.isclose(

                sum(

                    leg["travel_time_seconds"]

                    for leg in multistop["legs"]

                ),

                multistop["travel_time_seconds"],

                abs_tol=1e-6,

            )

        ),

        "Pickup service time calculated correctly": (

            total_service_time

            == student_count * service_seconds

        ),

    }

    for name, passed in multistop_checks.items():

        all_checks[
            f"Multi-stop: {name}"
        ] = bool(passed)

        print(

            f"[{'PASS' if passed else 'FAIL'}] "

            f"{name}"

        )

    multistop_summary = {

        "route_id": "DEMO-001",

        "route_type": "Demonstration",

        "optimised": False,

        "student_count": student_count,

        "stop_count": len(stop_indices),

        "leg_count": multistop["leg_count"],

        "distance_km": (
            multistop["distance_m"] / 1000
        ),

        "driving_time_minutes": (
            multistop["travel_time_seconds"] / 60
        ),

        "pickup_service_minutes": (
            total_service_time / 60
        ),

        "operation_time_minutes": (
            total_operation_time / 60
        ),

        "road_edge_count": (
            multistop["edge_count"]
        ),

        "geometry_coordinate_count": (
            multistop["coordinate_count"]
        ),

        "route_feasibility_evaluated": False,

    }

    print("\n===== MULTI-STOP SUMMARY =====")

    for key, value in multistop_summary.items():

        print(f"{key}: {value}")

    features.append(

        create_route_feature(

            multistop,

            multistop_summary,

        )

    )

    # ----------------------------------------------
    # 14. Validation summary
    # ----------------------------------------------

    total_checks = len(all_checks)

    passed_checks = sum(
        all_checks.values()
    )

    failed_checks = (
        total_checks - passed_checks
    )

    elapsed = (
        time.perf_counter()
        - start_time
    )

    print("\n===== FINAL VALIDATION SUMMARY =====")

    print(
        "Reference routes:",
        len(reference_pairs),
    )

    print("Multi-stop routes:", 1)

    print("Total checks:", total_checks)

    print("Passed checks:", passed_checks)

    print("Failed checks:", failed_checks)

    print(
        "Calculation time:",
        f"{elapsed:.3f} seconds",
    )

    if failed_checks:

        raise ValueError(

            f"Geometry validation failed: "

            f"{failed_checks} checks."

        )

    # ----------------------------------------------
    # 15. Save output files
    # ----------------------------------------------

    geojson_path = (

        RESULTS_DIR

        / "route_geometry_examples.geojson"

    )

    csv_path = (

        RESULTS_DIR

        / "route_geometry_comparison.csv"

    )

    map_path = (

        RESULTS_DIR

        / "route_geometry_validation_map.html"

    )

    report_path = (

        PROCESSED_DIR

        / "route_geometry_validation.json"

    )

    with geojson_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(

            {

                "type": "FeatureCollection",

                "features": [

                    feature

                    for feature in features

                    if feature is not None

                ],

            },

            file,

            indent=2,

        )

    pd.DataFrame(comparison).to_csv(

        csv_path,

        index=False,

    )

    route_map = create_validation_map(

        locations,

        routes,

        multistop,

        stop_indices,

    )

    route_map.save(str(map_path))

    report = {

        "status": "Ready",

        "reference_routes": len(
            reference_pairs
        ),

        "multistop_routes": 1,

        "total_checks": total_checks,

        "passed_checks": passed_checks,

        "failed_checks": failed_checks,

        "all_checks_passed": (
            failed_checks == 0
        ),

        "calculation_time_seconds": elapsed,

        "coordinate_reference_system": (
            "EPSG:4326"
        ),

        "coordinate_order": (

            "Longitude, latitude"

        ),

        "geometry_strategy": (

            "Directed OSM edge geometry; "

            "node endpoints for edges "

            "without explicit geometry"

        ),

        "multistop_summary": multistop_summary,

        "checks": [

            {

                "check": name,

                "passed": passed,

            }

            for name, passed
            in all_checks.items()

        ],

        "limitations": [

            "The demonstration route is not optimised.",

            "Physical bus accessibility is not verified.",

            "Travel times exclude live traffic.",

            "Route feasibility has not been evaluated.",

            "Edge geometry is based on available OSM data.",

        ],

    }

    with report_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
        )

    print("\n===== SAVED FILES =====")

    for path in [

        geojson_path,

        csv_path,

        map_path,

        report_path,

    ]:

        print(path)

    print(

        "\nRoad route geometry engine "

        "completed successfully."

    )


if __name__ == "__main__":
    main()