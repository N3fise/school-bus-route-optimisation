import html

import folium
import networkx as nx
import osmnx as ox

from folium.plugins import Fullscreen, MiniMap

from src.routing.routing_data import (
    load_road_network,
    load_config
)

from src.routing.pedestrian_network import (
    load_pedestrian_network
)

from src.routing.route_geometry import (
    build_multistop_geometry,
    build_path_geometry
)
import webbrowser

BUS_COLORS = [
    "#2563EB",
    "#0D9488",
    "#D97706",
    "#9333EA",
    "#DC2626",
    "#0891B2",
    "#DB2777",
    "#65A30D",
    "#4F46E5",
    "#EA580C",
    "#475569",
    "#854D0E"
]


def escape(value):

    return html.escape(str(value))


def add_local_road_layer(map_object, graph):
    """Embed road geometry from the existing OSM graph, not remote tiles."""
    from shapely.geometry import mapping, LineString, MultiLineString

    lines = []
    seen = set()
    for u, v, data in graph.edges(data=True):
        geometry = data.get("geometry")
        if geometry is None:
            geometry = LineString([
                (graph.nodes[u]["x"], graph.nodes[u]["y"]),
                (graph.nodes[v]["x"], graph.nodes[v]["y"]),
            ])
        if geometry.geom_type != "LineString" or geometry.is_empty:
            continue
        coordinates = tuple((round(x, 6), round(y, 6)) for x, y, *_ in geometry.coords)
        key = min(coordinates, coordinates[::-1])
        if key in seen or len(set(coordinates)) < 2:
            continue
        seen.add(key)
        lines.append(coordinates)
    folium.GeoJson(
        {"type": "Feature", "properties": {},
         "geometry": mapping(MultiLineString(lines))},
        name="Local OSM Road Network",
        overlay=False,
        control=True,
        style_function=lambda _: {"color": "#B0BAC5", "weight": 1.2, "opacity": 0.85},
        interactive=False,
    ).add_to(map_object)
    map_object.get_root().header.add_child(folium.Element(
        '<style>.leaflet-container {background:#f5f7fa;}</style>'
    ))


def create_shared_pickup_map(
    scenario,
    solution,
    show_student_homes=True,
    show_walking_paths=True,
    standalone=False
):

    if not solution.is_feasible:

        raise ValueError(
            "A feasible routing solution is required."
        )

    locations = scenario["locations"]

    students = scenario["students"]

    school = locations.iloc[-1]

    depot = locations.iloc[0]

    road_graph = load_road_network()

    map_object = folium.Map(
        location=[
            float(school["latitude"]),
            float(school["longitude"])
        ],
        zoom_start=12,
        tiles=None if standalone else "OpenStreetMap",
        prefer_canvas=True,
        control_scale=True
    )

    Fullscreen().add_to(map_object)

    if standalone:
        add_local_road_layer(map_object, road_graph)
    else:
        MiniMap(toggle_display=True).add_to(map_object)

    terminals_layer = folium.FeatureGroup(
        name="School & Depot",
        show=True
    )

    folium.Marker(
        location=[
            float(school["latitude"]),
            float(school["longitude"])
        ],
        tooltip="Doha College - Al Wajba Campus",
        popup=(
            "<b>Doha College</b><br>"
            "Real school location<br>"
            "Modelled school access point"
        ),
        icon=folium.Icon(
            color="green",
            icon="graduation-cap",
            prefix="fa"
        )
    ).add_to(terminals_layer)

    folium.Marker(
        location=[
            float(depot["latitude"]),
            float(depot["longitude"])
        ],
        tooltip="Synthetic Bus Depot",
        popup=(
            "<b>Bus Depot</b><br>"
            "Synthetic demonstration location"
        ),
        icon=folium.Icon(
            color="darkblue",
            icon="bus",
            prefix="fa"
        )
    ).add_to(terminals_layer)

    terminals_layer.add_to(map_object)

    individual_layer = folium.FeatureGroup(
        name="Individual Pickup Stops",
        show=True
    )

    shared_layer = folium.FeatureGroup(
        name="Shared Pickup Stops",
        show=True
    )

    homes_layer = folium.FeatureGroup(
        name="Student Homes",
        show=show_student_homes
    )

    walking_layer = folium.FeatureGroup(
        name="Shared Pickup Walking Paths",
        show=show_walking_paths
    )

    student_bus_colors = {}

    bounds = [

        [
            float(school["latitude"]),
            float(school["longitude"])
        ],

        [
            float(depot["latitude"]),
            float(depot["longitude"])
        ]
    ]

    for route_index, route in enumerate(
        solution.routes
    ):

        color = BUS_COLORS[
            route_index % len(BUS_COLORS)
        ]

        route_layer = folium.FeatureGroup(
            name=(
                f"{route.bus_id} | "
                f"{route.student_count} students | "
                f"{route.distance_km:.2f} km"
            ),
            show=True
        )

        stop_nodes = [

            int(
                locations.iloc[index]["node_id"]
            )

            for index in route.stop_sequence
        ]

        geometry = build_multistop_geometry(
            road_graph,
            stop_nodes
        )

        route_coordinates = [

            [latitude, longitude]

            for longitude, latitude
            in geometry["coordinates"]
        ]

        folium.PolyLine(
            locations=route_coordinates,
            color=color,
            weight=5,
            opacity=0.85,
            tooltip=(
                f"{route.bus_id} | "
                f"{route.distance_km:.2f} km | "
                f"{route.student_count} students"
            )
        ).add_to(route_layer)

        bounds.extend(route_coordinates)

        route_layer.add_to(map_object)

        journeys = {

            journey.student_id: journey

            for journey in route.student_journeys
        }

        for student_id in journeys:

            student_bus_colors[student_id] = color

        for order, stop_index in enumerate(
            route.stop_sequence[1:-1],
            start=1
        ):

            stop = locations.iloc[stop_index]

            members = scenario[
                "stop_members"
            ][stop_index]

            student_count = len(members)

            latitude = float(stop["latitude"])

            longitude = float(stop["longitude"])

            is_shared = student_count > 1

            popup_lines = [

                f"<b>{escape(stop['location_id'])}</b>",

                f"Bus: {escape(route.bus_id)}",

                f"Pickup order: {order}",

                f"Students: {student_count}",

                f"Boarding time: "
                f"{stop['service_seconds']:.0f} seconds",

                "<hr>"
            ]

            for member in members:

                student_id = member["student_id"]

                journey = journeys[student_id]

                popup_lines.append(
                    f"<b>{escape(student_id)}</b>"
                )

                popup_lines.append(
                    f"Pickup: {escape(journey.pickup_time)}"
                )

                popup_lines.append(
                    f"Bus ride: "
                    f"{journey.ride_time_minutes:.2f} min"
                )

                if is_shared:

                    popup_lines.append(
                        f"Walking distance: "
                        f"{member['walking_distance_m']:.1f} m"
                    )

                popup_lines.append("<br>")

            popup = folium.Popup(
                "<br>".join(popup_lines),
                max_width=350
            )

            if is_shared:

                marker_html = f"""
                <div style="
                    width:34px;
                    height:34px;
                    background:{color};
                    border:3px solid white;
                    border-radius:50%;
                    box-shadow:0 1px 6px #555;
                    color:white;
                    font-weight:bold;
                    font-size:15px;
                    display:flex;
                    align-items:center;
                    justify-content:center;
                ">
                    {student_count}
                </div>
                """

                folium.Marker(
                    location=[latitude, longitude],
                    icon=folium.DivIcon(
                        html=marker_html,
                        icon_size=(34, 34),
                        icon_anchor=(17, 17)
                    ),
                    tooltip=(
                        f"Shared pickup | "
                        f"{student_count} students | "
                        f"{route.bus_id}"
                    ),
                    popup=popup
                ).add_to(shared_layer)

            else:

                folium.CircleMarker(
                    location=[latitude, longitude],
                    radius=5,
                    color=color,
                    fill=True,
                    fill_color=color,
                    fill_opacity=0.9,
                    weight=2,
                    tooltip=(
                        f"{route.bus_id} | "
                        f"Stop {order}"
                    ),
                    popup=popup
                ).add_to(individual_layer)

    # Student home locations.

    for _, student in students.iterrows():

        student_id = student["student_id"]

        color = student_bus_colors.get(
            student_id,
            "#64748B"
        )

        home = [

            float(student["home_latitude"]),

            float(student["home_longitude"])
        ]

        bounds.append(home)

        folium.CircleMarker(
            location=home,
            radius=3,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.5,
            weight=1,
            tooltip=(
                f"{student_id} | "
                f"{student['assigned_pickup_type']}"
            ),
            popup=(
                f"<b>{escape(student_id)}</b><br>"
                f"Pickup type: "
                f"{escape(student['assigned_pickup_type'])}<br>"
                f"Data type: "
                f"{escape(student['data_type'])}"
            )
        ).add_to(homes_layer)

    # Walking paths for shared pickup students.

    shared_students = students.loc[
        students["assigned_pickup_type"] == "Shared"
    ]

    if not shared_students.empty:

        walking_graph = load_pedestrian_network()

        home_nodes = ox.distance.nearest_nodes(
            walking_graph,
            X=shared_students[
                "home_longitude"
            ].to_numpy(),
            Y=shared_students[
                "home_latitude"
            ].to_numpy()
        )

        pickup_nodes = ox.distance.nearest_nodes(
            walking_graph,
            X=shared_students[
                "pickup_longitude"
            ].to_numpy(),
            Y=shared_students[
                "pickup_latitude"
            ].to_numpy()
        )

        for position, (_, student) in enumerate(
            shared_students.iterrows()
        ):

            origin = int(home_nodes[position])

            destination = int(pickup_nodes[position])

            try:

                path = nx.shortest_path(
                    walking_graph,
                    source=origin,
                    target=destination,
                    weight="length"
                )

            except nx.NetworkXNoPath:

                continue

            coordinates = []

            for u, v in zip(
                path[:-1],
                path[1:]
            ):

                edges = walking_graph.get_edge_data(
                    u, v
                )

                edge = min(
                    edges.values(),
                    key=lambda item: item["length"]
                )

                if "geometry" in edge:

                    edge_coordinates = list(
                        edge["geometry"].coords
                    )

                    origin_point = (
                        walking_graph.nodes[u]["x"],
                        walking_graph.nodes[u]["y"]
                    )

                    first = edge_coordinates[0]

                    last = edge_coordinates[-1]

                    first_distance = (
                        (first[0] - origin_point[0]) ** 2
                        + (first[1] - origin_point[1]) ** 2
                    )

                    last_distance = (
                        (last[0] - origin_point[0]) ** 2
                        + (last[1] - origin_point[1]) ** 2
                    )

                    if last_distance < first_distance:

                        edge_coordinates.reverse()

                else:

                    edge_coordinates = [

                        (
                            walking_graph.nodes[u]["x"],
                            walking_graph.nodes[u]["y"]
                        ),

                        (
                            walking_graph.nodes[v]["x"],
                            walking_graph.nodes[v]["y"]
                        )
                    ]

                coordinates.extend([

                    [latitude, longitude]

                    for longitude, latitude
                    in edge_coordinates
                ])

            tooltip = (
                f"{student['student_id']} | "
                f"Estimated walking distance: "
                f"{student['walking_distance_m']:.1f} m"
            )

            if len(coordinates) >= 2:

                folium.PolyLine(
                    locations=coordinates,
                    color="#64748B",
                    weight=3,
                    opacity=0.9,
                    dash_array="6, 7",
                    tooltip=tooltip
                ).add_to(walking_layer)

            # Off-network connectors are displayed
            # separately as estimated connections.

            origin_coordinate = [

                walking_graph.nodes[origin]["y"],

                walking_graph.nodes[origin]["x"]
            ]

            destination_coordinate = [

                walking_graph.nodes[destination]["y"],

                walking_graph.nodes[destination]["x"]
            ]

            connectors = [

                [

                    [
                        student["home_latitude"],
                        student["home_longitude"]
                    ],

                    origin_coordinate
                ],

                [

                    destination_coordinate,

                    [
                        student["pickup_latitude"],
                        student["pickup_longitude"]
                    ]
                ]
            ]

            for connector in connectors:

                folium.PolyLine(
                    locations=connector,
                    color="#94A3B8",
                    weight=2,
                    opacity=0.7,
                    dash_array="2, 6",
                    tooltip="Estimated off-network connector"
                ).add_to(walking_layer)

    individual_layer.add_to(map_object)

    shared_layer.add_to(map_object)

    homes_layer.add_to(map_object)

    walking_layer.add_to(map_object)

    folium.LayerControl(
        collapsed=False
    ).add_to(map_object)

    shared_count = int(
        students["assigned_pickup_type"]
        .eq("Shared").sum()
    )

    legend_html = f"""
    <div style="
        position:fixed;
        bottom:25px;
        left:25px;
        z-index:9999;
        background:white;
        padding:15px;
        border-radius:10px;
        box-shadow:0 2px 12px #0003;
        font-family:Arial,sans-serif;
        font-size:12px;
        min-width:220px;
    ">

        <b style="font-size:15px;color:#0F766E;">
            KARWA | School Transport
        </b>

        <br><br>

        <b>Pickup Strategy Map</b><br>

        Students: {scenario['student_count']}<br>

        Pickup stops: {scenario['pickup_count']}<br>

        Shared pickup students: {shared_count}<br>

        Buses: {solution.used_bus_count}<br>

        Total distance: {solution.total_distance_km:.2f} km

        <hr>

        &#9679; Small circle: Individual pickup<br>

        &#10102; Numbered marker: Shared pickup<br>

        &#183; Small dot: Student home<br>

        - - - Pedestrian network path<br>

        &#183; &#183; &#183; Estimated connector

        <hr>

        <small>
            Demonstration scenario<br>
            &copy; OpenStreetMap contributors<br>
            {"Local road network (no raster tiles)" if standalone else "OpenStreetMap road and walking networks"}
        </small>

    </div>
    """

    map_object.get_root().html.add_child(
        folium.Element(legend_html)
    )

    map_object.fit_bounds(bounds)

    return map_object


def main():

    from pathlib import Path

    import time

    from src.data_generation.generate_students import (
        generate_students
    )

    from src.data_generation.pickup_preferences import (
        generate_synthetic_preferences
    )

    from src.data_generation.shared_pickup import (
        assign_shared_pickups
    )

    from src.routing.shared_routing_data import (
        build_shared_scenario
    )

    from src.optimisation.route_evaluator import (
        build_default_fleet
    )

    from src.optimisation.shared_solver import (
        solve_shared_pickups,
        validate_shared_solution
    )

    started = time.perf_counter()

    print("=" * 65)

    print("SHARED PICKUP MAP VISUALISATION")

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
        time_limit_seconds=30
    )

    checks = validate_shared_solution(
        solution,
        scenario,
        fleet
    )

    if (
        not solution.is_feasible
        or not all(checks.values())
    ):

        raise RuntimeError(
            "A validated feasible solution is required."
        )

    print("\nBuilding interactive map...")

    map_object = create_shared_pickup_map(
        scenario,
        solution,
        standalone=True
    )

    output_dir = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "results"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        output_dir / "shared_pickup_map.html"
    )

    map_object.save(str(output_path))
    webbrowser.open(
    output_path.resolve().as_uri(),
    new=2
    )

    print("\n===== MAP SUMMARY =====")

    print(f"Students: {scenario['student_count']}")

    print(f"Pickup stops: {scenario['pickup_count']}")

    print(f"Bus routes: {solution.used_bus_count}")

    print(
        f"Shared students: "
        f"{assigned['assigned_pickup_type'].eq('Shared').sum()}"
    )

    print(
        f"Total distance: "
        f"{solution.total_distance_km:.3f} km"
    )

    print(
        f"HTML size: "
        f"{output_path.stat().st_size / 1024:.2f} KB"
    )

    print(f"Saved to: {output_path}")

    print(
        f"Runtime: "
        f"{time.perf_counter() - started:.2f}s"
    )

    print("\nSHARED PICKUP MAP READY")


if __name__ == "__main__":
    main()