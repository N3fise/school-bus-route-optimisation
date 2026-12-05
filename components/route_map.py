
import html
import json
import math
import time
from pathlib import Path

import folium
import pandas as pd

from folium.plugins import (
    Fullscreen,
    MeasureControl,
    MiniMap,
)

from branca.element import Element

from components.shared_pickup_map import add_local_road_layer

from src.routing.routing_data import (
    load_config,
    load_default_students,
    load_road_network,
)

from src.routing.matrix_cache import (
    get_scenario_matrices,
)

from src.routing.route_geometry import (
    build_multistop_geometry,
)

from src.analytics.fuel_cost import (
    calculate_route_fuel_cost,
)


BASE_DIR = Path(__file__).resolve().parents[1]

RESULTS_DIR = BASE_DIR / "data" / "results"


ROUTE_COLORS = [
    "#0D9488",
    "#2563EB",
    "#EA580C",
    "#9333EA",
    "#DC2626",
    "#0891B2",
    "#CA8A04",
    "#DB2777",
    "#4F46E5",
    "#65A30D",
    "#475569",
    "#92400E",
]


def to_dictionary(value):

    if isinstance(value, dict):
        return value

    return value.to_dict()


def safe(value):

    return html.escape(str(value))


def create_route_map(
    graph,
    scenario,
    students,
    solution,
    config,
    show_homes=False,
    standalone=False,
):

    solution = to_dictionary(solution)

    locations = scenario["locations"]

    school = locations.iloc[-1]

    depot = locations.iloc[0]

    price = config["fuel"][
        "diesel_price_qar_per_liter"
    ]

    route_map = folium.Map(
        location=[
            float(school["latitude"]),
            float(school["longitude"]),
        ],
        zoom_start=12,
        tiles=None,
        control_scale=True,
        prefer_canvas=True,
    )

    if standalone:
        add_local_road_layer(route_map, graph)
    else:
        folium.TileLayer(
            "OpenStreetMap",
            name="OpenStreetMap",
            control=True,
            show=True,
        ).add_to(route_map)

    Fullscreen(
        position="topleft"
    ).add_to(route_map)

    MeasureControl(
        position="topleft",
        primary_length_unit="meters",
        secondary_length_unit="kilometers",
    ).add_to(route_map)

    if not standalone:
        MiniMap(
            toggle_display=True,
            position="bottomright",
        ).add_to(route_map)

    # -------------------------------------
    # 1. School and depot
    # -------------------------------------

    infrastructure = folium.FeatureGroup(
        name="School & Depot",
        show=True,
    )

    folium.Marker(
        location=[
            float(school["latitude"]),
            float(school["longitude"]),
        ],
        tooltip=config["school"]["name"],
        popup=folium.Popup(
            f"""
            <div style="width:220px">
                <h4>{safe(config["school"]["name"])}</h4>
                <b>Location:</b> Real school<br>
                <b>Routing access:</b> Modelled<br>
                <b>Target arrival:</b>
                {safe(config["school"]["target_arrival_time"])}<br>
                <b>Bell time:</b>
                {safe(config["school"]["bell_time"])}
            </div>
            """,
            max_width=300,
        ),
        icon=folium.Icon(
            color="green",
            icon="graduation-cap",
            prefix="fa",
        ),
    ).add_to(infrastructure)

    folium.Marker(
        location=[
            float(depot["latitude"]),
            float(depot["longitude"]),
        ],
        tooltip="Synthetic Bus Depot",
        popup=(
            "Modelled starting location. "
            "Not a verified operating facility."
        ),
        icon=folium.Icon(
            color="black",
            icon="bus",
            prefix="fa",
        ),
    ).add_to(infrastructure)

    infrastructure.add_to(route_map)

    # -------------------------------------
    # 2. Student home locations
    # -------------------------------------

    homes_layer = folium.FeatureGroup(
        name="Synthetic Student Homes",
        show=show_homes,
    )

    for _, student in students.iterrows():

        folium.CircleMarker(
            location=[
                float(student["home_latitude"]),
                float(student["home_longitude"]),
            ],
            radius=3,
            color="#64748B",
            fill=True,
            fill_opacity=0.6,
            weight=1,
            tooltip=(
                f"{student['student_id']} "
                "- Synthetic Home"
            ),
        ).add_to(homes_layer)

    homes_layer.add_to(route_map)

    # -------------------------------------
    # 3. Home-to-pickup connections
    # -------------------------------------

    walking_layer = folium.FeatureGroup(
        name="Home-to-Pickup Links (Straight Line)",
        show=False,
    )

    for _, student in students.iterrows():

        folium.PolyLine(
            locations=[
                [
                    float(student["home_latitude"]),
                    float(student["home_longitude"]),
                ],
                [
                    float(student["pickup_latitude"]),
                    float(student["pickup_longitude"]),
                ],
            ],
            color="#94A3B8",
            weight=1,
            opacity=0.7,
            dash_array="4,6",
            tooltip=(
                "Straight-line connection: "
                f"{student['home_to_pickup_distance_m']:.1f} m"
            ),
        ).add_to(walking_layer)

    walking_layer.add_to(route_map)

    # -------------------------------------
    # 4. Actual road-network bus routes
    # -------------------------------------

    route_records = []

    legend_items = []

    assigned_students = set()

    bounds = [
        [
            float(school["latitude"]),
            float(school["longitude"]),
        ],
        [
            float(depot["latitude"]),
            float(depot["longitude"]),
        ],
    ]

    for route_number, route in enumerate(
        solution["routes"]
    ):

        color = ROUTE_COLORS[
            route_number % len(ROUTE_COLORS)
        ]

        bus_id = route["bus_id"]

        route_layer = folium.FeatureGroup(
            name=(
                f"{bus_id} — "
                f"{route['student_count']} students"
            ),
            show=True,
        )

        stop_nodes = [

            int(
                locations.iloc[index]["node_id"]
            )

            for index in route["stop_sequence"]
        ]

        geometry = build_multistop_geometry(
            graph,
            stop_nodes,
        )

        coordinates = [

            [float(lat), float(lon)]

            for lon, lat in geometry["coordinates"]
        ]

        bounds.extend(coordinates)

        geometry_distance = (
            geometry["distance_m"] / 1000
        )

        distance_matches = math.isclose(
            geometry_distance,
            route["distance_km"],
            rel_tol=1e-7,
            abs_tol=1e-6,
        )

        if not distance_matches:

            raise ValueError(
                f"Route geometry distance mismatch: "
                f"{bus_id}"
            )

        fuel = calculate_route_fuel_cost(
            route,
            price,
        )

        route_popup = f"""
        <div style="width:250px;font-family:Arial">
            <h4 style="color:{color}">
                {safe(bus_id)}
            </h4>
            <b>Bus type:</b>
            {safe(route["bus_type"])}<br>

            <b>Students:</b>
            {route["student_count"]}/{route["bus_capacity"]}<br>

            <b>Distance:</b>
            {route["distance_km"]:.2f} km<br>

            <b>Driving time:</b>
            {route["driving_time_minutes"]:.2f} min<br>

            <b>Operation time:</b>
            {route["operation_time_minutes"]:.2f} min<br>

            <b>Departure:</b>
            {safe(route["departure_time"])}<br>

            <b>School arrival:</b>
            {safe(route["arrival_time"])}<br>

            <b>Estimated fuel:</b>
            {fuel["estimated_fuel_liters"]:.2f} L<br>

            <b>Estimated fuel cost:</b>
            {fuel["estimated_fuel_cost_qar"]:.2f} QAR<br>

            <b>Maximum student ride:</b>
            {route["max_ride_time_minutes"]:.2f} min<br>

            <b>Feasible:</b>
            {safe(route["is_feasible"])}
        </div>
        """

        folium.PolyLine(
            locations=coordinates,
            color=color,
            weight=5,
            opacity=0.85,
            tooltip=(
                f"{bus_id} | "
                f"{route['distance_km']:.2f} km | "
                f"{route['student_count']} students"
            ),
            popup=folium.Popup(
                route_popup,
                max_width=320,
            ),
        ).add_to(route_layer)

        # ---------------------------------
        # 5. Numbered student pickup stops
        # ---------------------------------

        journeys = {

            str(journey["student_id"]): journey

            for journey in route["student_journeys"]
        }

        for order, index in enumerate(
            route["stop_sequence"][1:-1],
            start=1,
        ):

            location = locations.iloc[index]

            student_id = str(
                location["student_id"]
            )

            assigned_students.add(student_id)

            journey = journeys[student_id]

            compliant = journey[
                "within_ride_time_limit"
            ]

            marker_color = (
                color if compliant else "#DC2626"
            )

            marker_html = f"""
            <div style="
                background:{marker_color};
                color:white;
                border:2px solid white;
                border-radius:50%;
                width:23px;
                height:23px;
                line-height:19px;
                text-align:center;
                font-size:10px;
                font-weight:bold;
                box-shadow:0 1px 4px #0005;
            ">{order}</div>
            """

            student_popup = f"""
            <div style="width:240px;font-family:Arial">
                <h4>{safe(student_id)}</h4>

                <b>Bus:</b> {safe(bus_id)}<br>

                <b>Pickup order:</b> {order}<br>

                <b>Pickup departure:</b>
                {safe(journey["pickup_time"])}<br>

                <b>School arrival:</b>
                {safe(journey["school_arrival_time"])}<br>

                <b>Ride time:</b>
                {journey["ride_time_minutes"]:.2f} min<br>

                <b>Direct travel:</b>
                {journey["direct_travel_time_minutes"]:.2f} min<br>

                <b>Maximum allowed:</b>
                {journey["max_allowed_ride_time_minutes"]:.0f} min<br>

                <b>Within limit:</b>
                {safe(compliant)}<br>

                <b>Data:</b> Synthetic student
            </div>
            """

            folium.Marker(
                location=[
                    float(location["latitude"]),
                    float(location["longitude"]),
                ],
                icon=folium.DivIcon(
                    html=marker_html,
                    icon_size=(23, 23),
                    icon_anchor=(11, 11),
                ),
                tooltip=(
                    f"{bus_id} | Stop {order} | "
                    f"{student_id}"
                ),
                popup=folium.Popup(
                    student_popup,
                    max_width=300,
                ),
            ).add_to(route_layer)

        route_layer.add_to(route_map)

        route_records.append({

            "bus_id": bus_id,

            "color": color,

            "student_count":
                route["student_count"],

            "route_distance_km":
                route["distance_km"],

            "geometry_distance_km":
                geometry_distance,

            "distance_matches":
                distance_matches,

            "road_edge_count":
                geometry["edge_count"],

            "coordinate_count":
                len(coordinates),

            "pickup_marker_count":
                len(route["stop_sequence"]) - 2,
        })

        legend_items.append(
            f"""
            <div style="margin:6px 0">
                <span style="
                    display:inline-block;
                    width:12px;
                    height:12px;
                    background:{color};
                    border-radius:3px;
                    margin-right:7px;
                "></span>
                <b>{safe(bus_id)}</b>
                — {route["student_count"]} students
                — {route["distance_km"]:.1f} km
            </div>
            """
        )

    # -------------------------------------
    # 6. Unassigned students
    # -------------------------------------

    unassigned_layer = folium.FeatureGroup(
        name="Unassigned Students",
        show=True,
    )

    unassigned = set(
        solution["unassigned_students"]
    )

    for _, student in students.iterrows():

        student_id = str(
            student["student_id"]
        )

        if student_id not in unassigned:
            continue

        folium.CircleMarker(
            location=[
                float(student["pickup_latitude"]),
                float(student["pickup_longitude"]),
            ],
            radius=7,
            color="#DC2626",
            fill=True,
            fill_color="#FEE2E2",
            fill_opacity=0.9,
            weight=2,
            tooltip=f"{student_id} — Unassigned",
        ).add_to(unassigned_layer)

    unassigned_layer.add_to(route_map)

    # -------------------------------------
    # 7. Map legend
    # -------------------------------------

    legend_html = f"""
    <div style="
        position:fixed;
        bottom:30px;
        left:20px;
        z-index:9999;
        background:white;
        color:#1E293B;
        padding:14px;
        border-radius:10px;
        box-shadow:0 2px 12px #0002;
        font-family:Arial;
        font-size:12px;
        max-width:300px;
        max-height:35vh;
        overflow-y:auto;
    ">
        <div style="
            font-weight:bold;
            font-size:14px;
            margin-bottom:6px;
        ">
            SCHOOL BUS ROUTES
        </div>

        <div style="color:#64748B">
            {safe(solution["algorithm"])}
        </div>

        <hr style="margin:8px 0">

        {"".join(legend_items)}

        <hr style="margin:8px 0">

        <b>Students:</b>
        {solution["assigned_student_count"]}
        / {solution["student_count"]}<br>

        <b>Total distance:</b>
        {solution["total_distance_km"]:.2f} km<br>

        <b>Used buses:</b>
        {solution["used_bus_count"]}<br>

        <b>Feasible:</b>
        {safe(solution["is_feasible"])}

        <div style="
            margin-top:8px;
            color:#64748B;
            font-size:10px;
        ">
            © OpenStreetMap contributors · {"Local road network (no raster tiles)" if standalone else "Online basemap"}
        </div>
    </div>
    """

    route_map.get_root().html.add_child(
        Element(legend_html)
    )

    folium.LayerControl(
        position="topright",
        collapsed=True,
    ).add_to(route_map)

    route_map.fit_bounds(
        bounds,
        padding=(30, 30),
    )

    metadata = {

        "algorithm":
            solution["algorithm"],

        "route_count":
            len(route_records),

        "assigned_student_markers":
            len(assigned_students),

        "unassigned_student_markers":
            len(unassigned),

        "home_markers":
            len(students),

        "routes":
            route_records,
    }

    return route_map, metadata


def main():

    started = time.perf_counter()

    print("=" * 70)
    print("INTERACTIVE SCHOOL BUS ROUTE MAP")
    print("=" * 70)

    config = load_config()

    students = load_default_students()

    scenario = get_scenario_matrices(
        students
    )

    print("\nLoading road network...")

    graph = load_road_network()

    print("Road nodes:", graph.number_of_nodes())

    print("Road edges:", graph.number_of_edges())

    solution_path = (
        RESULTS_DIR / "optimised_solution.json"
    )

    with solution_path.open(
        "r",
        encoding="utf-8",
    ) as file:

        solution = json.load(file)

    if not solution["is_feasible"]:

        raise ValueError(
            "Default optimised solution is not feasible."
        )

    print("\nBuilding actual road geometries...")

    route_map, metadata = create_route_map(
        graph=graph,
        scenario=scenario,
        students=students,
        solution=solution,
        config=config,
        standalone=True,
    )

    print("\n===== ROUTE GEOMETRY SUMMARY =====")

    for route in metadata["routes"]:

        print(
            f"{route['bus_id']} | "
            f"{route['student_count']} students | "
            f"{route['geometry_distance_km']:.3f} km | "
            f"{route['road_edge_count']} road edges | "
            f"{route['coordinate_count']} coordinates"
        )

    checks = {

        "Correct route count":
            metadata["route_count"]
            == solution["used_bus_count"],

        "Correct assigned student markers":
            metadata["assigned_student_markers"]
            == solution["assigned_student_count"],

        "Correct unassigned student markers":
            metadata["unassigned_student_markers"]
            == len(solution["unassigned_students"]),

        "Correct home marker count":
            metadata["home_markers"] == len(students),

        "All geometry distances match":
            all(
                route["distance_matches"]
                for route in metadata["routes"]
            ),

        "Actual road edges available":
            all(
                route["road_edge_count"] > 0
                for route in metadata["routes"]
            ),

        "Valid route coordinates":
            all(
                route["coordinate_count"] >= 2
                for route in metadata["routes"]
            ),

        "Correct pickup marker counts":
            all(
                route["pickup_marker_count"]
                == route["student_count"]
                for route in metadata["routes"]
            ),

        "Unique route colours":
            len({
                route["color"]
                for route in metadata["routes"]
            }) == metadata["route_count"],

        "Complete student marker accounting":
            metadata["assigned_student_markers"]
            + metadata["unassigned_student_markers"]
            == len(students),
    }

    print("\n===== VALIDATION CHECKS =====")

    for name, passed in checks.items():

        print(
            f"[{'PASS' if passed else 'FAIL'}] {name}"
        )

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    map_path = (
        RESULTS_DIR
        / "optimised_route_map.html"
    )

    route_map.save(str(map_path))

    report_path = (
        BASE_DIR
        / "data"
        / "processed"
        / "interactive_map_summary.json"
    )

    report = {

        **metadata,

        "total_checks":
            len(checks),

        "passed_checks":
            sum(checks.values()),

        "failed_checks":
            len(checks) - sum(checks.values()),

        "all_checks_passed":
            all(checks.values()),

        "generation_time_seconds":
            time.perf_counter() - started,

        "map_size_kb":
            map_path.stat().st_size / 1024,

        "road_geometry_source":
            "OpenStreetMap road network",

        "map_path":
            "data/results/optimised_route_map.html",
    }

    with report_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )

    print("\n===== FINAL SUMMARY =====")

    print("Total checks:", len(checks))

    print("Passed checks:", sum(checks.values()))

    print(
        "Failed checks:",
        len(checks) - sum(checks.values()),
    )

    print(
        "Generation time:",
        f"{report['generation_time_seconds']:.3f} seconds",
    )

    print(
        "Map size:",
        f"{report['map_size_kb']:.2f} KB",
    )

    print("\n===== SAVED FILES =====")

    print(map_path)

    print(report_path)

    if not all(checks.values()):

        raise RuntimeError(
            "Interactive map validation failed."
        )

    print(
        "\nInteractive route map "
        "generated successfully."
    )


if __name__ == "__main__":

    main()
