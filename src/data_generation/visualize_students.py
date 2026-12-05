import argparse
import html
import json
from pathlib import Path

import folium
import geopandas as gpd
import pandas as pd

from folium.plugins import Fullscreen, MiniMap


BASE_DIR = Path(__file__).resolve().parents[2]

CONFIG_PATH = BASE_DIR / "config" / "scenario.json"

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
SYNTHETIC_DIR = BASE_DIR / "data" / "synthetic"
RESULTS_DIR = BASE_DIR / "data" / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def load_json(path):

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def create_student_map(
    students,
    config,
    random_seed=42,
):

    school = config["school"]
    depot = config["depot"]
    settings = config["students"]

    student_count = len(students)

    school_location = [
        school["latitude"],
        school["longitude"],
    ]

    depot_location = [
        depot["latitude"],
        depot["longitude"],
    ]

    locations = pd.read_csv(
        PROCESSED_DIR / "routing_locations.csv"
    )

    school_access = locations.loc[
        locations["location_type"] == "school"
    ].iloc[0]

    school_boundary = gpd.read_file(
        RAW_DIR / "school_boundary.geojson"
    ).to_crs("EPSG:4326")

    catchment = gpd.read_file(
        PROCESSED_DIR / "student_catchment.geojson"
    ).to_crs("EPSG:4326")

    # --------------------------------------------------
    # 1. Base map
    # --------------------------------------------------

    student_map = folium.Map(
        location=school_location,
        zoom_start=12,
        tiles="OpenStreetMap",
        control_scale=True,
        prefer_canvas=True,
    )

    # --------------------------------------------------
    # 2. Catchment area
    # --------------------------------------------------

    catchment_layer = folium.FeatureGroup(
        name="Student Catchment Area",
        show=True,
    )

    folium.GeoJson(
        catchment.to_json(),
        style_function=lambda feature: {
            "color": "#0D9488",
            "weight": 2,
            "dashArray": "8, 6",
            "fillColor": "#0D9488",
            "fillOpacity": 0.04,
        },
        tooltip=(
            f'{settings["catchment_radius_km"]} km '
            "Student Catchment Area"
        ),
    ).add_to(catchment_layer)

    catchment_layer.add_to(student_map)

    # --------------------------------------------------
    # 3. School
    # --------------------------------------------------

    school_layer = folium.FeatureGroup(
        name="School and Access Node",
        show=True,
    )

    folium.GeoJson(
        school_boundary.to_json(),
        style_function=lambda feature: {
            "color": "#DC2626",
            "weight": 2,
            "fillColor": "#DC2626",
            "fillOpacity": 0.15,
        },
        tooltip="School Campus Boundary",
    ).add_to(school_layer)

    folium.Marker(
        location=school_location,
        tooltip=school["name"],
        popup=folium.Popup(
            f"""
            <b>{html.escape(school["name"])}</b><br>
            Location: Real school<br>
            Bell time: {school["bell_time"]}<br>
            Target arrival: {school["target_arrival_time"]}<br>
            Students: {student_count}<br>
            OSM ID: {school["osm_id"]}
            """,
            max_width=300,
        ),
        icon=folium.Icon(
            color="red",
            icon="graduation-cap",
            prefix="fa",
        ),
    ).add_to(school_layer)

    folium.CircleMarker(
        location=[
            float(school_access["latitude"]),
            float(school_access["longitude"]),
        ],
        radius=6,
        color="#DC2626",
        fill=True,
        fill_color="#FFFFFF",
        fill_opacity=1,
        tooltip="Modelled School Access Node",
        popup=(
            f'Node: {school["routing_node_id"]}<br>'
            "Actual bus entrance not verified."
        ),
    ).add_to(school_layer)

    school_layer.add_to(student_map)

    # --------------------------------------------------
    # 4. Synthetic depot
    # --------------------------------------------------

    depot_layer = folium.FeatureGroup(
        name="Synthetic Depot",
        show=True,
    )

    folium.Marker(
        location=depot_location,
        tooltip="Synthetic School Bus Depot",
        popup=folium.Popup(
            f"""
            <b>Synthetic School Bus Depot</b><br>
            Node ID: {depot["node_id"]}<br>
            Data type: Synthetic<br>
            Not an actual Mowasalat facility.
            """,
            max_width=280,
        ),
        icon=folium.Icon(
            color="purple",
            icon="bus",
            prefix="fa",
        ),
    ).add_to(depot_layer)

    depot_layer.add_to(student_map)

    # --------------------------------------------------
    # 5. Student layers
    # --------------------------------------------------

    home_layer = folium.FeatureGroup(
        name=f"Student Homes ({student_count})",
        show=True,
    )

    pickup_layer = folium.FeatureGroup(
        name=f"Pickup Points ({student_count})",
        show=True,
    )

    connection_layer = folium.FeatureGroup(
        name="Home-to-Pickup Connections",
        show=True,
    )

    for student in students.itertuples(index=False):

        home_location = [
            float(student.home_latitude),
            float(student.home_longitude),
        ]

        pickup_location = [
            float(student.pickup_latitude),
            float(student.pickup_longitude),
        ]

        student_id = html.escape(
            str(student.student_id)
        )

        popup_content = f"""
        <div style="font-family:Arial; min-width:220px;">
            <h4 style="color:#0D9488;">
                {student_id}
            </h4>

            <b>Home candidate:</b>
            {html.escape(str(student.candidate_id))}<br>

            <b>Pickup location:</b>
            {html.escape(str(student.pickup_location_id))}<br>

            <b>OSM pickup node:</b>
            {student.pickup_node_id}<br>

            <b>Home-to-pickup:</b>
            {student.home_to_pickup_distance_m:.2f} m<br>

            <b>Home-to-school:</b>
            {student.distance_to_school_m / 1000:.3f} km<br>

            <b>Seat demand:</b>
            {student.demand}<br>

            <b>Pickup service:</b>
            {student.pickup_service_seconds} sec<br>

            <b>Maximum ride time:</b>
            {student.max_ride_time_minutes} min<br>

            <b>Target arrival:</b>
            {student.target_arrival_time}<br>

            <b>Data type:</b> Synthetic<br>

            <hr>

            <small>
                Distances are straight-line estimates.
                Actual route times are not yet calculated.
            </small>
        </div>
        """

        # Student home marker.

        folium.CircleMarker(
            location=home_location,
            radius=5,
            color="#1D4ED8",
            weight=1,
            fill=True,
            fill_color="#2563EB",
            fill_opacity=0.85,
            tooltip=f"{student_id} | Home",
            popup=folium.Popup(
                popup_content,
                max_width=320,
            ),
        ).add_to(home_layer)

        # Student pickup marker.

        folium.CircleMarker(
            location=pickup_location,
            radius=5,
            color="#D97706",
            weight=1,
            fill=True,
            fill_color="#F59E0B",
            fill_opacity=0.95,
            tooltip=f"{student_id} | Pickup",
            popup=folium.Popup(
                popup_content,
                max_width=320,
            ),
        ).add_to(pickup_layer)

        # Straight-line home-to-pickup connection.
        # This is not a pedestrian or vehicle route.

        folium.PolyLine(
            locations=[
                home_location,
                pickup_location,
            ],
            color="#64748B",
            weight=1.5,
            opacity=0.7,
            dash_array="4, 4",
            tooltip=(
                f"{student_id}: "
                f"{student.home_to_pickup_distance_m:.2f} m"
            ),
        ).add_to(connection_layer)

    connection_layer.add_to(student_map)
    home_layer.add_to(student_map)
    pickup_layer.add_to(student_map)

    # --------------------------------------------------
    # 6. Scenario information panel
    # --------------------------------------------------

    mean_pickup = students[
        "home_to_pickup_distance_m"
    ].mean()

    max_pickup = students[
        "home_to_pickup_distance_m"
    ].max()

    mean_school = students[
        "distance_to_school_m"
    ].mean() / 1000

    information_panel = f"""
    <div style="
        position:fixed;
        top:12px;
        left:50%;
        transform:translateX(-50%);
        z-index:9999;
        background:white;
        padding:14px 22px;
        border-radius:10px;
        box-shadow:0 2px 12px rgba(0,0,0,0.18);
        font-family:Arial;
        color:#1E293B;
        max-width:80vw;
        pointer-events:none;
    ">
        <div style="
            font-size:17px;
            font-weight:bold;
            color:#0D9488;
        ">
            School Bus Route Optimisation
        </div>

        <div style="font-size:12px;margin-top:4px;">
            Synthetic Student Distribution |
            Doha, Qatar
        </div>

        <hr style="border:0;border-top:1px solid #E2E8F0;">

        <div style="font-size:12px;line-height:1.7;">
            <b>Students:</b> {student_count}
            &nbsp; | &nbsp;
            <b>Seed:</b> {random_seed}
            <br>

            <b>Average pickup distance:</b>
            {mean_pickup:.2f} m
            <br>

            <b>Maximum pickup distance:</b>
            {max_pickup:.2f} m
            <br>

            <b>Average home-to-school distance:</b>
            {mean_school:.3f} km
        </div>
    </div>
    """

    student_map.get_root().html.add_child(
        folium.Element(information_panel)
    )

    # --------------------------------------------------
    # 7. Map legend
    # --------------------------------------------------

    legend = """
    <div style="
        position:fixed;
        bottom:30px;
        left:15px;
        z-index:9999;
        background:white;
        padding:14px;
        border-radius:8px;
        box-shadow:0 2px 10px rgba(0,0,0,0.15);
        font-family:Arial;
        font-size:12px;
        color:#1E293B;
        line-height:1.9;
    ">
        <b>Map Legend</b><br>

        <span style="color:#DC2626;">&#9679;</span>
        School<br>

        <span style="color:#7C3AED;">&#9679;</span>
        Synthetic Depot<br>

        <span style="color:#2563EB;">&#9679;</span>
        Student Home<br>

        <span style="color:#F59E0B;">&#9679;</span>
        Pickup Point<br>

        <span style="color:#64748B;">&#9476;&#9476;</span>
        Home-to-Pickup Link<br>

        <span style="color:#0D9488;">&#9476;&#9476;</span>
        Catchment Boundary<br>

        <hr style="border:0;border-top:1px solid #E2E8F0;">

        <small>
            Synthetic student locations<br>
            Not actual bus stops or student addresses<br>
            Links represent straight-line distances
        </small>
    </div>
    """

    student_map.get_root().html.add_child(
        folium.Element(legend)
    )

    # --------------------------------------------------
    # 8. Map controls
    # --------------------------------------------------

    Fullscreen(
        position="topleft",
        title="Full Screen",
        title_cancel="Exit Full Screen",
    ).add_to(student_map)

    MiniMap(
        toggle_display=True,
        position="bottomright",
    ).add_to(student_map)

    folium.LayerControl(
        position="topright",
        collapsed=False,
    ).add_to(student_map)

    # Fit map to all scenario locations.

    all_latitudes = (
        students["home_latitude"].tolist()
        + students["pickup_latitude"].tolist()
        + [
            school["latitude"],
            depot["latitude"],
            float(school_access["latitude"]),
        ]
    )

    all_longitudes = (
        students["home_longitude"].tolist()
        + students["pickup_longitude"].tolist()
        + [
            school["longitude"],
            depot["longitude"],
            float(school_access["longitude"]),
        ]
    )

    student_map.fit_bounds(
        [
            [
                min(all_latitudes),
                min(all_longitudes),
            ],
            [
                max(all_latitudes),
                max(all_longitudes),
            ],
        ],
        padding=(30, 30),
    )

    return student_map


def main():

    config = load_json(CONFIG_PATH)

    parser = argparse.ArgumentParser(
        description="Visualize synthetic student locations."
    )

    parser.add_argument(
        "--count",
        type=int,
        default=config["students"]["default_count"],
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=config["students"]["random_seed"],
    )

    args = parser.parse_args()

    student_path = (
        SYNTHETIC_DIR
        / f"students_{args.count}_seed_{args.seed}.csv"
    )

    if not student_path.exists():

        raise FileNotFoundError(
            "Student dataset not found. "
            "Generate the requested scenario first."
        )

    students = pd.read_csv(student_path)

    if len(students) != args.count:
        raise ValueError("Student count mismatch.")

    if students.isna().any().any():
        raise ValueError("Missing student data.")

    if not students["pickup_node_id"].is_unique:
        raise ValueError(
            "Individual pickup nodes must be unique."
        )

    print("=" * 70)
    print("SYNTHETIC STUDENT DISTRIBUTION MAP")
    print("=" * 70)

    print("\n===== SCENARIO =====")

    print("Students:", len(students))
    print("Random seed:", args.seed)
    print("School:", config["school"]["name"])

    print("\n===== GENERATING MAP =====")

    student_map = create_student_map(
        students=students,
        config=config,
        random_seed=args.seed,
    )

    map_path = (
        RESULTS_DIR
        / f"student_distribution_{args.count}_seed_{args.seed}.html"
    )

    student_map.save(str(map_path))

    print("\n===== MAP SUMMARY =====")

    print("Student home markers:", len(students))

    print(
        "Pickup point markers:",
        students["pickup_node_id"].nunique(),
    )

    print(
        "Home-to-pickup connections:",
        len(students),
    )

    print("School markers: 1")
    print("School access markers: 1")
    print("Depot markers: 1")

    print(
        "Map file size:",
        f"{map_path.stat().st_size / 1024:.2f} KB",
    )

    print("\n===== SAVED FILE =====")
    print(map_path)

    print(
        "\nStudent distribution map "
        "generated successfully."
    )

    print("Visual inspection is required.")


if __name__ == "__main__":
    main()