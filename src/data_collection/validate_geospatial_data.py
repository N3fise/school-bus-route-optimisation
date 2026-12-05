import json
from datetime import datetime, timezone
from pathlib import Path

import folium
import geopandas as gpd
import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd

from folium.plugins import Fullscreen, MeasureControl, MiniMap
from shapely.geometry import Point


BASE_DIR = Path(__file__).resolve().parents[2]

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
RESULTS_DIR = BASE_DIR / "data" / "results"
CONFIG_PATH = BASE_DIR / "config" / "scenario.json"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

PROJECTED_CRS = "EPSG:32639"


def load_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


print("=" * 70)
print("GEOSPATIAL DATA VALIDATION")
print("=" * 70)


# --------------------------------------------------
# 1. Load geospatial datasets
# --------------------------------------------------

config = load_json(CONFIG_PATH)

summary = load_json(
    PROCESSED_DIR / "geospatial_dataset_summary.json"
)

pickup_metadata = load_json(
    PROCESSED_DIR / "pickup_validation_metadata.json"
)

school = config["school"]
depot = config["depot"]

G = ox.load_graphml(
    PROCESSED_DIR / "road_network.graphml"
)

school_boundary = gpd.read_file(
    RAW_DIR / "school_boundary.geojson"
)

residential = gpd.read_file(
    RAW_DIR / "residential_areas.geojson"
)

water = gpd.read_file(
    RAW_DIR / "water_areas.geojson"
)

catchment = gpd.read_file(
    PROCESSED_DIR / "student_catchment.geojson"
)

homes = gpd.read_file(
    PROCESSED_DIR / "validated_home_points.geojson"
)

pickups = gpd.read_file(
    PROCESSED_DIR / "validated_pickup_points.geojson"
)

pickup_roads = gpd.read_file(
    PROCESSED_DIR / "eligible_pickup_roads.geojson"
)

locations = pd.read_csv(
    PROCESSED_DIR / "routing_locations.csv"
)

nodes, roads = ox.graph_to_gdfs(G)

print("\n===== LOADED DATASETS =====")

print("Road nodes:", len(nodes))
print("Road edges:", len(roads))
print("Residential areas:", len(residential))
print("Water polygons:", len(water))
print("Validated homes:", len(homes))
print("Pickup points:", len(pickups))
print("Eligible pickup roads:", len(pickup_roads))
print("Routing locations:", len(locations))


# --------------------------------------------------
# 2. Validation framework
# --------------------------------------------------

checks = []


def validate(name, condition):

    passed = bool(condition)

    checks.append({
        "check": name,
        "passed": passed,
    })

    status = "PASS" if passed else "FAIL"

    print(f"[{status}] {name}")


print("\n===== DATA QUALITY CHECKS =====")

validate(
    "Road graph is directed",
    G.is_directed(),
)

validate(
    "Road graph is strongly connected",
    nx.is_strongly_connected(G),
)

validate(
    "Road node count matches metadata",
    len(nodes) == summary["road_network"]["node_count"],
)

validate(
    "Road edge count matches metadata",
    len(roads) == summary["road_network"]["edge_count"],
)

validate(
    "School is verified",
    school["verified"],
)

validate(
    "Depot is synthetic",
    depot["data_source"] == "Synthetic",
)

validate(
    "Home candidate IDs are unique",
    not homes["candidate_id"].duplicated().any(),
)

validate(
    "Pickup node IDs are unique",
    not pickups["pickup_node_id"].duplicated().any(),
)

validate(
    "Routing location IDs are unique",
    not locations["location_id"].duplicated().any(),
)

validate(
    "Routing node IDs are unique",
    not locations["node_id"].duplicated().any(),
)

validate(
    "No missing routing location values",
    not locations.isna().any().any(),
)

validate(
    "All routing nodes exist in graph",
    set(locations["node_id"].astype(int)).issubset(
        G.nodes
    ),
)

validate(
    "Sufficient home candidates",
    len(homes) >= config["students"]["max_count"],
)

validate(
    "Sufficient unique pickup nodes",
    len(pickups) >= config["students"]["max_count"],
)

validate(
    "Home count matches metadata",
    len(homes) == pickup_metadata[
        "validated_candidate_count"
    ],
)

validate(
    "Pickup count matches metadata",
    len(pickups) == pickup_metadata[
        "unique_assigned_pickup_nodes"
    ],
)

validate(
    "All road lengths are positive and finite",
    all(
        np.isfinite(float(edge["length"]))
        and float(edge["length"]) > 0
        for _, _, edge in G.edges(data=True)
    ),
)

validate(
    "All travel times are positive and finite",
    all(
        np.isfinite(float(edge["travel_time"]))
        and float(edge["travel_time"]) > 0
        for _, _, edge in G.edges(data=True)
    ),
)


# --------------------------------------------------
# 3. Spatial validation
# --------------------------------------------------

print("\n===== SPATIAL CHECKS =====")

homes_m = homes.to_crs(PROJECTED_CRS)
pickups_m = pickups.to_crs(PROJECTED_CRS)

school_point_m = gpd.GeoSeries(
    [
        Point(
            school["longitude"],
            school["latitude"],
        )
    ],
    crs="EPSG:4326",
).to_crs(PROJECTED_CRS).iloc[0]

radius_m = (
    config["students"]["catchment_radius_km"] * 1000
)

school_distances = homes_m.geometry.distance(
    school_point_m
)

validate(
    "All homes are within catchment radius",
    (school_distances <= radius_m + 0.1).all(),
)

school_union = (
    school_boundary.to_crs(PROJECTED_CRS)
    .geometry.union_all()
)

validate(
    "No homes inside school campus",
    not homes_m.geometry.intersects(
        school_union
    ).any(),
)

validate(
    "No pickup points inside school campus",
    not pickups_m.geometry.intersects(
        school_union
    ).any(),
)

if not water.empty:

    water_union = (
        water.to_crs(PROJECTED_CRS)
        .geometry.union_all()
    )

    validate(
        "No homes intersect mapped water",
        not homes_m.geometry.intersects(
            water_union
        ).any(),
    )

    validate(
        "No pickup points intersect mapped water",
        not pickups_m.geometry.intersects(
            water_union
        ).any(),
    )

# Recalculate home-to-pickup distances.
pickup_coordinates = pickups_m.set_index(
    "pickup_node_id"
).geometry

assigned_geometry = gpd.GeoSeries(
    homes_m["pickup_node_id"].map(
        pickup_coordinates
    ),
    index=homes_m.index,
    crs=PROJECTED_CRS,
)

calculated_distances = homes_m.geometry.distance(
    assigned_geometry
)

validate(
    "All pickup assignments have valid coordinates",
    np.isfinite(calculated_distances).all(),
)

max_pickup_distance = pickup_metadata[
    "maximum_home_to_pickup_distance_m"
]

validate(
    "All home-to-pickup distances satisfy limit",
    (calculated_distances <= max_pickup_distance + 0.1).all(),
)

validate(
    "Stored pickup distances match recalculated values",
    np.allclose(
        calculated_distances.to_numpy(),
        homes["home_to_pickup_distance_m"].to_numpy(),
        atol=0.1,
        rtol=0,
    ),
)

# Check routing coordinates against graph coordinates.
coordinate_consistency = all(
    np.isclose(
        row.latitude,
        float(G.nodes[int(row.node_id)]["y"]),
        atol=1e-7,
        rtol=0,
    )
    and np.isclose(
        row.longitude,
        float(G.nodes[int(row.node_id)]["x"]),
        atol=1e-7,
        rtol=0,
    )
    for row in locations.itertuples(index=False)
)

validate(
    "Routing coordinates match road graph",
    coordinate_consistency,
)

for name, dataset in [
    ("School boundary", school_boundary),
    ("Residential areas", residential),
    ("Water areas", water),
    ("Home points", homes),
    ("Pickup points", pickups),
    ("Road network", roads),
]:

    validate(
        f"{name} geometries are valid",
        (
            dataset.geometry.notna()
            & ~dataset.geometry.is_empty
            & dataset.geometry.is_valid
        ).all(),
    )


# --------------------------------------------------
# 4. Save validation report
# --------------------------------------------------

passed_count = sum(
    check["passed"] for check in checks
)

failed_count = len(checks) - passed_count

validation_report = {
    "total_checks": len(checks),
    "passed_checks": passed_count,
    "failed_checks": failed_count,
    "all_checks_passed": failed_count == 0,
    "checks": checks,
    "validation_date": (
        datetime.now(timezone.utc).date().isoformat()
    ),
    "limitations": [
        "Water checks use mapped OSM water polygons.",
        "Pickup distances are straight-line distances.",
        "Physical stopping safety is not verified.",
        "School access node is provisional.",
        "Depot is a synthetic routing origin.",
        "Visual inspection must be performed separately.",
    ],
}

report_path = (
    PROCESSED_DIR / "geospatial_validation_report.json"
)

with report_path.open("w", encoding="utf-8") as file:

    json.dump(
        validation_report,
        file,
        indent=4,
        ensure_ascii=False,
    )

print("\n===== VALIDATION SUMMARY =====")
print("Total checks:", len(checks))
print("Passed checks:", passed_count)
print("Failed checks:", failed_count)

if failed_count > 0:

    raise ValueError(
        "Geospatial validation failed. "
        "Review the validation report."
    )


# --------------------------------------------------
# 5. Create interactive validation map
# --------------------------------------------------

print("\n===== GENERATING VALIDATION MAP =====")

validation_map = folium.Map(
    location=[
        school["latitude"],
        school["longitude"],
    ],
    zoom_start=12,
    tiles="OpenStreetMap",
    control_scale=True,
    prefer_canvas=True,
)

Fullscreen().add_to(validation_map)

MeasureControl(
    position="topleft",
    primary_length_unit="meters",
    secondary_length_unit="kilometers",
).add_to(validation_map)

MiniMap(
    toggle_display=True,
).add_to(validation_map)


# --------------------------------------------------
# 6. Catchment area
# --------------------------------------------------

folium.GeoJson(
    catchment.to_crs("EPSG:4326").to_json(),
    name="5 km Catchment Area",
    style_function=lambda feature: {
        "color": "#0d9488",
        "weight": 2,
        "fillOpacity": 0.03,
        "dashArray": "8, 6",
    },
    show=True,
).add_to(validation_map)


# --------------------------------------------------
# 7. Road network
# --------------------------------------------------

roads_export = roads[
    ["geometry"]
].copy().to_crs("EPSG:4326")

folium.GeoJson(
    roads_export.to_json(),
    name="Full Road Network",
    style_function=lambda feature: {
        "color": "#64748b",
        "weight": 1,
        "opacity": 0.45,
    },
    show=False,
).add_to(validation_map)

folium.GeoJson(
    pickup_roads[
        ["geometry"]
    ].to_crs("EPSG:4326").to_json(),
    name="Eligible Pickup Roads",
    style_function=lambda feature: {
        "color": "#0d9488",
        "weight": 2,
        "opacity": 0.65,
    },
    show=False,
).add_to(validation_map)


# --------------------------------------------------
# 8. Residential and water areas
# --------------------------------------------------

folium.GeoJson(
    residential[
        ["geometry"]
    ].to_crs("EPSG:4326").to_json(),
    name="Residential Areas",
    style_function=lambda feature: {
        "color": "#16a34a",
        "weight": 1,
        "fillColor": "#16a34a",
        "fillOpacity": 0.15,
    },
    show=True,
).add_to(validation_map)

if not water.empty:

    folium.GeoJson(
        water[
            ["geometry"]
        ].to_crs("EPSG:4326").to_json(),
        name="Water Areas",
        style_function=lambda feature: {
            "color": "#0891b2",
            "weight": 1,
            "fillColor": "#06b6d4",
            "fillOpacity": 0.35,
        },
        show=False,
    ).add_to(validation_map)


# --------------------------------------------------
# 9. School campus and reference node
# --------------------------------------------------

school_layer = folium.FeatureGroup(
    name="School and Access Node",
    show=True,
)

folium.GeoJson(
    school_boundary[
        ["geometry"]
    ].to_crs("EPSG:4326").to_json(),
    style_function=lambda feature: {
        "color": "#dc2626",
        "weight": 3,
        "fillColor": "#dc2626",
        "fillOpacity": 0.25,
    },
).add_to(school_layer)

folium.Marker(
    location=[
        school["latitude"],
        school["longitude"],
    ],
    tooltip=school["name"],
    popup=(
        "Doha College - Al Wajba Campus"
        "<br>Real school location"
    ),
    icon=folium.Icon(
        color="red",
        icon="graduation-cap",
        prefix="fa",
    ),
).add_to(school_layer)

school_access = locations[
    locations["location_type"] == "school"
].iloc[0]

folium.CircleMarker(
    location=[
        school_access["latitude"],
        school_access["longitude"],
    ],
    radius=6,
    color="#991b1b",
    fill=True,
    fill_opacity=1,
    tooltip="Modelled school access node",
    popup=(
        "Provisional routing access point."
        "<br>Not a verified bus entrance."
    ),
).add_to(school_layer)

school_layer.add_to(validation_map)


# --------------------------------------------------
# 10. Synthetic depot
# --------------------------------------------------

depot_layer = folium.FeatureGroup(
    name="Synthetic Depot",
    show=True,
)

folium.Marker(
    location=[
        depot["latitude"],
        depot["longitude"],
    ],
    tooltip="Synthetic School Bus Depot",
    popup=(
        "Synthetic routing origin"
        "<br>Not an actual Mowasalat facility"
    ),
    icon=folium.Icon(
        color="purple",
        icon="bus",
        prefix="fa",
    ),
).add_to(depot_layer)

depot_layer.add_to(validation_map)


# --------------------------------------------------
# 11. Home candidates
# --------------------------------------------------

home_layer = folium.FeatureGroup(
    name=f"Validated Home Candidates ({len(homes)})",
    show=False,
)

for row in homes.itertuples(index=False):

    folium.CircleMarker(
        location=[
            row.home_latitude,
            row.home_longitude,
        ],
        radius=3,
        color="#2563eb",
        weight=1,
        fill=True,
        fill_opacity=0.65,
        tooltip=row.candidate_id,
        popup=(
            f"Candidate: {row.candidate_id}"
            f"<br>Building type: {row.building}"
            f"<br>Pickup distance: "
            f"{row.home_to_pickup_distance_m:.2f} m"
            "<br>Synthetic student home candidate"
        ),
    ).add_to(home_layer)

home_layer.add_to(validation_map)


# --------------------------------------------------
# 12. Pickup points
# --------------------------------------------------

pickup_layer = folium.FeatureGroup(
    name=f"Pickup Points ({len(pickups)})",
    show=True,
)

home_counts = homes.groupby(
    "pickup_node_id"
).size().to_dict()

for row in pickups.itertuples(index=False):

    candidate_count = home_counts.get(
        row.pickup_node_id,
        0,
    )

    folium.CircleMarker(
        location=[
            row.pickup_latitude,
            row.pickup_longitude,
        ],
        radius=4,
        color="#b45309",
        weight=1,
        fill=True,
        fill_color="#f59e0b",
        fill_opacity=0.85,
        tooltip=f"Pickup node: {row.pickup_node_id}",
        popup=(
            f"OSM Node: {row.pickup_node_id}"
            f"<br>Associated home candidates: "
            f"{candidate_count}"
            "<br>Modelled pickup point"
        ),
    ).add_to(pickup_layer)

pickup_layer.add_to(validation_map)


# --------------------------------------------------
# 13. Home-to-pickup connections
# --------------------------------------------------

connection_layer = folium.FeatureGroup(
    name="Home-to-Pickup Connections",
    show=False,
)

for row in homes.itertuples(index=False):

    folium.PolyLine(
        locations=[
            [
                row.home_latitude,
                row.home_longitude,
            ],
            [
                row.pickup_latitude,
                row.pickup_longitude,
            ],
        ],
        color="#2563eb",
        weight=1,
        opacity=0.4,
        dash_array="4, 5",
        tooltip=(
            f"Straight-line distance: "
            f"{row.home_to_pickup_distance_m:.2f} m"
        ),
    ).add_to(connection_layer)

connection_layer.add_to(validation_map)


# --------------------------------------------------
# 14. Map title and legend
# --------------------------------------------------

legend_html = """
<div style="
    position: fixed;
    bottom: 35px;
    left: 15px;
    z-index: 9999;
    background: white;
    padding: 15px;
    border: 1px solid #cbd5e1;
    border-radius: 8px;
    font-family: Arial, sans-serif;
    font-size: 12px;
    color: #1e293b;
    box-shadow: 0 2px 8px #0002;
">
    <b>School Bus Route Optimisation</b><br>
    Doha College - Al Wajba Campus<br>
    <hr>
    <span style="color:#dc2626">●</span> School<br>
    <span style="color:#7c3aed">●</span> Synthetic Depot<br>
    <span style="color:#2563eb">●</span> Home Candidates<br>
    <span style="color:#f59e0b">●</span> Pickup Points<br>
    <span style="color:#16a34a">■</span> Residential Areas<br>
    <span style="color:#0d9488">○</span> Catchment Area<br>
    <hr>
    Geospatial Validation Map<br>
    Student assignments are synthetic.
</div>
"""

validation_map.get_root().html.add_child(
    folium.Element(legend_html)
)

folium.LayerControl(
    collapsed=False,
    position="topright",
).add_to(validation_map)

# Fit map to the catchment boundary.
minx, miny, maxx, maxy = (
    catchment.to_crs("EPSG:4326").total_bounds
)

validation_map.fit_bounds([
    [miny, minx],
    [maxy, maxx],
])


# --------------------------------------------------
# 15. Export map
# --------------------------------------------------

map_path = (
    RESULTS_DIR / "geospatial_validation_map.html"
)

validation_map.save(str(map_path))

print("\n===== SAVED FILES =====")
print(report_path)
print(map_path)

print(
    "Map file size:",
    round(map_path.stat().st_size / 1024 / 1024, 2),
    "MB",
)

print("\nGeospatial data validation completed successfully.")
print("Visual inspection is still required.")
