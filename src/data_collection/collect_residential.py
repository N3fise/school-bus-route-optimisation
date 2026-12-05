import json
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import osmnx as ox
from shapely.geometry import Point


BASE_DIR = Path(__file__).resolve().parents[2]

CONFIG_PATH = BASE_DIR / "config" / "scenario.json"
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

ox.settings.use_cache = True
ox.settings.log_console = True
ox.settings.requests_timeout = 300

with CONFIG_PATH.open("r", encoding="utf-8") as file:
    config = json.load(file)

school = config["school"]

if not school["verified"]:
    raise ValueError("School location is not verified.")

latitude = float(school["latitude"])
longitude = float(school["longitude"])

radius_m = int(
    config["students"]["catchment_radius_km"] * 1000
)

PROJECTED_CRS = "EPSG:32639"

print("=" * 70)
print("RESIDENTIAL DATA COLLECTION")
print("=" * 70)

print("School:", school["name"])
print("Catchment radius:", radius_m, "m")

# Create a metric catchment area.
school_point = gpd.GeoSeries(
    [Point(longitude, latitude)],
    crs="EPSG:4326",
).to_crs(PROJECTED_CRS)

catchment = school_point.buffer(radius_m)

catchment_gdf = gpd.GeoDataFrame(
    {"radius_m": [radius_m]},
    geometry=catchment,
    crs=PROJECTED_CRS,
)

catchment_gdf.to_crs("EPSG:4326").to_file(
    PROCESSED_DIR / "student_catchment.geojson",
    driver="GeoJSON",
    index=False,
)

catchment_polygon = catchment_gdf.to_crs(
    "EPSG:4326"
).geometry.iloc[0]


def download_features(name, tags):
    print(f"\n===== DOWNLOADING {name.upper()} =====")

    try:
        features = ox.features_from_polygon(
            catchment_polygon,
            tags=tags,
        )

    except ox._errors.InsufficientResponseError:
        print(f"No OSM features returned for {name}.")

        return gpd.GeoDataFrame(
            geometry=[],
            crs="EPSG:4326",
        )

    features = features.reset_index()

    features = features[
        features.geometry.notna()
        & ~features.geometry.is_empty
    ].copy()

    features["geometry"] = (
        features.geometry.make_valid()
    )

    features = features[
        features.geometry.geom_type.isin(
            ["Polygon", "MultiPolygon"]
        )
    ].copy()

    features = features.to_crs(PROJECTED_CRS)

    features = features[
        features.intersects(catchment.iloc[0])
    ].copy()

    print("Valid polygon features:", len(features))

    return features.to_crs("EPSG:4326")


def save_geojson(gdf, path):

    if gdf.empty:
        with path.open("w", encoding="utf-8") as file:
            json.dump(
                {
                    "type": "FeatureCollection",
                    "features": [],
                },
                file,
            )
        return

    export = gdf.copy()

    for column in export.columns:

        if column == "geometry":
            continue

        export[column] = export[column].map(
            lambda value: (
                json.dumps(value, ensure_ascii=False)
                if isinstance(value, (list, tuple, dict))
                else value
            )
        )

    export.to_file(
        path,
        driver="GeoJSON",
        index=False,
    )


# 1. Residential land use
residential_areas = download_features(
    "residential areas",
    {"landuse": "residential"},
)

# 2. Residential and generic buildings
residential_building_types = [
    "house",
    "apartments",
    "residential",
    "detached",
    "semidetached_house",
    "terrace",
    "villa",
]

buildings = download_features(
    "buildings",
    {
        "building": (
            residential_building_types + ["yes"]
        )
    },
)

# 3. Water polygons
water = download_features(
    "water areas",
    {
        "natural": "water",
        "waterway": "riverbank",
    },
)

# Save collected polygon datasets.
save_geojson(
    residential_areas,
    RAW_DIR / "residential_areas.geojson",
)

save_geojson(
    buildings,
    RAW_DIR / "residential_buildings.geojson",
)

save_geojson(
    water,
    RAW_DIR / "water_areas.geojson",
)

if buildings.empty:
    raise ValueError(
        "No candidate building polygons were found."
    )

# Project geometries for metric calculations.
buildings_m = buildings.to_crs(PROJECTED_CRS)
residential_m = residential_areas.to_crs(
    PROJECTED_CRS
)
water_m = water.to_crs(PROJECTED_CRS)

# Representative points remain inside their polygons.
candidate_points = gpd.GeoDataFrame(
    buildings_m.drop(columns="geometry"),
    geometry=buildings_m.geometry.representative_point(),
    crs=PROJECTED_CRS,
)

candidate_points["building_area_m2"] = (
    buildings_m.geometry.area
)

candidate_points["inside_residential_area"] = False

if not residential_m.empty:

    residential_union = (
        residential_m.geometry.union_all()
    )

    candidate_points["inside_residential_area"] = (
        candidate_points.geometry.intersects(
            residential_union
        )
    )

# Generic buildings are accepted only if their
# representative point lies in residential land use.
explicit_residential = candidate_points[
    "building"
].isin(residential_building_types)

generic_residential = (
    candidate_points["building"].eq("yes")
    & candidate_points["inside_residential_area"]
)

candidate_points = candidate_points[
    explicit_residential | generic_residential
].copy()

# Exclude very small structures.
candidate_points = candidate_points[
    candidate_points["building_area_m2"] >= 30
].copy()

# Enforce the actual 5 km catchment.
candidate_points["distance_to_school_m"] = (
    candidate_points.geometry.distance(
        school_point.iloc[0]
    )
)

candidate_points = candidate_points[
    candidate_points["distance_to_school_m"]
    <= radius_m
].copy()

# Exclude buildings inside the school campus.
school_boundary = gpd.read_file(
    RAW_DIR / "school_boundary.geojson"
).to_crs(PROJECTED_CRS)

school_union = school_boundary.geometry.union_all()

candidate_points = candidate_points[
    ~candidate_points.geometry.intersects(
        school_union
    )
].copy()

# Exclude points intersecting mapped water polygons.
if not water_m.empty:

    water_union = water_m.geometry.union_all()

    candidate_points = candidate_points[
        ~candidate_points.geometry.intersects(
            water_union
        )
    ].copy()

candidate_points = candidate_points.to_crs(
    "EPSG:4326"
)

candidate_points = candidate_points.reset_index(
    drop=True
)

candidate_points["candidate_id"] = [
    f"HOME-{i + 1:06d}"
    for i in range(len(candidate_points))
]

candidate_points["latitude"] = (
    candidate_points.geometry.y
)

candidate_points["longitude"] = (
    candidate_points.geometry.x
)

candidate_points["data_type"] = (
    "Real building geometry - synthetic home candidate"
)

save_geojson(
    candidate_points,
    PROCESSED_DIR / "candidate_home_points.geojson",
)

metadata = {
    "school_name": school["name"],
    "catchment_radius_m": radius_m,
    "residential_area_count": len(residential_areas),
    "downloaded_building_count": len(buildings),
    "water_polygon_count": len(water),
    "candidate_home_count": len(candidate_points),
    "minimum_building_area_m2": 30,
    "residential_building_types": (
        residential_building_types
    ),
    "generic_building_requires_residential_landuse": True,
    "school_campus_excluded": True,
    "water_intersection_filter_applied": (
        not water_m.empty
    ),
    "road_access_validated": False,
    "projected_crs": PROJECTED_CRS,
    "source": "OpenStreetMap via OSMnx",
    "source_url": "https://www.openstreetmap.org/",
    "license_url": (
        "https://www.openstreetmap.org/copyright"
    ),
    "access_date": (
        datetime.now(timezone.utc).date().isoformat()
    ),
    "limitations": [
        "OSM building and land-use tags may be incomplete.",
        "Candidate points do not represent actual students.",
        "Generic buildings in residential areas are proxies.",
        "Mapped water coverage may be incomplete.",
        "Road access will be validated in the next stage.",
    ],
}

with (
    PROCESSED_DIR / "residential_metadata.json"
).open("w", encoding="utf-8") as file:

    json.dump(
        metadata,
        file,
        indent=4,
        ensure_ascii=False,
    )

print("\n===== RESIDENTIAL DATA SUMMARY =====")

print(
    "Residential areas:",
    len(residential_areas),
)

print(
    "Downloaded buildings:",
    len(buildings),
)

print(
    "Water polygons:",
    len(water),
)

print(
    "Candidate home points:",
    len(candidate_points),
)

print("Road access validated: False")

print("\n===== SAVED FILES =====")

for path in [
    RAW_DIR / "residential_areas.geojson",
    RAW_DIR / "residential_buildings.geojson",
    RAW_DIR / "water_areas.geojson",
    PROCESSED_DIR / "student_catchment.geojson",
    PROCESSED_DIR / "candidate_home_points.geojson",
    PROCESSED_DIR / "residential_metadata.json",
]:
    print(path)

if len(candidate_points) < config["students"]["max_count"]:
    print(
        "\nWARNING: Candidate count is below "
        "the maximum student count."
    )

print("\nResidential data collected successfully.")