import json
from datetime import datetime, timezone
from pathlib import Path

import osmnx as ox


BASE_DIR = Path(__file__).resolve().parents[2]

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
CONFIG_PATH = BASE_DIR / "config" / "scenario.json"

RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

ox.settings.use_cache = True
ox.settings.log_console = True

OSM_ID = 1115121414
OSM_QUERY = f"W{OSM_ID}"

print("=" * 70)
print("DOHA COLLEGE - SCHOOL DATA COLLECTION")
print("=" * 70)

# Retrieve the exact OSM object.
school_gdf = ox.geocode_to_gdf(
    OSM_QUERY,
    by_osmid=True,
)

school_gdf = school_gdf.to_crs("EPSG:4326")

if len(school_gdf) != 1:
    raise ValueError("Expected exactly one school record.")

row = school_gdf.iloc[0]

if int(row["osm_id"]) != OSM_ID:
    raise ValueError("Unexpected OSM ID.")

if row.geometry.is_empty or not row.geometry.is_valid:
    raise ValueError("Invalid school geometry.")

if row.geometry.geom_type not in ["Polygon", "MultiPolygon"]:
    raise ValueError("Expected a school boundary polygon.")

latitude = float(row["lat"])
longitude = float(row["lon"])

# Official campus coordinates from the school report.
official_latitude = 25 + 18 / 60 + 8.49 / 3600
official_longitude = 51 + 24 / 60 + 20.98 / 3600

minx, miny, maxx, maxy = row.geometry.bounds

official_within_bbox = (
    minx <= official_longitude <= maxx
    and miny <= official_latitude <= maxy
)

if not official_within_bbox:
    raise ValueError(
        "Official coordinates are outside the OSM bounding box."
    )

# Save original school geometry and OSM attributes.
school_gdf.to_file(
    RAW_DIR / "school_boundary.geojson",
    driver="GeoJSON",
    index=False,
)

school_data = {
    "name": "Doha College - Al Wajba Campus",
    "osm_name": str(row["name"]),
    "osm_id": OSM_ID,
    "osm_type": str(row["osm_type"]),
    "osm_class": str(row["class"]),
    "osm_amenity_type": str(row["type"]),
    "latitude": latitude,
    "longitude": longitude,
    "official_latitude": official_latitude,
    "official_longitude": official_longitude,
    "official_coordinates_within_bbox": official_within_bbox,
    "official_address": "Al Niser Street, Al Wajba, Doha, Qatar",
    "osm_address": str(row["display_name"]),
    "geometry_type": row.geometry.geom_type,
    "crs": "EPSG:4326",
    "bounding_box": {
        "west": float(minx),
        "south": float(miny),
        "east": float(maxx),
        "north": float(maxy),
    },
    "data_type": "Real",
    "source": "OpenStreetMap via OSMnx and Nominatim",
    "source_url": (
        "https://www.openstreetmap.org/way/1115121414"
    ),
    "official_source_url": (
        "https://www.dohacollege.com/contact"
    ),
    "coordinate_reference_url": (
        "https://resources.finalsite.net/images/"
        "v1602581378/dohacollegecom/"
        "lqcnshqaexsw6q47rswc/"
        "Board-of-Governors-Report-2018-2019-V4.pdf"
    ),
    "access_date": datetime.now(timezone.utc).date().isoformat(),
    "verified": True,
    "notes": (
        "School identity cross-checked with official sources. "
        "The original OSM name and amenity classification "
        "are preserved. The campus reference coordinates "
        "are not a verified bus entrance."
    ),
}

# Save processed school metadata.
with (PROCESSED_DIR / "school.json").open(
    "w", encoding="utf-8"
) as file:
    json.dump(
        school_data,
        file,
        indent=4,
        ensure_ascii=False,
    )

# Update scenario configuration.
with CONFIG_PATH.open("r", encoding="utf-8") as file:
    config = json.load(file)

config["school"].update({
    "name": school_data["name"],
    "latitude": latitude,
    "longitude": longitude,
    "osm_id": OSM_ID,
    "osm_type": school_data["osm_type"],
    "verified": True,
})

with CONFIG_PATH.open("w", encoding="utf-8") as file:
    json.dump(
        config,
        file,
        indent=4,
        ensure_ascii=False,
    )

print("\n===== VERIFIED SCHOOL =====")
print("Name:", school_data["name"])
print("OSM Name:", school_data["osm_name"])
print("OSM ID:", OSM_ID)
print("Latitude:", latitude)
print("Longitude:", longitude)
print("Geometry:", school_data["geometry_type"])
print("CRS:", school_data["crs"])
print("Official coordinates within bounding box:",
      official_within_bbox)
print("Verified:", school_data["verified"])

print("\n===== SAVED FILES =====")
print(RAW_DIR / "school_boundary.geojson")
print(PROCESSED_DIR / "school.json")
print(CONFIG_PATH)

print("\nSchool data collected successfully.")