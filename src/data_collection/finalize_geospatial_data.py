import json
from datetime import datetime, timezone
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[2]

PROCESSED_DIR = BASE_DIR / "data" / "processed"
CONFIG_PATH = BASE_DIR / "config" / "scenario.json"

SOURCES_PATH = (
    BASE_DIR
    / "data"
    / "sources"
    / "geospatial_sources.md"
)


def load_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json(data, path):
    with path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
        )


print("=" * 70)
print("GEOSPATIAL DATA FINALISATION")
print("=" * 70)


# 1. Load validated datasets.

config = load_json(CONFIG_PATH)

summary = load_json(
    PROCESSED_DIR / "geospatial_dataset_summary.json"
)

validation = load_json(
    PROCESSED_DIR / "geospatial_validation_report.json"
)

pickup = load_json(
    PROCESSED_DIR / "pickup_validation_metadata.json"
)

depot = load_json(
    PROCESSED_DIR / "depot.json"
)


# 2. Check completion requirements.

if not validation["all_checks_passed"]:
    raise ValueError(
        "Geospatial validation has not passed."
    )

if not SOURCES_PATH.exists():
    raise FileNotFoundError(
        "Geospatial source documentation is missing."
    )

required_files = [
    "school.json",
    "depot.json",
    "depot.geojson",
    "road_network.graphml",
    "validated_home_points.csv",
    "validated_home_points.geojson",
    "validated_pickup_points.geojson",
    "routing_locations.csv",
    "routing_locations.geojson",
    "geospatial_dataset_summary.json",
    "geospatial_validation_report.json",
]

for filename in required_files:

    path = PROCESSED_DIR / filename

    if not path.exists():
        raise FileNotFoundError(path)

    print(f"[PASS] {filename}")


# 3. Update school configuration.

config["school"].update({
    "routing_node_id": summary[
        "routing_locations"
    ]["school_node_id"],
    "location_type": "Real",
    "access_node_type": "Modelled",
    "bus_entrance_verified": False,
})


# 4. Update depot configuration.

config["depot"].update({
    "node_id": depot["node_id"],
    "latitude": depot["latitude"],
    "longitude": depot["longitude"],
    "road_network_validated": True,
    "actual_facility_verified": False,
})


# 5. Update student location configuration.

config["students"].update({
    "location_source": "Synthetic",
    "home_candidate_count": pickup[
        "validated_candidate_count"
    ],
    "available_pickup_nodes": pickup[
        "unique_assigned_pickup_nodes"
    ],
    "maximum_home_to_pickup_distance_m": pickup[
        "maximum_home_to_pickup_distance_m"
    ],
    "pickup_distance_method": (
        "Projected Euclidean distance"
    ),
})


# 6. Update road network configuration.

config["road_network"].update({
    "node_count": summary[
        "road_network"
    ]["node_count"],
    "edge_count": summary[
        "road_network"
    ]["edge_count"],
    "strongly_connected": True,
    "projected_crs": "EPSG:32639",
    "geographic_crs": "EPSG:4326",
    "graph_path": (
        "data/processed/road_network.graphml"
    ),
    "live_traffic_included": False,
})


# 7. Add geospatial dataset configuration.

config["geospatial_data"] = {
    "status": "Ready",
    "source": "OpenStreetMap via OSMnx",
    "total_routing_locations": summary[
        "routing_locations"
    ]["total_locations"],
    "automated_validation_passed": True,
    "total_validation_checks": validation[
        "total_checks"
    ],
    "passed_validation_checks": validation[
        "passed_checks"
    ],
    "failed_validation_checks": validation[
        "failed_checks"
    ],
    "routing_locations_path": (
        "data/processed/routing_locations.csv"
    ),
    "home_candidates_path": (
        "data/processed/validated_home_points.csv"
    ),
    "summary_path": (
        "data/processed/geospatial_dataset_summary.json"
    ),
    "validation_report_path": (
        "data/processed/geospatial_validation_report.json"
    ),
    "documentation_path": (
        "data/sources/geospatial_sources.md"
    ),
    "finalised_date": (
        datetime.now(timezone.utc).date().isoformat()
    ),
}


# 8. Save updated configuration.

save_json(config, CONFIG_PATH)


# 9. Print completion summary.

print("\n===== FINAL DATASET SUMMARY =====")

print(
    "School:",
    config["school"]["name"],
)

print(
    "School routing node:",
    config["school"]["routing_node_id"],
)

print(
    "Depot node:",
    config["depot"]["node_id"],
)

print(
    "Road nodes:",
    config["road_network"]["node_count"],
)

print(
    "Road edges:",
    config["road_network"]["edge_count"],
)

print(
    "Validated home candidates:",
    config["students"]["home_candidate_count"],
)

print(
    "Available pickup nodes:",
    config["students"]["available_pickup_nodes"],
)

print(
    "Total routing locations:",
    config["geospatial_data"]["total_routing_locations"],
)

print(
    "Validation checks:",
    f'{validation["passed_checks"]}'
    f'/{validation["total_checks"]}',
)

print(
    "Geospatial data status:",
    config["geospatial_data"]["status"],
)

print("\n===== UPDATED FILE =====")
print(CONFIG_PATH)

print("\nGeospatial data finalisation completed successfully.")