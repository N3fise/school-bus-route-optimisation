import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd

from shapely.geometry import Point

from src.data_generation.generate_students import (
    generate_students,
)


BASE_DIR = Path(__file__).resolve().parents[2]

CONFIG_PATH = BASE_DIR / "config" / "scenario.json"
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
SYNTHETIC_DIR = BASE_DIR / "data" / "synthetic"

PROJECTED_CRS = "EPSG:32639"

EXPECTED_COLUMNS = [
    "student_id",
    "candidate_id",
    "school_id",
    "home_latitude",
    "home_longitude",
    "pickup_location_id",
    "pickup_node_id",
    "pickup_latitude",
    "pickup_longitude",
    "home_to_pickup_distance_m",
    "distance_to_school_m",
    "demand",
    "pickup_service_seconds",
    "max_ride_time_minutes",
    "target_arrival_time",
    "data_type",
]


def load_json(path):

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def validate_student_dataset(
    student_count=None,
    random_seed=None,
):

    config = load_json(CONFIG_PATH)

    settings = config["students"]
    school = config["school"]

    if student_count is None:
        student_count = settings["default_count"]

    if random_seed is None:
        random_seed = settings["random_seed"]

    student_path = (
        SYNTHETIC_DIR
        / f"students_{student_count}_seed_{random_seed}.csv"
    )

    metadata_path = (
        SYNTHETIC_DIR
        / f"students_{student_count}_seed_{random_seed}_metadata.json"
    )

    students = pd.read_csv(student_path)

    metadata = load_json(metadata_path)

    homes = pd.read_csv(
        PROCESSED_DIR / "validated_home_points.csv"
    )

    locations = pd.read_csv(
        PROCESSED_DIR / "routing_locations.csv"
    )

    G = ox.load_graphml(
        PROCESSED_DIR / "road_network.graphml"
    )

    school_boundary = gpd.read_file(
        RAW_DIR / "school_boundary.geojson"
    )

    water = gpd.read_file(
        RAW_DIR / "water_areas.geojson"
    )

    checks = []

    def validate(category, name, condition):

        passed = bool(condition)

        checks.append({
            "category": category,
            "check": name,
            "passed": passed,
        })

        status = "PASS" if passed else "FAIL"

        print(f"[{status}] {name}")

    print("=" * 70)
    print("SYNTHETIC STUDENT DATA VALIDATION")
    print("=" * 70)

    print("\n===== SCENARIO =====")
    print("Student count:", student_count)
    print("Random seed:", random_seed)
    print("School:", school["name"])

    # --------------------------------------------------
    # 1. Data integrity
    # --------------------------------------------------

    print("\n===== DATA INTEGRITY =====")

    validate(
        "Data Integrity",
        "Expected columns are present",
        list(students.columns) == EXPECTED_COLUMNS,
    )

    if not set(EXPECTED_COLUMNS).issubset(
        students.columns
    ):
        raise ValueError(
            "Required student columns are missing."
        )

    validate(
        "Data Integrity",
        "Student count matches scenario",
        len(students) == student_count,
    )

    validate(
        "Data Integrity",
        "Student count matches metadata",
        len(students) == metadata["student_count"],
    )

    validate(
        "Data Integrity",
        "No missing values",
        not students.isna().any().any(),
    )

    validate(
        "Data Integrity",
        "No duplicate rows",
        not students.duplicated().any(),
    )

    validate(
        "Data Integrity",
        "All student records are synthetic",
        students["data_type"].eq("Synthetic").all(),
    )

    numeric_columns = [
        "home_latitude",
        "home_longitude",
        "pickup_latitude",
        "pickup_longitude",
        "home_to_pickup_distance_m",
        "distance_to_school_m",
        "pickup_node_id",
        "demand",
        "pickup_service_seconds",
        "max_ride_time_minutes",
    ]

    numeric_values = students[
        numeric_columns
    ].apply(
        pd.to_numeric,
        errors="coerce",
    )

    validate(
        "Data Integrity",
        "Numeric values are finite",
        np.isfinite(
            numeric_values.to_numpy(dtype=float)
        ).all(),
    )

    # --------------------------------------------------
    # 2. Student identity
    # --------------------------------------------------

    print("\n===== STUDENT IDENTITY =====")

    validate(
        "Student Identity",
        "Student IDs are unique",
        students["student_id"].is_unique,
    )

    validate(
        "Student Identity",
        "Home candidate IDs are unique",
        students["candidate_id"].is_unique,
    )

    validate(
        "Student Identity",
        "Pickup node IDs are unique",
        students["pickup_node_id"].is_unique,
    )

    validate(
        "Student Identity",
        "Pickup location IDs are unique",
        students["pickup_location_id"].is_unique,
    )

    validate(
        "Student Identity",
        "All students attend the selected school",
        students["school_id"].eq("SCHOOL-001").all(),
    )

    validate(
        "Student Identity",
        "Student ID format is valid",
        students["student_id"].str.fullmatch(
            r"STUDENT-\d{4}"
        ).all(),
    )

    # --------------------------------------------------
    # 3. Source consistency
    # --------------------------------------------------

    print("\n===== SOURCE CONSISTENCY =====")

    validate(
        "Source Consistency",
        "All selected homes exist in source data",
        students["candidate_id"].isin(
            homes["candidate_id"]
        ).all(),
    )

    source_columns = [
        "candidate_id",
        "pickup_node_id",
        "home_latitude",
        "home_longitude",
        "pickup_latitude",
        "pickup_longitude",
        "home_to_pickup_distance_m",
        "distance_to_school_m",
    ]

    comparison = students.merge(
        homes[source_columns],
        on="candidate_id",
        how="left",
        suffixes=("_student", "_source"),
        validate="one_to_one",
    )

    validate(
        "Source Consistency",
        "Pickup assignments match source data",
        comparison["pickup_node_id_student"].eq(
            comparison["pickup_node_id_source"]
        ).all(),
    )

    for column in [
        "home_latitude",
        "home_longitude",
        "pickup_latitude",
        "pickup_longitude",
        "home_to_pickup_distance_m",
        "distance_to_school_m",
    ]:

        validate(
            "Source Consistency",
            f"{column} matches source data",
            np.allclose(
                comparison[f"{column}_student"],
                comparison[f"{column}_source"],
                atol=1e-7,
                rtol=0,
            ),
        )

    pickup_mapping = (
        locations[
            locations["location_type"] == "pickup"
        ]
        .set_index("node_id")["location_id"]
        .to_dict()
    )

    validate(
        "Source Consistency",
        "Pickup location IDs match routing dataset",
        students["pickup_node_id"].map(
            pickup_mapping
        ).eq(
            students["pickup_location_id"]
        ).all(),
    )

    # --------------------------------------------------
    # 4. Network validity
    # --------------------------------------------------

    print("\n===== NETWORK VALIDITY =====")

    student_nodes = set(
        students["pickup_node_id"].astype(int)
    )

    depot_node = int(config["depot"]["node_id"])
    school_node = int(school["routing_node_id"])

    validate(
        "Network Validity",
        "All student pickup nodes exist in graph",
        student_nodes.issubset(G.nodes),
    )

    validate(
        "Network Validity",
        "All pickup nodes reachable from depot",
        student_nodes.issubset(
            nx.descendants(G, depot_node)
            | {depot_node}
        ),
    )

    validate(
        "Network Validity",
        "All pickup nodes can reach school",
        student_nodes.issubset(
            nx.ancestors(G, school_node)
            | {school_node}
        ),
    )

    validate(
        "Network Validity",
        "Pickup nodes do not overlap depot",
        depot_node not in student_nodes,
    )

    validate(
        "Network Validity",
        "Pickup nodes do not overlap school",
        school_node not in student_nodes,
    )

    # --------------------------------------------------
    # 5. Geographic validity
    # --------------------------------------------------

    print("\n===== GEOGRAPHIC VALIDITY =====")

    home_geometry = gpd.GeoSeries(
        gpd.points_from_xy(
            students["home_longitude"],
            students["home_latitude"],
        ),
        crs="EPSG:4326",
    ).to_crs(PROJECTED_CRS)

    pickup_geometry = gpd.GeoSeries(
        gpd.points_from_xy(
            students["pickup_longitude"],
            students["pickup_latitude"],
        ),
        crs="EPSG:4326",
    ).to_crs(PROJECTED_CRS)

    school_geometry = gpd.GeoSeries(
        [
            Point(
                school["longitude"],
                school["latitude"],
            )
        ],
        crs="EPSG:4326",
    ).to_crs(PROJECTED_CRS).iloc[0]

    school_union = (
        school_boundary
        .to_crs(PROJECTED_CRS)
        .geometry.union_all()
    )

    validate(
        "Geographic Validity",
        "Home coordinates are valid",
        home_geometry.is_valid.all(),
    )

    validate(
        "Geographic Validity",
        "Pickup coordinates are valid",
        pickup_geometry.is_valid.all(),
    )

    validate(
        "Geographic Validity",
        "No student homes inside school campus",
        not home_geometry.intersects(
            school_union
        ).any(),
    )

    validate(
        "Geographic Validity",
        "No pickup points inside school campus",
        not pickup_geometry.intersects(
            school_union
        ).any(),
    )

    if not water.empty:

        water_union = (
            water.to_crs(PROJECTED_CRS)
            .geometry.union_all()
        )

        validate(
            "Geographic Validity",
            "No student homes intersect mapped water",
            not home_geometry.intersects(
                water_union
            ).any(),
        )

        validate(
            "Geographic Validity",
            "No pickup points intersect mapped water",
            not pickup_geometry.intersects(
                water_union
            ).any(),
        )

    # --------------------------------------------------
    # 6. Distance constraints
    # --------------------------------------------------

    print("\n===== DISTANCE CONSTRAINTS =====")

    home_pickup_distances = home_geometry.distance(
        pickup_geometry
    )

    home_school_distances = home_geometry.distance(
        school_geometry
    )

    validate(
        "Distance Constraints",
        "Home-to-pickup distance limit satisfied",
        (
            home_pickup_distances
            <= settings[
                "maximum_home_to_pickup_distance_m"
            ] + 0.1
        ).all(),
    )

    validate(
        "Distance Constraints",
        "Catchment radius satisfied",
        (
            home_school_distances
            <= settings["catchment_radius_km"]
            * 1000 + 0.1
        ).all(),
    )

    validate(
        "Distance Constraints",
        "Stored pickup distances are accurate",
        np.allclose(
            home_pickup_distances,
            students["home_to_pickup_distance_m"],
            atol=0.1,
            rtol=0,
        ),
    )

    validate(
        "Distance Constraints",
        "Stored school distances are accurate",
        np.allclose(
            home_school_distances,
            students["distance_to_school_m"],
            atol=0.1,
            rtol=0,
        ),
    )

    # --------------------------------------------------
    # 7. Operational parameters
    # --------------------------------------------------

    print("\n===== OPERATIONAL PARAMETERS =====")

    validate(
        "Operational Parameters",
        "Each student requires one seat",
        students["demand"].eq(1).all(),
    )

    validate(
        "Operational Parameters",
        "Total demand matches student count",
        students["demand"].sum() == student_count,
    )

    validate(
        "Operational Parameters",
        "Pickup service duration matches configuration",
        students["pickup_service_seconds"].eq(
            settings["pickup_service_seconds"]
        ).all(),
    )

    validate(
        "Operational Parameters",
        "Ride time limit matches configuration",
        students["max_ride_time_minutes"].eq(
            settings["max_ride_time_minutes"]
        ).all(),
    )

    validate(
        "Operational Parameters",
        "Target arrival matches configuration",
        students["target_arrival_time"].eq(
            school["target_arrival_time"]
        ).all(),
    )

    validate(
        "Operational Parameters",
        "Shared pickup is disabled",
        metadata["shared_pickup_enabled"] is False,
    )

    # --------------------------------------------------
    # 8. Reproducibility
    # --------------------------------------------------

    print("\n===== REPRODUCIBILITY =====")

    regenerated = generate_students(
        student_count=student_count,
        random_seed=random_seed,
    )

    try:

        pd.testing.assert_frame_equal(
            students.reset_index(drop=True),
            regenerated.reset_index(drop=True),
            check_dtype=False,
            check_exact=False,
            atol=1e-7,
            rtol=0,
        )

        reproducible = True

    except AssertionError:

        reproducible = False

    validate(
        "Reproducibility",
        "Same seed reproduces saved student dataset",
        reproducible,
    )

    validate(
        "Reproducibility",
        "Random seed matches metadata",
        metadata["random_seed"] == random_seed,
    )

    # --------------------------------------------------
    # 9. Save validation report
    # --------------------------------------------------

    passed_count = sum(
        check["passed"] for check in checks
    )

    failed_count = len(checks) - passed_count

    categories = {}

    for check in checks:

        category = check["category"]

        if category not in categories:

            categories[category] = {
                "total": 0,
                "passed": 0,
                "failed": 0,
            }

        categories[category]["total"] += 1

        if check["passed"]:
            categories[category]["passed"] += 1
        else:
            categories[category]["failed"] += 1

    report = {
        "scenario_id": metadata["scenario_id"],
        "student_count": student_count,
        "random_seed": random_seed,
        "total_checks": len(checks),
        "passed_checks": passed_count,
        "failed_checks": failed_count,
        "all_checks_passed": failed_count == 0,
        "categories": categories,
        "checks": checks,
        "route_feasibility_evaluated": False,
        "validation_date": (
            datetime.now(timezone.utc)
            .date()
            .isoformat()
        ),
        "limitations": [
            "Student records are synthetic.",
            "Pickup distances are Euclidean.",
            "Physical stop safety is not verified.",
            "Ride time and arrival constraints "
            "will be evaluated during optimisation.",
        ],
    }

    report_path = (
        SYNTHETIC_DIR
        / (
            f"students_{student_count}"
            f"_seed_{random_seed}_validation.json"
        )
    )

    with report_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
        )

    print("\n===== VALIDATION SUMMARY =====")
    print("Total checks:", len(checks))
    print("Passed checks:", passed_count)
    print("Failed checks:", failed_count)

    print("\n===== CATEGORY SUMMARY =====")

    for category, values in categories.items():

        print(
            f'{category}: '
            f'{values["passed"]}/{values["total"]}'
        )

    print("\n===== SAVED FILE =====")
    print(report_path)

    if failed_count > 0:

        raise ValueError(
            "Student dataset validation failed."
        )

    print(
        "\nSynthetic student dataset "
        "validation completed successfully."
    )

    return report


def main():

    config = load_json(CONFIG_PATH)

    parser = argparse.ArgumentParser(
        description="Validate synthetic student data."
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

    validate_student_dataset(
        student_count=args.count,
        random_seed=args.seed,
    )


if __name__ == "__main__":
    main()