from pathlib import Path

import numpy as np
import pandas as pd

from pyproj import Transformer
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from src.routing.routing_data import load_config
from src.data_generation.pickup_preferences import (
    parse_preference
)

BASE_DIR = Path(__file__).resolve().parents[2]

REQUIRED_COLUMNS = [
    "student_id",
    "latitude",
    "longitude"
]


def load_uploaded_students(
    csv_file,
    max_ride_time_minutes=None
):
    config = load_config()

    student_config = config["students"]
    school_config = config["school"]

    # 1. Read CSV
    try:
        df = pd.read_csv(
            csv_file,
            dtype={"student_id": "string"},
            encoding="utf-8-sig"
        )
    except Exception as exc:
        raise ValueError(
            f"Unable to read CSV file: {exc}"
        ) from exc

    df.columns = df.columns.str.strip().str.lower()

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    optional_columns = [
        
        "shared_pickup_allowed"
    ]
    
    selected_columns = REQUIRED_COLUMNS + [
    col for col in optional_columns
    if col in df.columns
    ]
    df = df[selected_columns].copy()
    if "shared_pickup_allowed" not in df.columns:
        df["shared_pickup_allowed"] = False
    else:
        try:
            df["shared_pickup_allowed"] = (
            df["shared_pickup_allowed"]
            .map(parse_preference)
            .astype(bool)
        )
        except ValueError as exc:
        
            raise ValueError(
            f"Invalid shared pickup consent: {exc}"
    ) from exc
    # 2. Validate student count
    student_count = len(df)

    min_count = student_config["min_count"]
    max_count = student_config["max_count"]

    if not min_count <= student_count <= max_count:
        raise ValueError(
            f"Student count must be between "
            f"{min_count} and {max_count}."
        )

    # 3. Validate student IDs
    df["student_id"] = df["student_id"].str.strip()

    if (
        df["student_id"].isna().any()
        or df["student_id"].eq("").any()
    ):
        raise ValueError("Student IDs cannot be empty.")

    if df["student_id"].duplicated().any():
        raise ValueError("Duplicate student IDs detected.")

    # 4. Validate coordinates
    for column in ["latitude", "longitude"]:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    coordinates = df[
        ["latitude", "longitude"]
    ].to_numpy(dtype=float)

    if not np.isfinite(coordinates).all():
        raise ValueError(
            "Missing or invalid coordinates detected."
        )

    if not df["latitude"].between(-90, 90).all():
        raise ValueError("Invalid latitude values.")

    if not df["longitude"].between(-180, 180).all():
        raise ValueError("Invalid longitude values.")

    if df.duplicated(
        subset=["latitude", "longitude"]
    ).any():
        raise ValueError(
            "Duplicate home coordinates detected. "
            "Shared pickup locations are not supported "
            "in the current model."
        )

    # 5. Project coordinates into metres
    transformer = Transformer.from_crs(
        "EPSG:4326",
        "EPSG:32639",
        always_xy=True
    )

    home_x, home_y = transformer.transform(
        df["longitude"].to_numpy(),
        df["latitude"].to_numpy()
    )

    home_xy = np.column_stack([home_x, home_y])

    school_x, school_y = transformer.transform(
        school_config["longitude"],
        school_config["latitude"]
    )

    school_xy = np.array([school_x, school_y])

    school_distances = np.linalg.norm(
        home_xy - school_xy,
        axis=1
    )

    max_school_distance = (
        student_config["catchment_radius_km"] * 1000
    )

    outside_area = school_distances > (
        max_school_distance + 0.1
    )

    if outside_area.any():
        invalid_ids = df.loc[
            outside_area, "student_id"
        ].tolist()

        raise ValueError(
            "Students outside the supported school "
            f"catchment area: {invalid_ids[:10]}"
        )

    # 6. Load validated pickup locations
    locations_path = (
        BASE_DIR
        / config["geospatial_data"][
            "routing_locations_path"
        ]
    )

    locations = pd.read_csv(
        locations_path,
        dtype={"node_id": "int64"}
    )

    pickups = locations.loc[
        locations["location_type"] == "pickup"
    ].reset_index(drop=True)

    if student_count > len(pickups):
        raise ValueError(
            "Not enough unique pickup locations."
        )

    pickup_x, pickup_y = transformer.transform(
        pickups["longitude"].to_numpy(),
        pickups["latitude"].to_numpy()
    )

    pickup_xy = np.column_stack(
        [pickup_x, pickup_y]
    )

    # 7. Calculate home-to-pickup distances
    distances = cdist(
        home_xy,
        pickup_xy,
        metric="euclidean"
    )

    max_pickup_distance = student_config[
        "maximum_home_to_pickup_distance_m"
    ]

    nearest_distances = distances.min(axis=1)

    invalid_pickups = (
        nearest_distances > max_pickup_distance
    )

    if invalid_pickups.any():
        invalid_ids = df.loc[
            invalid_pickups, "student_id"
        ].tolist()

        raise ValueError(
            "No validated pickup point within "
            f"{max_pickup_distance} metres for: "
            f"{invalid_ids[:10]}"
        )

    # 8. Assign unique pickup locations
    assignment_costs = distances.copy()

    assignment_costs[
        assignment_costs > max_pickup_distance
    ] = np.inf

    try:
        student_indices, pickup_indices = (
            linear_sum_assignment(assignment_costs)
        )
    except ValueError as exc:
        raise ValueError(
            "Unable to assign a unique validated pickup "
            "point to every student within the distance "
            "limit. Shared pickup points are not "
            "supported in the current model."
        ) from exc

    if len(student_indices) != student_count:
        raise ValueError(
            "Incomplete pickup point assignment."
        )

    assigned_pickups = pickups.iloc[
        pickup_indices
    ].reset_index(drop=True)

    df = df.iloc[
        student_indices
    ].reset_index(drop=True)

    assigned_distances = distances[
        student_indices,
        pickup_indices
    ]

    if max_ride_time_minutes is None:
        max_ride_time_minutes = student_config[
            "max_ride_time_minutes"
        ]

    max_ride_time_minutes = float(
        max_ride_time_minutes
    )

    if (
        not np.isfinite(max_ride_time_minutes)
        or max_ride_time_minutes <= 0
    ):
        raise ValueError("Invalid maximum ride time.")

    # 9. Convert to existing student schema
    students = pd.DataFrame({
        "student_id": df["student_id"],

        "candidate_id": [
            f"UPLOAD-{i + 1:04d}"
            for i in range(student_count)
        ],

        "school_id": "SCHOOL-001",

        "home_latitude": df["latitude"],

        "home_longitude": df["longitude"],

        "pickup_location_id":
            assigned_pickups["location_id"],

        "pickup_node_id":
            assigned_pickups["node_id"],

        "pickup_latitude":
            assigned_pickups["latitude"],

        "pickup_longitude":
            assigned_pickups["longitude"],

        "home_to_pickup_distance_m":
            assigned_distances,

        "distance_to_school_m":
            school_distances[student_indices],

        "demand": 1,

        "pickup_service_seconds":
            student_config["pickup_service_seconds"],

        "max_ride_time_minutes":
            max_ride_time_minutes,

        "target_arrival_time":
            school_config["target_arrival_time"],

        "data_type": "User Uploaded",

        "shared_pickup_allowed": df["shared_pickup_allowed"].astype(bool)
    })

    return students


def main():
    template_path = (
        BASE_DIR
        / "data"
        / "templates"
        / "student_locations_template.csv"
    )

    students = load_uploaded_students(
        template_path
    )

    print("=" * 65)
    print("STUDENT CSV UPLOAD VALIDATION")
    print("=" * 65)

    print(f"Students: {len(students)}")
    print(f"Columns: {len(students.columns)}")

    print(
        f"Missing values: "
        f"{students.isna().sum().sum()}"
    )

    print(
        f"Unique student IDs: "
        f"{students['student_id'].nunique()}"
    )

    print(
        f"Unique pickup nodes: "
        f"{students['pickup_node_id'].nunique()}"
    )

    print(
        f"Mean home-to-pickup distance: "
        f"{students['home_to_pickup_distance_m'].mean():.2f} m"
    )

    print(
        f"Maximum home-to-pickup distance: "
        f"{students['home_to_pickup_distance_m'].max():.2f} m"
    )

    print(
        f"Maximum distance to school: "
        f"{students['distance_to_school_m'].max() / 1000:.3f} km"
    )

    print("\nPreview:")

    print(
        students[
            [
                "student_id",
                "pickup_location_id",
                "home_to_pickup_distance_m",
                "data_type"
            ]
        ].head(10).to_string(index=False)
    )

    output_dir = BASE_DIR / "data" / "results"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = (
        output_dir / "uploaded_students_test.csv"
    )

    students.to_csv(output_path, index=False)

    print(f"\nSaved to: {output_path}")

    print("\nCSV UPLOAD VALIDATION SUCCESSFUL")


if __name__ == "__main__":
    main()