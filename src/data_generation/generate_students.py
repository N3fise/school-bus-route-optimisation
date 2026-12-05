import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[2]

CONFIG_PATH = BASE_DIR / "config" / "scenario.json"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
SYNTHETIC_DIR = BASE_DIR / "data" / "synthetic"

SYNTHETIC_DIR.mkdir(parents=True, exist_ok=True)


def load_config():

    with CONFIG_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(file)


def generate_students(
    student_count=None,
    random_seed=None,
):

    config = load_config()

    settings = config["students"]
    school = config["school"]

    if config["geospatial_data"]["status"] != "Ready":
        raise ValueError(
            "Geospatial data is not ready."
        )

    if student_count is None:
        student_count = settings["default_count"]

    if random_seed is None:
        random_seed = settings["random_seed"]

    if not isinstance(student_count, int):
        raise ValueError(
            "Student count must be an integer."
        )

    if not (
        settings["min_count"]
        <= student_count
        <= settings["max_count"]
    ):
        raise ValueError(
            f'Student count must be between '
            f'{settings["min_count"]} and '
            f'{settings["max_count"]}.'
        )

    if not isinstance(random_seed, int) or random_seed < 0:
        raise ValueError(
            "Random seed must be a non-negative integer."
        )

    # Load validated source datasets.

    homes = pd.read_csv(
        PROCESSED_DIR / "validated_home_points.csv"
    )

    locations = pd.read_csv(
        PROCESSED_DIR / "routing_locations.csv"
    )

    pickup_locations = locations[
        locations["location_type"] == "pickup"
    ].copy()

    if homes["candidate_id"].duplicated().any():
        raise ValueError(
            "Duplicate candidate home IDs."
        )

    if pickup_locations["node_id"].duplicated().any():
        raise ValueError(
            "Duplicate pickup routing nodes."
        )

    pickup_mapping = (
        pickup_locations
        .set_index("node_id")["location_id"]
        .to_dict()
    )

    homes["pickup_location_id"] = (
        homes["pickup_node_id"].map(
            pickup_mapping
        )
    )

    if homes["pickup_location_id"].isna().any():
        raise ValueError(
            "Some homes have no routing location."
        )

    # Deterministic candidate ordering.

    homes = homes.sort_values(
        ["pickup_node_id", "candidate_id"]
    ).reset_index(drop=True)

    available_nodes = np.sort(
        homes["pickup_node_id"]
        .unique()
        .astype(np.int64)
    )

    if student_count > len(available_nodes):
        raise ValueError(
            "Insufficient unique pickup nodes."
        )

    # Reproducible random generator.

    rng = np.random.default_rng(random_seed)

    # Select unique pickup nodes.

    selected_nodes = rng.choice(
        available_nodes,
        size=student_count,
        replace=False,
    )

    grouped_homes = {
        int(node_id): group.reset_index(drop=True)
        for node_id, group in homes.groupby(
            "pickup_node_id"
        )
    }

    selected_homes = []

    # Select one candidate home per pickup node.

    for node_id in selected_nodes:

        candidates = grouped_homes[int(node_id)]

        selected_index = int(
            rng.integers(
                0,
                len(candidates),
            )
        )

        selected_homes.append(
            candidates.iloc[selected_index].to_dict()
        )

    selected = pd.DataFrame(selected_homes)

    # Build the synthetic student dataset.

    students = pd.DataFrame({

        "student_id": [
            f"STUDENT-{index:04d}"
            for index in range(
                1,
                student_count + 1,
            )
        ],

        "candidate_id": selected["candidate_id"],

        "school_id": "SCHOOL-001",

        "home_latitude": selected["home_latitude"],

        "home_longitude": selected["home_longitude"],

        "pickup_location_id": selected[
            "pickup_location_id"
        ],

        "pickup_node_id": selected[
            "pickup_node_id"
        ].astype(np.int64),

        "pickup_latitude": selected[
            "pickup_latitude"
        ],

        "pickup_longitude": selected[
            "pickup_longitude"
        ],

        "home_to_pickup_distance_m": selected[
            "home_to_pickup_distance_m"
        ],

        "distance_to_school_m": selected[
            "distance_to_school_m"
        ],

        "demand": 1,

        "pickup_service_seconds": settings[
            "pickup_service_seconds"
        ],

        "max_ride_time_minutes": settings[
            "max_ride_time_minutes"
        ],

        "target_arrival_time": school[
            "target_arrival_time"
        ],

        "data_type": "Synthetic",

    })

    # Basic validation.

    if len(students) != student_count:
        raise ValueError(
            "Incorrect generated student count."
        )

    if students.isna().any().any():
        raise ValueError(
            "Missing values in student dataset."
        )

    if students["student_id"].duplicated().any():
        raise ValueError(
            "Duplicate student IDs."
        )

    if students["candidate_id"].duplicated().any():
        raise ValueError(
            "Duplicate home assignments."
        )

    if students["pickup_node_id"].duplicated().any():
        raise ValueError(
            "Duplicate pickup nodes."
        )

    if not students["pickup_node_id"].isin(
        pickup_locations["node_id"]
    ).all():
        raise ValueError(
            "Invalid student pickup node."
        )

    if not students["home_to_pickup_distance_m"].between(
        0,
        settings["maximum_home_to_pickup_distance_m"],
    ).all():
        raise ValueError(
            "Pickup distance constraint violated."
        )

    if not students["distance_to_school_m"].between(
        0,
        settings["catchment_radius_km"] * 1000 + 0.1,
    ).all():
        raise ValueError(
            "Catchment radius constraint violated."
        )

    if int(students["demand"].sum()) != student_count:
        raise ValueError(
            "Total student demand is incorrect."
        )

    return students


def save_student_dataset(
    students,
    random_seed,
):

    config = load_config()

    student_count = len(students)

    scenario_id = (
        f"SCENARIO-{student_count:03d}"
        f"-SEED-{random_seed}"
    )

    csv_path = (
        SYNTHETIC_DIR
        / f"students_{student_count}_seed_{random_seed}.csv"
    )

    metadata_path = (
        SYNTHETIC_DIR
        / f"students_{student_count}_seed_{random_seed}_metadata.json"
    )

    students.to_csv(
        csv_path,
        index=False,
        encoding="utf-8",
    )

    metadata = {

        "scenario_id": scenario_id,

        "student_count": student_count,

        "random_seed": random_seed,

        "school_name": config["school"]["name"],

        "unique_student_ids": int(
            students["student_id"].nunique()
        ),

        "unique_home_candidates": int(
            students["candidate_id"].nunique()
        ),

        "unique_pickup_nodes": int(
            students["pickup_node_id"].nunique()
        ),

        "total_demand": int(
            students["demand"].sum()
        ),

        "missing_values": int(
            students.isna().sum().sum()
        ),

        "mean_home_to_pickup_distance_m": round(
            float(
                students[
                    "home_to_pickup_distance_m"
                ].mean()
            ),
            2,
        ),

        "maximum_home_to_pickup_distance_m": round(
            float(
                students[
                    "home_to_pickup_distance_m"
                ].max()
            ),
            2,
        ),

        "mean_home_to_school_distance_km": round(
            float(
                students[
                    "distance_to_school_m"
                ].mean()
            ) / 1000,
            3,
        ),

        "maximum_home_to_school_distance_km": round(
            float(
                students[
                    "distance_to_school_m"
                ].max()
            ) / 1000,
            3,
        ),

        "pickup_service_seconds": config[
            "students"
        ]["pickup_service_seconds"],

        "maximum_ride_time_minutes": config[
            "students"
        ]["max_ride_time_minutes"],

        "target_arrival_time": config[
            "school"
        ]["target_arrival_time"],

        "shared_pickup_enabled": False,

        "sampling_method": (
            "Uniform sampling of unique pickup nodes "
            "without replacement, followed by random "
            "selection of one associated home candidate"
        ),

        "data_type": "Synthetic",

        "generation_date": (
            datetime.now(timezone.utc).date().isoformat()
        ),

        "limitations": [
            "No actual student records are used.",
            "Student distribution is not population-weighted.",
            "Home-to-pickup distances are straight-line.",
            "Pickup locations are modelled road nodes.",
            "Route feasibility has not yet been evaluated.",
        ],

    }

    with metadata_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            metadata,
            file,
            indent=4,
            ensure_ascii=False,
        )

    return csv_path, metadata_path, metadata


def main():

    config = load_config()

    parser = argparse.ArgumentParser(
        description="Generate synthetic school bus students."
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

    print("=" * 70)
    print("SYNTHETIC STUDENT GENERATION")
    print("=" * 70)

    print("\n===== SCENARIO SETTINGS =====")

    print("Student count:", args.count)
    print("Random seed:", args.seed)
    print("School:", config["school"]["name"])
    print("Shared pickup: Disabled")

    students = generate_students(
        student_count=args.count,
        random_seed=args.seed,
    )

    csv_path, metadata_path, metadata = (
        save_student_dataset(
            students,
            args.seed,
        )
    )

    print("\n===== GENERATED STUDENTS =====")

    print("Rows:", len(students))
    print("Columns:", len(students.columns))

    print("\n===== DATA PREVIEW =====")

    print(
        students[
            [
                "student_id",
                "candidate_id",
                "pickup_location_id",
                "home_to_pickup_distance_m",
                "demand",
            ]
        ].head(10).to_string(index=False)
    )

    print("\n===== GENERATION SUMMARY =====")

    for key, value in metadata.items():

        if key != "limitations":
            print(f"{key}: {value}")

    print("\n===== SAVED FILES =====")

    print(csv_path)
    print(metadata_path)

    print(
        "\nSynthetic student generation "
        "completed successfully."
    )


if __name__ == "__main__":
    main()