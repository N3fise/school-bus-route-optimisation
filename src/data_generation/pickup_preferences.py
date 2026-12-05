import numpy as np
import pandas as pd

from src.data_generation.generate_students import (
    generate_students
)


PREFERENCE_COLUMN = "shared_pickup_allowed"

VALID_MODES = {
    "individual",
    "shared",
    "hybrid"
}


def parse_preference(value):

    if pd.isna(value):
        return False

    if isinstance(value, (bool, np.bool_)):
        return bool(value)

    text = str(value).strip().lower()

    if text in {"true", "yes", "1"}:
        return True

    if text in {"false", "no", "0", ""}:
        return False

    raise ValueError(
        f"Invalid shared pickup preference: {value}"
    )


def ensure_pickup_preferences(students):

    result = students.copy()

    if "student_id" not in result.columns:

        raise ValueError(
            "Student ID column is required."
        )

    if (
        result["student_id"].isna().any()
        or result["student_id"].duplicated().any()
    ):

        raise ValueError(
            "Student IDs must be valid and unique."
        )

    if PREFERENCE_COLUMN not in result.columns:

        result[PREFERENCE_COLUMN] = False

    else:

        result[PREFERENCE_COLUMN] = (
            result[PREFERENCE_COLUMN]
            .map(parse_preference)
            .astype(bool)
        )

    return result


def generate_synthetic_preferences(
    students,
    consent_percent=70,
    random_seed=42
):

    if not 0 <= consent_percent <= 100:

        raise ValueError(
            "Consent percentage must be between "
            "0 and 100."
        )

    result = ensure_pickup_preferences(
        students
    )

    if (
        "data_type" not in result.columns
        or not result["data_type"].eq("Synthetic").all()
    ):

        raise ValueError(
            "Random preferences can only be "
            "generated for synthetic students."
        )

    rng = np.random.default_rng(
        random_seed
    )

    student_count = len(result)

    eligible_count = int(
        round(
            student_count
            * consent_percent
            / 100
        )
    )

    preferences = np.zeros(
        student_count,
        dtype=bool
    )

    selected = rng.choice(
        student_count,
        size=eligible_count,
        replace=False
    )

    preferences[selected] = True

    result[PREFERENCE_COLUMN] = preferences

    return result


def update_student_preferences(
    students,
    preferences
):

    result = ensure_pickup_preferences(
        students
    )

    valid_ids = set(
        result["student_id"]
    )

    unknown_ids = (
        set(preferences.keys()) - valid_ids
    )

    if unknown_ids:

        raise ValueError(
            f"Unknown student IDs: {unknown_ids}"
        )

    for student_id, preference in preferences.items():

        result.loc[
            result["student_id"] == student_id,
            PREFERENCE_COLUMN
        ] = parse_preference(preference)

    return result


def apply_pickup_mode(
    students,
    mode="individual"
):

    mode = str(mode).strip().lower()

    if mode not in VALID_MODES:

        raise ValueError(
            f"Unsupported pickup mode: {mode}"
        )

    result = ensure_pickup_preferences(
        students
    )

    result["pickup_mode"] = mode

    if mode == "individual":

        result["shared_pickup_eligible"] = False

    else:

        result["shared_pickup_eligible"] = (
            result[PREFERENCE_COLUMN]
        )

    result["requested_pickup_type"] = np.where(

        result["shared_pickup_eligible"],

        "Shared Eligible",

        "Individual"
    )

    return result


def calculate_preference_summary(students):

    result = ensure_pickup_preferences(
        students
    )

    student_count = len(result)

    consent_count = int(
        result[PREFERENCE_COLUMN].sum()
    )

    eligible_count = (

        int(
            result["shared_pickup_eligible"].sum()
        )

        if "shared_pickup_eligible" in result.columns

        else 0
    )

    return {

        "total_students": student_count,

        "shared_pickup_allowed": consent_count,

        "shared_pickup_not_allowed":
            student_count - consent_count,

        "shared_pickup_eligible": eligible_count,

        "individual_pickup_required":
            student_count - eligible_count,

        "consent_percent": (
            consent_count / student_count * 100
            if student_count else 0
        )
    }


def main():

    print("=" * 65)
    print("STUDENT PICKUP PREFERENCES")
    print("=" * 65)

    students = generate_students(
        student_count=80,
        random_seed=42
    )

    default_students = ensure_pickup_preferences(
        students
    )

    preferred_students = generate_synthetic_preferences(
        students,
        consent_percent=70,
        random_seed=42
    )

    results = {}

    for mode in [
        "individual",
        "shared",
        "hybrid"
    ]:

        scenario = apply_pickup_mode(
            preferred_students,
            mode=mode
        )

        summary = calculate_preference_summary(
            scenario
        )

        results[mode] = scenario

        print(f"\n===== {mode.upper()} MODE =====")

        for key, value in summary.items():

            print(f"{key}: {value}")

    hybrid = results["hybrid"]

    individual = results["individual"]

    first_student = preferred_students[
        "student_id"
    ].iloc[0]

    updated = update_student_preferences(
        preferred_students,
        {first_student: False}
    )

    checks = {

        "Original student count preserved":
            len(hybrid) == len(students),

        "Original student IDs preserved":
            hybrid["student_id"].equals(
                students["student_id"]
            ),

        "Default preference is individual":
            not default_students[
                PREFERENCE_COLUMN
            ].any(),

        "70 percent synthetic consent":
            preferred_students[
                PREFERENCE_COLUMN
            ].sum() == 56,

        "Individual mode disables shared pickup":
            not individual[
                "shared_pickup_eligible"
            ].any(),

        "Hybrid mode respects preferences":
            hybrid[
                "shared_pickup_eligible"
            ].equals(
                hybrid[PREFERENCE_COLUMN]
            ),

        "Non-consenting students remain individual":
            hybrid.loc[
                ~hybrid[PREFERENCE_COLUMN],
                "requested_pickup_type"
            ].eq("Individual").all(),

        "Student preference can be changed":
            not updated.loc[
                updated["student_id"] == first_student,
                PREFERENCE_COLUMN
            ].iloc[0],

        "Original pickup nodes preserved":
            hybrid["pickup_node_id"].equals(
                students["pickup_node_id"]
            ),

        "Original coordinates preserved":
            hybrid[
                ["home_latitude", "home_longitude"]
            ].equals(
                students[
                    ["home_latitude", "home_longitude"]
                ]
            ),

        "No missing preferences":
            not hybrid[
                PREFERENCE_COLUMN
            ].isna().any(),

        "Shared mode respects consent":
            results["shared"][
                "shared_pickup_eligible"
            ].equals(
                preferred_students[PREFERENCE_COLUMN]
            )
    }

    print("\n===== VALIDATION =====")

    for name, passed in checks.items():

        status = "PASS" if passed else "FAIL"

        print(f"[{status}] {name}")

    print(
        f"\nValidation: "
        f"{sum(checks.values())}/{len(checks)}"
    )

    if not all(checks.values()):

        raise RuntimeError(
            "Pickup preference validation failed."
        )

    print(
        "\nSTUDENT PICKUP PREFERENCES READY"
    )


if __name__ == "__main__":

    main()