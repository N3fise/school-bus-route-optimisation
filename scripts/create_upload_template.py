from pathlib import Path

from src.data_generation.generate_students import generate_students


BASE_DIR = Path(__file__).resolve().parents[1]
TEMPLATE_DIR = BASE_DIR / "data" / "templates"


def main():
    TEMPLATE_DIR.mkdir(parents=True, exist_ok=True)

    students = generate_students(
        student_count=20,
        random_seed=42
    )

    template = students[
        [
            "student_id",
            "home_latitude",
            "home_longitude"
        ]
    ].copy()

    template = template.rename(
        columns={
            "home_latitude": "latitude",
            "home_longitude": "longitude"
        }
    )

    output_path = TEMPLATE_DIR / "student_locations_template.csv"

    template.to_csv(
        output_path,
        index=False,
        encoding="utf-8"
    )

    print("=" * 60)
    print("STUDENT LOCATION UPLOAD TEMPLATE")
    print("=" * 60)

    print(f"Students: {len(template)}")
    print(f"Columns: {len(template.columns)}")
    print(f"Missing values: {template.isna().sum().sum()}")
    print(f"Unique student IDs: {template['student_id'].nunique()}")

    print("\nPreview:")
    print(template.head(10).to_string(index=False))

    print(f"\nSaved to: {output_path}")
    print("\nTEMPLATE CREATED SUCCESSFULLY")


if __name__ == "__main__":
    main()