from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    BASE_DIR
    / "data"
    / "results"
    / "integrated_optimisation"
    / "integrated_results.csv"
)

OUTPUT_DIR = (
    BASE_DIR
    / "data"
    / "results"
    / "sustainability"
)


# ============================================================
# 1. EMISSION FACTOR
# ============================================================

DIESEL_CO2_KG_PER_US_GALLON = 10.21

LITRES_PER_US_GALLON = 3.785411784

DIESEL_CO2_KG_PER_LITRE = (
    DIESEL_CO2_KG_PER_US_GALLON
    / LITRES_PER_US_GALLON
)

EMISSION_FACTOR_SOURCE = (
    "US EPA - Emission Factors for Greenhouse "
    "Gas Inventories 2025, Table 2"
)

SOURCE_URL = (
    "https://www.epa.gov/system/files/documents/"
    "2025-01/ghg-emission-factors-hub-2025.pdf"
)

DEFAULT_SERVICE_DAYS = 180


# ============================================================
# 2. EMISSION CALCULATIONS
# ============================================================

def calculate_sustainability(
    results,
    service_days=DEFAULT_SERVICE_DAYS,
):

    if (
        not isinstance(service_days, int)
        or not 1 <= service_days <= 365
    ):

        raise ValueError("Invalid annual service days.")

    df = results.copy()

    required = {

        "combination_id",
        "fleet_id",
        "fleet_configuration",
        "strategy",
        "assigned_students",
        "estimated_fuel_liters",
        "eligible_for_comparison",
        "synthetic_only",
    }

    missing = required - set(df.columns)

    if missing:

        raise ValueError(
            f"Missing sustainability columns: {missing}"
        )

    if not df["combination_id"].is_unique:

        raise ValueError("Duplicate combinations.")

    if not df["synthetic_only"].eq(True).all():

        raise ValueError("Synthetic results required.")

    eligible = df["eligible_for_comparison"].eq(True)

    fuel = pd.to_numeric(
        df["estimated_fuel_liters"],
        errors="raise",
    )

    if (
        fuel.loc[eligible].isna().any()
        or not np.isfinite(fuel.loc[eligible]).all()
        or fuel.loc[eligible].le(0).any()
    ):

        raise ValueError(
            "Invalid feasible fuel consumption."
        )

    assigned = df["assigned_students"]

    if not assigned.loc[eligible].eq(80).all():

        raise ValueError(
            "Expected complete coverage of 80 students."
        )

    # --------------------------------------------------------
    # Direct combustion emissions
    # --------------------------------------------------------

    df["co2_kg_per_morning"] = (
        fuel.where(eligible)
        * DIESEL_CO2_KG_PER_LITRE
    )

    df["co2_kg_per_student"] = (
        df["co2_kg_per_morning"]
        / assigned.where(eligible)
    )

    df["annual_fuel_litres"] = (
        fuel.where(eligible)
        * service_days
    )

    df["annual_co2_kg"] = (
        df["co2_kg_per_morning"]
        * service_days
    )

    df["annual_co2_tonnes"] = (
        df["annual_co2_kg"] / 1000
    )

    # --------------------------------------------------------
    # Reference comparison
    # --------------------------------------------------------

    reference = df.loc[
        df["fleet_id"].eq("standard")
        & df["strategy"].eq("Individual Pickup")
        & eligible
    ]

    if len(reference) != 1:

        raise ValueError(
            "Expected one feasible reference combination."
        )

    baseline = float(
        reference.iloc[0]["co2_kg_per_morning"]
    )

    df["co2_saving_kg_per_morning"] = (
        baseline - df["co2_kg_per_morning"]
    )

    df["co2_reduction_pct"] = (
        df["co2_saving_kg_per_morning"]
        / baseline * 100
    )

    df["annual_co2_saving_kg"] = (
        df["co2_saving_kg_per_morning"]
        * service_days
    )

    df["emission_rank"] = (
        df["co2_kg_per_morning"]
        .rank(method="min")
    )

    # --------------------------------------------------------
    # Methodology metadata
    # --------------------------------------------------------

    df["service_days_assumption"] = service_days

    df["diesel_co2_factor_kg_per_litre"] = (
        DIESEL_CO2_KG_PER_LITRE
    )

    df["emission_factor_source"] = (
        EMISSION_FACTOR_SOURCE
    )

    df["emission_factor_url"] = SOURCE_URL

    df["emission_scope"] = "Tank-to-Wheel CO2 Only"

    df["operation_scope"] = "Morning Pickup Only"

    df["actual_emissions_measured"] = False

    validate_sustainability(df)

    return df


# ============================================================
# 3. VALIDATION
# ============================================================

def validate_sustainability(df):

    eligible = df["eligible_for_comparison"].eq(True)

    feasible = df.loc[eligible]

    if not np.allclose(

        feasible["co2_kg_per_morning"],

        feasible["estimated_fuel_liters"]
        * DIESEL_CO2_KG_PER_LITRE,

    ):

        raise ValueError(
            "CO2 calculation mismatch."
        )

    if not np.allclose(

        feasible["annual_co2_kg"],

        feasible["co2_kg_per_morning"]
        * feasible["service_days_assumption"],

    ):

        raise ValueError(
            "Annual projection mismatch."
        )

    if not np.allclose(

        feasible["co2_kg_per_student"]
        * feasible["assigned_students"],

        feasible["co2_kg_per_morning"],

    ):

        raise ValueError(
            "Per-student emission mismatch."
        )

    missing_columns = [
        "co2_kg_per_morning",
        "annual_co2_kg",
        "co2_kg_per_student",
        "co2_reduction_pct",
        "emission_rank",
    ]

    if not df.loc[
        ~eligible, missing_columns
    ].isna().all().all():

        raise ValueError(
            "Ineligible combinations contain emission results."
        )

    reference = feasible.loc[
        feasible["fleet_id"].eq("standard")
        & feasible["strategy"].eq("Individual Pickup")
    ]

    if len(reference) != 1:

        raise ValueError("Invalid reference.")

    if not np.allclose(
        reference["co2_reduction_pct"], 0
    ):

        raise ValueError(
            "Reference reduction must be zero."
        )

    return True


# ============================================================
# 4. MAIN
# ============================================================

def main():

    results = pd.read_csv(INPUT_PATH)

    df = calculate_sustainability(
        results,
        service_days=DEFAULT_SERVICE_DAYS,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        OUTPUT_DIR
        / "sustainability_results.csv"
    )

    df.to_csv(
        output_path,
        index=False,
    )

    feasible = df.loc[
        df["eligible_for_comparison"]
    ]

    columns = [

        "fleet_configuration",
        "strategy",
        "estimated_fuel_liters",
        "co2_kg_per_morning",
        "co2_kg_per_student",
        "annual_co2_tonnes",
        "co2_reduction_pct",
        "annual_co2_saving_kg",
    ]

    print("\n===== SUSTAINABILITY ANALYSIS =====")

    print(
        "Emission factor:",
        f"{DIESEL_CO2_KG_PER_LITRE:.4f} kg CO2/L",
    )

    print(
        "Annual service days:",
        DEFAULT_SERVICE_DAYS,
    )

    print("\n", feasible[columns].round(3).to_string(
        index=False
    ))

    print("\nTotal combinations:", len(df))

    print("Eligible combinations:", len(feasible))

    print("Emission calculation: PASS")

    print("Annual projection: PASS")

    print("Per-student calculation: PASS")

    print("Reference comparison: PASS")

    print("Ineligible result handling: PASS")

    print("Results saved:", output_path)

    print("\nSUSTAINABILITY ANALYSIS: SUCCESS")


if __name__ == "__main__":

    main()