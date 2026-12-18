from pathlib import Path

import numpy as np
import pandas as pd

from src.routing.routing_data import (
    load_config,
    load_default_students,
)

from src.analytics.fleet_comparison import (
    build_mixed_fleet,
)

from src.analytics.pickup_comparison import (
    compare_pickup_strategies,
    validate_comparison,
)


BASE_DIR = Path(__file__).resolve().parents[2]

OUTPUT_DIR = (
    BASE_DIR
    / "data"
    / "results"
    / "integrated_optimisation"
)


# ============================================================
# 1. EXPERIMENT CONFIGURATION
# ============================================================

FLEET_CONFIGURATIONS = {

    "standard": {
        "name": "4 Medium Buses",
        "counts": [0, 4, 0, 0],
    },

    "reduced": {
        "name": "3 Medium Buses",
        "counts": [0, 3, 0, 0],
    },

    "mixed": {
        "name": "2 Large + 1 Small Bus",
        "counts": [1, 0, 2, 0],
    },

    "small": {
        "name": "4 Small Buses",
        "counts": [4, 0, 0, 0],
    },
}

PICKUP_STRATEGIES = [
    "Individual Pickup",
    "Shared Pickup",
    "Hybrid Pickup",
]


# ============================================================
# 2. PARETO ANALYSIS
# ============================================================

def add_pareto_analysis(results):

    df = results.copy()

    objectives = [
        "estimated_fuel_cost_qar",
        "used_buses",
        "mean_ride_time_minutes",
        "mean_modelled_walking_distance_m",
    ]

    eligible = df["eligible_for_comparison"]

    df["pareto_efficient"] = False

    candidates = df.loc[eligible, objectives]

    if candidates.empty:
        return df

    values = candidates.to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError(
            "Invalid Pareto objective values."
        )

    tolerance = 1e-9

    for i, candidate in enumerate(values):

        no_worse = (
            values <= candidate + tolerance
        ).all(axis=1)

        strictly_better = (
            values < candidate - tolerance
        ).any(axis=1)

        dominated = (
            no_worse & strictly_better
        ).any()

        df.loc[
            candidates.index[i],
            "pareto_efficient"
        ] = not dominated

    return df


# ============================================================
# 3. PERFORMANCE RANKINGS
# ============================================================

def add_performance_rankings(results):

    df = results.copy()

    eligible = df["eligible_for_comparison"]

    metrics = {
        "estimated_fuel_cost_qar": "fuel_cost_rank",
        "distance_km": "distance_rank",
        "used_buses": "used_bus_rank",
        "mean_ride_time_minutes": "ride_time_rank",
        "mean_modelled_walking_distance_m": "walking_rank",
    }

    for metric, rank_column in metrics.items():

        df[rank_column] = (
            df[metric]
            .where(eligible)
            .rank(method="min")
        )

    return df


# ============================================================
# 4. REFERENCE COMPARISON
# ============================================================

def add_reference_comparison(results):

    df = results.copy()

    reference = df.loc[
        df["fleet_id"].eq("standard")
        & df["strategy"].eq("Individual Pickup")
        & df["eligible_for_comparison"]
    ]

    metrics = {
        "distance_km": "reference_distance_saving_pct",
        "estimated_fuel_cost_qar":
            "reference_fuel_cost_saving_pct",
        "mean_ride_time_minutes":
            "reference_ride_improvement_pct",
    }

    for metric, output in metrics.items():

        df[output] = np.nan

        if reference.empty:
            continue

        value = reference.iloc[0][metric]

        if pd.notna(value) and value > 0:

            eligible = df["eligible_for_comparison"]

            df.loc[eligible, output] = (
                (value - df.loc[eligible, metric])
                / value * 100
            )

    return df


# ============================================================
# 5. INTEGRATED EXPERIMENT
# ============================================================

def run_integrated_optimisation(
    search_seconds=30,
    initial_attempts=50,
):

    config = load_config()

    students = load_default_students()

    if not students["data_type"].eq("Synthetic").all():

        raise ValueError(
            "Integrated experiment requires synthetic students."
        )

    if len(students) != 80:
        raise ValueError("Expected 80 default students.")

    records = []

    for fleet_id, definition in FLEET_CONFIGURATIONS.items():

        print("\n" + "=" * 70)
        print(f"FLEET: {definition['name']}")
        print("=" * 70, flush=True)

        fleet = build_mixed_fleet(
            definition["counts"],
            config=config,
        )

        total_capacity = sum(
            bus.capacity for bus in fleet
        )

        results, details = compare_pickup_strategies(
            students=students.copy(),
            fleet=fleet,
            config=config,
            hybrid_consent_percent=70,
            max_walking_distance_m=300,
            max_students_per_stop=5,
            search_seconds=search_seconds,
            initial_attempts=initial_attempts,
            random_seed=42,
            simulate_consent=True,
        )

        checks = validate_comparison(
            results=results,
            details=details,
            original_students=students,
            fleet=fleet,
            max_walking_distance_m=300,
            max_students_per_stop=5,
        )

        # Failed optimisation is not automatically
        # a failed experiment or corrupted dataset.

        expected_outcome_checks = (
            ": All students assigned",
            ": Operationally feasible",
        )

        structural_failures = [
            name
            for name, passed in checks.items()
            if not passed
            and not name.endswith(expected_outcome_checks)
            and name != "All structural solver checks passed"
        ]

        if structural_failures:

            raise RuntimeError(
                f"{fleet_id}: Structural validation failed: "
                f"{structural_failures}"
            )

        for _, row in results.iterrows():

            record = row.to_dict()

            strategy = record["strategy"]

            item = details[strategy]

            assigned = item["students"]

            solver_checks = item["validation"]

            failed_solver_checks = [
                name
                for name, passed in solver_checks.items()
                if not passed
            ]

            eligible = (
                bool(record["operationally_feasible"])
                and not failed_solver_checks
                and record["assigned_students"] == len(students)
                and record["coverage_percent"] == 100
                and record["ride_time_violations"] == 0
            )

            shared_mask = assigned[
                "assigned_pickup_type"
            ].eq("Shared")

            walking = pd.to_numeric(
                assigned.loc[
                    shared_mask,
                    "walking_distance_m"
                ],
                errors="raise",
            )

            if (
                walking.isna().any()
                or not np.isfinite(walking).all()
                or walking.lt(0).any()
                or walking.gt(300).any()
            ):

                raise ValueError(
                    "Invalid shared pickup walking distances."
                )

            mean_walking = (
                float(walking.sum()) / len(assigned)
            )

            max_walking = (
                float(walking.max())
                if not walking.empty
                else 0.0
            )
            record.update({

                "combination_id": (
                    fleet_id
                    + "_"
                    + strategy.split()[0].lower()
                ),

                "fleet_id": fleet_id,

                "fleet_configuration": definition["name"],

                "total_capacity": total_capacity,

                "mean_modelled_walking_distance_m":
                    mean_walking,

                "max_modelled_walking_distance_m":
                    max_walking,

                "eligible_for_comparison": eligible,

                "assignment_validation_passed": True,

                "solver_validation_passed":
                    not failed_solver_checks,

                "failed_solver_checks":
                    "; ".join(failed_solver_checks),

                "search_seconds": search_seconds,

                "initial_attempts": initial_attempts,

                "max_walking_distance_m": 300,

                "max_students_per_stop": 5,

                "hybrid_consent_percent": 70,

                "random_seed": 42,

                "simulated_consent": True,

                "synthetic_only": True,
            })

            # Preserve solver counts for diagnostics.
            # Do not present unsuccessful solver results
            # as achievable operational coverage.

            record["solver_assigned_students"] = (
                record["assigned_students"]
            )

            record["solver_coverage_percent"] = (
                record["coverage_percent"]
            )

            if not eligible:

                for column in [
                    "assigned_students",
                    "unassigned_students",
                    "coverage_percent",
                    "used_buses",
                    "distance_km",
                    "estimated_fuel_liters",
                    "estimated_fuel_cost_qar",
                    "mean_ride_time_minutes",
                    "max_ride_time_minutes",
                    "ride_time_violations",
                    "fleet_occupancy_percent",
                ]:

                    record[column] = np.nan

            records.append(record)

    results = pd.DataFrame(records)

    results = add_performance_rankings(results)

    results = add_pareto_analysis(results)

    results = add_reference_comparison(results)

    validate_integrated_results(results)

    return results


# ============================================================
# 6. FINAL VALIDATION
# ============================================================

def validate_integrated_results(df):

    expected = (
        len(FLEET_CONFIGURATIONS)
        * len(PICKUP_STRATEGIES)
    )

    if len(df) != expected:

        raise ValueError(
            "Incomplete experiment results."
        )

    if not df["combination_id"].is_unique:

        raise ValueError("Duplicate combination IDs.")

    if set(df["fleet_id"]) != set(FLEET_CONFIGURATIONS):

        raise ValueError("Unexpected fleet configurations.")

    for _, group in df.groupby("fleet_id"):

        if set(group["strategy"]) != set(PICKUP_STRATEGIES):

            raise ValueError(
                "Incomplete pickup strategy comparison."
            )

    if not df["total_students"].eq(80).all():

        raise ValueError(
            "Inconsistent student demand."
        )

    if not df["synthetic_only"].eq(True).all():

        raise ValueError("Invalid data provenance.")

    eligible = df["eligible_for_comparison"]

    feasible = df.loc[eligible]

    if not feasible["assigned_students"].eq(80).all():

        raise ValueError(
            "Incorrect feasible student coverage."
        )

    if not feasible["ride_time_violations"].eq(0).all():

        raise ValueError(
            "Feasible result contains ride violations."
        )

    if not (
        feasible["used_buses"]
        <= feasible["available_buses"]
    ).all():

        raise ValueError("Available fleet exceeded.")

    if not df.loc[
        ~eligible, "fuel_cost_rank"
    ].isna().all():

        raise ValueError(
            "Ineligible combination was ranked."
        )

    if df.loc[
        ~eligible, "pareto_efficient"
    ].any():

        raise ValueError(
            "Ineligible Pareto combination."
        )

    return True


# ============================================================
# 7. MAIN EXPERIMENT
# ============================================================

def main():

    results = run_integrated_optimisation(
        search_seconds=30,
        initial_attempts=50,
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_path = (
        OUTPUT_DIR / "integrated_results.csv"
    )

    results.to_csv(
        output_path,
        index=False,
    )

    columns = [
        "fleet_configuration",
        "strategy",
        "total_capacity",
        "total_stops",
        "assigned_students",
        "used_buses",
        "distance_km",
        "estimated_fuel_cost_qar",
        "mean_ride_time_minutes",
        "eligible_for_comparison",
        "pareto_efficient",
    ]

    print("\n===== INTEGRATED OPTIMISATION RESULTS =====")

    print(
        results[columns]
        .round(2)
        .to_string(index=False)
    )

    print("\nTotal combinations:", len(results))

    print(
        "Feasible combinations:",
        results["eligible_for_comparison"].sum(),
    )

    print(
        "Pareto-efficient combinations:",
        results["pareto_efficient"].sum(),
    )

    print("Experiment validation: PASS")

    print("Results saved:", output_path)

    print("\nINTEGRATED OPTIMISATION: SUCCESS")


if __name__ == "__main__":
    main()