
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parents[2]

RESULTS_DIR = BASE_DIR / "data" / "results"

PROCESSED_DIR = BASE_DIR / "data" / "processed"


RIDE_TIME_BANDS = [
    "0-15 min",
    "15-30 min",
    "30-45 min",
    "45-60 min",
    "60+ min",
]


def to_dictionary(value):

    if isinstance(value, dict):
        return value

    return value.to_dict()


def get_student_journeys(solution):

    solution = to_dictionary(solution)

    records = []

    for route in solution["routes"]:

        for journey in route["student_journeys"]:

            record = dict(journey)

            record["route_id"] = route["route_id"]

            record["algorithm"] = solution["algorithm"]

            record["bus_type"] = route["bus_type"]

            records.append(record)

    if not records:

        return pd.DataFrame(
            columns=[
                "student_id",
                "bus_id",
                "route_id",
                "algorithm",
                "ride_time_minutes",
                "direct_travel_time_minutes",
                "max_allowed_ride_time_minutes",
                "within_ride_time_limit",
                "pickup_time",
                "school_arrival_time",
                "additional_ride_time_minutes",
                "detour_ratio",
                "ride_time_band",
                "ride_time_utilisation_percent",
                "service_status",
            ]
        )

    df = pd.DataFrame(records)

    df["additional_ride_time_minutes"] = (
        df["ride_time_minutes"]
        - df["direct_travel_time_minutes"]
    )

    df["detour_ratio"] = np.divide(
        df["ride_time_minutes"].to_numpy(dtype=float),
        df["direct_travel_time_minutes"].to_numpy(dtype=float),
        out=np.full(len(df), np.nan),
        where=(
            df["direct_travel_time_minutes"]
            .to_numpy(dtype=float) > 0
        ),
    )

    df["ride_time_utilisation_percent"] = (
        df["ride_time_minutes"]
        / df["max_allowed_ride_time_minutes"]
        * 100
    )

    df["ride_time_band"] = pd.cut(
        df["ride_time_minutes"],
        bins=[0, 15, 30, 45, 60, np.inf],
        labels=RIDE_TIME_BANDS,
        include_lowest=True,
        right=True,
    )

    df["service_status"] = np.where(
        df["within_ride_time_limit"],
        "Within Limit",
        "Ride Time Exceeded",
    )

    return df


def calculate_student_experience(solution):

    solution = to_dictionary(solution)

    journeys = get_student_journeys(solution)

    total = int(solution["student_count"])

    assigned = len(journeys)

    unassigned = total - assigned

    compliant = int(
        journeys["within_ride_time_limit"].sum()
    )

    violations = assigned - compliant

    summary = {

        "algorithm": solution["algorithm"],

        "total_students": total,

        "assigned_students": assigned,

        "unassigned_students": unassigned,

        "coverage_percent": (
            assigned / total * 100
            if total > 0
            else 0
        ),

        "students_within_ride_limit": compliant,

        "students_exceeding_ride_limit": violations,

        "ride_time_compliance_percent": (
            compliant / assigned * 100
            if assigned > 0
            else None
        ),

        "ride_time_violation_percent": (
            violations / assigned * 100
            if assigned > 0
            else None
        ),

        "compliant_service_coverage_percent": (
            compliant / total * 100
            if total > 0
            else 0
        ),

        "operationally_feasible":
            solution["is_feasible"],
    }

    statistical_fields = [

        "minimum_ride_time_minutes",

        "mean_ride_time_minutes",

        "median_ride_time_minutes",

        "p90_ride_time_minutes",

        "p95_ride_time_minutes",

        "maximum_ride_time_minutes",

        "std_ride_time_minutes",

        "mean_direct_travel_time_minutes",

        "mean_additional_ride_time_minutes",

        "mean_detour_ratio",

        "earliest_pickup_time",

        "latest_pickup_time",
    ]

    if journeys.empty:

        summary.update({
            field: None
            for field in statistical_fields
        })

    else:

        ride = journeys["ride_time_minutes"]

        detour = journeys["detour_ratio"].dropna()

        summary.update({

            "minimum_ride_time_minutes":
                float(ride.min()),

            "mean_ride_time_minutes":
                float(ride.mean()),

            "median_ride_time_minutes":
                float(ride.median()),

            "p90_ride_time_minutes":
                float(ride.quantile(0.90)),

            "p95_ride_time_minutes":
                float(ride.quantile(0.95)),

            "maximum_ride_time_minutes":
                float(ride.max()),

            "std_ride_time_minutes":
                float(ride.std(ddof=0)),

            "mean_direct_travel_time_minutes":
                float(
                    journeys[
                        "direct_travel_time_minutes"
                    ].mean()
                ),

            "mean_additional_ride_time_minutes":
                float(
                    journeys[
                        "additional_ride_time_minutes"
                    ].mean()
                ),

            "mean_detour_ratio": (
                float(detour.mean())
                if not detour.empty
                else None
            ),

            "earliest_pickup_time":
                str(journeys["pickup_time"].min()),

            "latest_pickup_time":
                str(journeys["pickup_time"].max()),
        })

    distribution = []

    for band in RIDE_TIME_BANDS:

        count = int(
            (journeys["ride_time_band"] == band).sum()
        )

        distribution.append({

            "algorithm": solution["algorithm"],

            "ride_time_band": band,

            "student_count": count,

            "percentage": (
                count / assigned * 100
                if assigned > 0
                else 0
            ),
        })

    bus_records = []

    for bus_id, group in journeys.groupby("bus_id"):

        bus_records.append({

            "algorithm": solution["algorithm"],

            "bus_id": bus_id,

            "student_count": len(group),

            "mean_ride_time_minutes":
                float(group["ride_time_minutes"].mean()),

            "median_ride_time_minutes":
                float(group["ride_time_minutes"].median()),

            "max_ride_time_minutes":
                float(group["ride_time_minutes"].max()),

            "p95_ride_time_minutes":
                float(
                    group["ride_time_minutes"].quantile(0.95)
                ),

            "mean_detour_ratio": (
                float(group["detour_ratio"].mean())
                if group["detour_ratio"].notna().any()
                else None
            ),

            "ride_time_violations":
                int(
                    (~group["within_ride_time_limit"]).sum()
                ),

            "earliest_pickup_time":
                str(group["pickup_time"].min()),

            "latest_pickup_time":
                str(group["pickup_time"].max()),
        })

    return {

        "summary": summary,

        "journeys": journeys,

        "distribution": distribution,

        "bus_analysis": bus_records,
    }


def validate_student_experience(solution, analysis):

    solution = to_dictionary(solution)

    summary = analysis["summary"]

    journeys = analysis["journeys"]

    distribution = analysis["distribution"]

    assigned = summary["assigned_students"]

    checks = {

        "Correct assigned student count":
            assigned == solution["assigned_student_count"],

        "No duplicate student journeys":
            journeys["student_id"].is_unique,

        "Correct unassigned student count":
            summary["unassigned_students"]
            == len(solution["unassigned_students"]),

        "Correct coverage accounting":
            assigned + summary["unassigned_students"]
            == summary["total_students"],

        "Correct compliance accounting":
            summary["students_within_ride_limit"]
            + summary["students_exceeding_ride_limit"]
            == assigned,

        "Non-negative ride times":
            bool(
                (journeys["ride_time_minutes"] >= 0).all()
            ),

        "Correct distribution count":
            sum(
                record["student_count"]
                for record in distribution
            ) == assigned,

        "Correct distribution percentages":
            math.isclose(
                sum(
                    record["percentage"]
                    for record in distribution
                ),
                100 if assigned > 0 else 0,
                abs_tol=1e-8,
            ),

        "Correct bus student counts":
            sum(
                record["student_count"]
                for record in analysis["bus_analysis"]
            ) == assigned,

        "Correct ride time compliance flags":
            bool(
                (
                    journeys["within_ride_time_limit"]
                    == (
                        journeys["ride_time_minutes"]
                        <= journeys[
                            "max_allowed_ride_time_minutes"
                        ] + 1e-9
                    )
                ).all()
            ),

        "Correct mean ride time": (
            math.isclose(
                summary["mean_ride_time_minutes"],
                solution["mean_student_ride_time_minutes"],
                rel_tol=1e-9,
                abs_tol=1e-9,
            )
            if assigned > 0
            else True
        ),

        "Correct maximum ride time": (
            math.isclose(
                summary["maximum_ride_time_minutes"],
                solution["max_student_ride_time_minutes"],
                rel_tol=1e-9,
                abs_tol=1e-9,
            )
            if assigned > 0
            else True
        ),

        "Correct detour ratios":
            bool(
                (
                    journeys["detour_ratio"].dropna() >= 0
                ).all()
            ),

        "Valid coverage percentage":
            0 <= summary["coverage_percent"] <= 100,
    }

    return {
        name: bool(passed)
        for name, passed in checks.items()
    }


def load_solution(prefix):

    path = (
        RESULTS_DIR / f"{prefix}_solution.json"
    )

    with path.open("r", encoding="utf-8") as file:

        return json.load(file)


def main():

    print("=" * 70)
    print("STUDENT EXPERIENCE ANALYSIS")
    print("=" * 70)

    prefixes = [
        "basic_baseline",
        "baseline",
        "initial",
        "optimised",
    ]

    summaries = []

    distributions = []

    bus_records = []

    all_journeys = []

    total_checks = 0

    passed_checks = 0

    for prefix in prefixes:

        solution = load_solution(prefix)

        analysis = calculate_student_experience(
            solution
        )

        summary = analysis["summary"]

        summaries.append(summary)

        distributions.extend(
            analysis["distribution"]
        )

        bus_records.extend(
            analysis["bus_analysis"]
        )

        all_journeys.append(
            analysis["journeys"]
        )

        print("\n" + "=" * 55)

        print("Algorithm:", summary["algorithm"])

        print(
            "Assigned students:",
            summary["assigned_students"],
            "/",
            summary["total_students"],
        )

        print(
            "Coverage:",
            f"{summary['coverage_percent']:.2f}%",
        )

        print(
            "Compliant service coverage:",
            f"{summary['compliant_service_coverage_percent']:.2f}%",
        )

        print(
            "Ride time violations:",
            summary["students_exceeding_ride_limit"],
        )

        if summary["assigned_students"] > 0:

            for label, key in [

                ("Minimum", "minimum_ride_time_minutes"),

                ("Mean", "mean_ride_time_minutes"),

                ("Median", "median_ride_time_minutes"),

                ("P90", "p90_ride_time_minutes"),

                ("P95", "p95_ride_time_minutes"),

                ("Maximum", "maximum_ride_time_minutes"),

                ("Mean direct travel",
                 "mean_direct_travel_time_minutes"),

                ("Mean additional ride",
                 "mean_additional_ride_time_minutes"),
            ]:

                print(
                    f"{label}: {summary[key]:.2f} min"
                )

            if summary["mean_detour_ratio"] is not None:

                print(
                    "Mean detour ratio:",
                    f"{summary['mean_detour_ratio']:.2f}x",
                )

            print(
                "Earliest pickup:",
                summary["earliest_pickup_time"],
            )

            print(
                "Latest pickup:",
                summary["latest_pickup_time"],
            )

        print("\nRide time distribution:")

        for record in analysis["distribution"]:

            print(
                f"  {record['ride_time_band']:12s} | "
                f"{record['student_count']:3d} students | "
                f"{record['percentage']:.2f}%"
            )

        checks = validate_student_experience(
            solution,
            analysis,
        )

        total_checks += len(checks)

        passed_checks += sum(checks.values())

        print(
            "\nValidation:",
            f"{sum(checks.values())}/{len(checks)}",
        )

        for name, passed in checks.items():

            if not passed:
                print("[FAIL]", name)

    print("\n===== OPTIMISED BUS EXPERIENCE =====")

    for record in bus_records:

        if record["algorithm"] != summaries[-1]["algorithm"]:
            continue

        print(
            f"{record['bus_id']} | "
            f"{record['student_count']} students | "
            f"Mean: "
            f"{record['mean_ride_time_minutes']:.2f} min | "
            f"Max: "
            f"{record['max_ride_time_minutes']:.2f} min | "
            f"Violations: "
            f"{record['ride_time_violations']}"
        )

    basic = summaries[0]

    constrained = summaries[1]

    initial = summaries[2]

    optimised = summaries[3]

    final_checks = {

        "Optimised full coverage":
            optimised["coverage_percent"] == 100,

        "Optimised zero ride violations":
            optimised["students_exceeding_ride_limit"] == 0,

        "Optimised complete compliant service":
            optimised["compliant_service_coverage_percent"] == 100,

        "Basic baseline ride violations detected":
            basic["students_exceeding_ride_limit"] > 0,

        "Partial baseline coverage detected":
            constrained["coverage_percent"] < 100,

        "Initial solution operationally feasible":
            initial["operationally_feasible"],

        "Optimised solution operationally feasible":
            optimised["operationally_feasible"],
    }

    print("\n===== FINAL VALIDATION =====")

    for name, passed in final_checks.items():

        print(
            f"[{'PASS' if passed else 'FAIL'}] {name}"
        )

    total_checks += len(final_checks)

    passed_checks += sum(final_checks.values())

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    outputs = {

        "student_experience_comparison.csv":
            pd.DataFrame(summaries),

        "student_ride_time_distribution.csv":
            pd.DataFrame(distributions),

        "student_experience_by_bus.csv":
            pd.DataFrame(bus_records),

        "student_journey_analysis.csv":
            pd.concat(
                all_journeys,
                ignore_index=True,
            ),
    }

    for filename, dataframe in outputs.items():

        dataframe.to_csv(
            RESULTS_DIR / filename,
            index=False,
        )

    report = {

        "status": (
            "Ready"
            if total_checks == passed_checks
            else "Validation Failed"
        ),

        "algorithms": summaries,

        "total_checks": total_checks,

        "passed_checks": passed_checks,

        "failed_checks":
            total_checks - passed_checks,

        "all_checks_passed":
            total_checks == passed_checks,

        "methodology": {

            "ride_time":
                "Time from pickup departure after boarding "
                "to school arrival.",

            "direct_travel_time":
                "Travel time along the distance-shortest "
                "road path from pickup to school.",

            "detour_ratio":
                "Student ride time divided by direct "
                "travel time.",

            "compliance":
                "Students within their individual "
                "maximum ride time.",

            "compliant_service_coverage":
                "Students within the ride limit divided "
                "by all requested students.",

            "distribution":
                "Right-closed ride time intervals.",

            "limitations":
                "Synthetic students, estimated road speeds, "
                "no live traffic or observed satisfaction data.",
        },
    }

    report_path = (
        PROCESSED_DIR
        / "student_experience_summary.json"
    )

    with report_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )

    print("\n===== FINAL SUMMARY =====")

    print("Total checks:", total_checks)

    print("Passed checks:", passed_checks)

    print(
        "Failed checks:",
        total_checks - passed_checks,
    )

    print("\n===== SAVED FILES =====")

    for filename in outputs:

        print(RESULTS_DIR / filename)

    print(report_path)

    if total_checks != passed_checks:

        raise RuntimeError(
            "Student experience validation failed."
        )

    print(
        "\nStudent experience analysis "
        "completed successfully."
    )


if __name__ == "__main__":

    main()
