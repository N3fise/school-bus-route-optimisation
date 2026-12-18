from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent.parent

RESULTS_PATH = (
    BASE_DIR
    / "data"
    / "results"
    / "reliability"
    / "reliability_results.csv"
)

SCENARIO_LABELS = {
    "baseline": "Normal Operation",
    "breakdown_1": "1 Bus Breakdown",
    "breakdown_2": "2 Bus Breakdown",
    "traffic_10": "Traffic +10%",
    "traffic_20": "Traffic +20%",
    "traffic_30": "Traffic +30%",
    "demand_10": "Demand +10%",
    "demand_20": "Demand +20%",
    "combined": "Combined Disruption",
}

STRATEGY_COLORS = {
    "Without Replanning": "#94A3B8",
    "With Replanning": "#0D9488",
}


# ============================================================
# DATA LOADING AND VALIDATION
# ============================================================

def load_reliability_results():

    df = pd.read_csv(RESULTS_PATH)

    required = {
        "scenario_id",
        "strategy",
        "status",
        "total_students",
        "assigned_students",
        "available_buses",
        "total_capacity",
        "coverage_pct",
        "late_bell_students",
        "ride_time_violations",
        "operationally_feasible",
        "synthetic_only",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if len(df) != 18:
        raise ValueError("Expected 18 evaluations.")

    if set(df["scenario_id"]) != set(SCENARIO_LABELS):
        raise ValueError("Unexpected scenario distribution.")

    if df.duplicated(
        ["scenario_id", "strategy"]
    ).any():
        raise ValueError("Duplicate evaluations.")

    for _, group in df.groupby("scenario_id"):

        if set(group["strategy"]) != set(STRATEGY_COLORS):
            raise ValueError("Incomplete strategy comparison.")

        if group["total_students"].nunique() != 1:
            raise ValueError("Inconsistent student demand.")

    if not df["synthetic_only"].eq(True).all():
        raise ValueError("Non-synthetic results detected.")

    feasible = df["operationally_feasible"].eq(True)

    if not df.loc[
        feasible, "coverage_pct"
    ].eq(100).all():
        raise ValueError("Feasible coverage must be 100%.")

    for column in [
        "late_bell_students",
        "ride_time_violations",
    ]:
        if not df.loc[feasible, column].eq(0).all():
            raise ValueError(f"Invalid feasible {column}.")

    recovery_failed = (
        df["strategy"].eq("With Replanning")
        & ~feasible
    )

    if not df.loc[
        recovery_failed, "coverage_pct"
    ].isna().all():
        raise ValueError(
            "Unsolved recovery coverage must be missing."
        )

    df["scenario"] = df["scenario_id"].map(
        SCENARIO_LABELS
    )

    return df


# ============================================================
# SUMMARY METRICS
# ============================================================

def calculate_summary(df):

    recovery = df.loc[
        df["strategy"].eq("With Replanning")
    ]

    disruptions = recovery.loc[
        recovery["scenario_id"].ne("baseline")
    ]

    successful = disruptions.loc[
        disruptions["operationally_feasible"].eq(True)
    ]

    feasible = recovery.loc[
        recovery["operationally_feasible"].eq(True)
    ]

    return {
        "scenarios": df["scenario_id"].nunique(),
        "evaluations": len(df),
        "disruptions": len(disruptions),
        "recovered": len(successful),
        "maximum_tested_feasible_demand": (
            int(feasible["total_students"].max())
        ),
    }


# ============================================================
# CHARTS
# ============================================================

def create_coverage_chart(df):

    fig = px.bar(
        df,
        x="scenario",
        y="coverage_pct",
        color="strategy",
        barmode="group",
        color_discrete_map=STRATEGY_COLORS,
        category_orders={
            "scenario": list(SCENARIO_LABELS.values()),
        },
        labels={
            "scenario": "",
            "coverage_pct": "Student Coverage (%)",
            "strategy": "Strategy",
        },
    )

    fig.update_layout(
        height=450,
        legend_title_text="",
        margin=dict(l=20, r=20, t=20, b=20),
    )

    fig.update_yaxes(range=[0, 105])

    return fig


def create_disruption_impact_chart(df):

    fixed = df.loc[
        df["strategy"].eq("Without Replanning")
    ].copy()

    chart_data = fixed.melt(
        id_vars=["scenario"],
        value_vars=[
            "late_bell_students",
            "ride_time_violations",
            "unassigned_students",
        ],
        var_name="impact",
        value_name="students",
    )

    chart_data["impact"] = chart_data["impact"].map({
        "late_bell_students": "Late to School",
        "ride_time_violations": "Ride Time Violations",
        "unassigned_students": "Unassigned Students",
    })

    fig = px.bar(
        chart_data,
        x="scenario",
        y="students",
        color="impact",
        barmode="group",
        color_discrete_map={
            "Late to School": "#DC2626",
            "Ride Time Violations": "#D97706",
            "Unassigned Students": "#64748B",
        },
        category_orders={
            "scenario": list(SCENARIO_LABELS.values()),
        },
        labels={
            "scenario": "",
            "students": "Number of Students",
            "impact": "Impact",
        },
    )

    fig.update_layout(
        height=450,
        legend_title_text="",
        margin=dict(l=20, r=20, t=20, b=20),
    )

    return fig


# ============================================================
# DASHBOARD
# ============================================================

def render_reliability_analysis(banner):

    banner(
        "Operational Reliability & Disruption Analysis",
        "Evaluate the resilience of school transport plans "
        "under fleet failures, traffic delays and demand growth."
    )

    st.info(
        "SYNTHETIC SCENARIOS | Precomputed morning pickup "
        "experiments. Not live traffic or operational records."
    )

    try:
        df = load_reliability_results()
        summary = calculate_summary(df)

    except Exception as exc:
        st.error(
            f"Reliability results could not be loaded: {exc}"
        )
        return

    # --------------------------------------------------------
    # HEADLINE METRICS
    # --------------------------------------------------------

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Scenarios Evaluated",
        summary["scenarios"],
    )

    c2.metric(
        "Strategy Evaluations",
        summary["evaluations"],
    )

    c3.metric(
        "Disruptions Recovered",
        f'{summary["recovered"]}/{summary["disruptions"]}',
    )

    c4.metric(
        "Highest Tested Feasible Demand",
        summary["maximum_tested_feasible_demand"],
    )

    st.divider()

    # --------------------------------------------------------
    # STRATEGY COMPARISON
    # --------------------------------------------------------

    st.subheader(
        "Student Coverage: Existing vs Replanned Routes"
    )

    st.plotly_chart(
        create_coverage_chart(df),
        use_container_width=True,
    )

    st.caption(
        "Coverage represents planned student assignments. "
        "It does not guarantee timely or compliant service. "
        "Missing recovery bars indicate that no complete "
        "feasible solution was returned, not zero coverage."
    )

    st.subheader("Operational Impact Without Replanning")

    st.plotly_chart(
        create_disruption_impact_chart(df),
        use_container_width=True,
    )

    st.caption(
        "Student impact categories may overlap. "
        "The counts should not be added together. "
        "Late arrival is measured against school bell time."
    )

    st.divider()

    # --------------------------------------------------------
    # SCENARIO INSPECTOR
    # --------------------------------------------------------

    st.subheader("Scenario Inspector")

    selected = st.selectbox(
        "Select disruption scenario",
        options=list(SCENARIO_LABELS),
        format_func=lambda value: SCENARIO_LABELS[value],
        key="reliability_scenario",
    )

    scenario = df.loc[
        df["scenario_id"].eq(selected)
    ].copy()

    fixed = scenario.loc[
        scenario["strategy"].eq("Without Replanning")
    ].iloc[0]

    recovery = scenario.loc[
        scenario["strategy"].eq("With Replanning")
    ].iloc[0]

    a, b, c = st.columns(3)

    a.metric(
        "Student Demand",
        int(fixed["total_students"]),
    )

    b.metric(
        "Available Buses",
        int(fixed["available_buses"]),
    )

    c.metric(
        "Available Seats",
        int(fixed["total_capacity"]),
    )

    if recovery["operationally_feasible"]:

        st.success(
            "A complete feasible route plan was obtained "
            "within the experimental search settings."
        )

    elif recovery["status"] == "Insufficient Capacity":

        st.error(
            "Available fleet capacity is insufficient "
            "to accommodate all students."
        )

    else:

        st.warning(
            "No complete feasible solution was found "
            "within the experimental search settings. "
            "This does not prove that no feasible solution exists."
        )

    display_columns = {
        "strategy": "Strategy",
        "status": "Status",
        "assigned_students": "Assigned Students",
        "unassigned_students": "Unassigned Students",
        "coverage_pct": "Coverage (%)",
        "late_bell_students": "Late to School",
        "ride_time_violations": "Ride Time Violations",
        "mean_ride_time_minutes": "Mean Ride (min)",
        "max_ride_time_minutes": "Max Ride (min)",
        "distance_km": "Distance (km)",
        "estimated_fuel_cost_qar": "Estimated Fuel Cost (QAR)",
        "operationally_feasible": "Feasible",
    }

    st.dataframe(
        scenario[list(display_columns)]
        .rename(columns=display_columns)
        .round(2),
        hide_index=True,
        use_container_width=True,
    )

    st.divider()

    # --------------------------------------------------------
    # COMPLETE EXPERIMENT RESULTS
    # --------------------------------------------------------

    st.subheader("Scenario Comparison")

    comparison_columns = {
        "scenario": "Scenario",
        **display_columns,
    }

    st.dataframe(
        df[list(comparison_columns)]
        .rename(columns=comparison_columns)
        .round(2),
        hide_index=True,
        use_container_width=True,
    )

    st.download_button(
        "Download Reliability Results",
        data=df.drop(columns="scenario").to_csv(
            index=False
        ),
        file_name="reliability_results.csv",
        mime="text/csv",
        key="reliability_export",
    )

    # --------------------------------------------------------
    # METHODOLOGY
    # --------------------------------------------------------

    with st.expander("Methodology & Limitations"):

        st.markdown("""
- Nine synthetic scenarios and two planning strategies.
- The baseline uses 80 synthetic students and four
  30-seat school buses.
- Traffic disruptions multiply driving times without
  changing distances or pickup service durations.
- Fleet failures remove the most heavily loaded buses
  first as a conservative stress assumption.
- Demand growth preserves the original students and
  adds new synthetic pickup locations.
- Existing routes retain their original departure schedules.
- Replanning may adjust departure times to meet the
  target school arrival time.
- Replanning uses a 60-second OR-Tools search limit and
  up to 100 initial solution attempts.
- No partial recovery optimisation is performed.
- Results are precomputed, not real-time dispatch decisions.
- Feasible results are evaluated against the modeled
  capacity, arrival and ride time constraints.
        """)


# ============================================================
# SMOKE TEST
# ============================================================

def smoke_test():

    df = load_reliability_results()
    summary = calculate_summary(df)

    coverage = create_coverage_chart(df)
    impact = create_disruption_impact_chart(df)

    coverage.to_json()
    impact.to_json()

    print("\n===== RELIABILITY DASHBOARD =====")

    for key, value in summary.items():
        print(f"{key}: {value}")

    print("Scenario validation: PASS")
    print("Strategy comparison: PASS")
    print("Missing recovery values: PASS")
    print("Chart serialization: PASS")

    print("\nRELIABILITY DASHBOARD: SUCCESS")


if __name__ == "__main__":
    smoke_test()