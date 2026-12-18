from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent.parent

RESULTS_PATH = (
    BASE_DIR
    / "data"
    / "results"
    / "integrated_optimisation"
    / "integrated_results.csv"
)

STRATEGY_COLORS = {
    "Individual Pickup": "#64748B",
    "Shared Pickup": "#0D9488",
    "Hybrid Pickup": "#2563EB",
}

FLEET_ORDER = [
    "4 Medium Buses",
    "3 Medium Buses",
    "2 Large + 1 Small Bus",
    "4 Small Buses",
]

STRATEGY_ORDER = list(STRATEGY_COLORS)


# ============================================================
# 1. DATA LOADING
# ============================================================

def load_integrated_results():

    df = pd.read_csv(RESULTS_PATH)

    required = {
        "combination_id",
        "fleet_configuration",
        "strategy",
        "status",
        "total_capacity",
        "total_students",
        "total_stops",
        "assigned_students",
        "used_buses",
        "distance_km",
        "estimated_fuel_cost_qar",
        "mean_ride_time_minutes",
        "max_ride_time_minutes",
        "mean_modelled_walking_distance_m",
        "max_modelled_walking_distance_m",
        "reference_fuel_cost_saving_pct",
        "eligible_for_comparison",
        "pareto_efficient",
        "synthetic_only",
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if len(df) != 12:

        raise ValueError(
            "Expected 12 integrated evaluations."
        )

    if not df["combination_id"].is_unique:

        raise ValueError("Duplicate combination IDs.")

    if set(df["fleet_configuration"]) != set(FLEET_ORDER):

        raise ValueError("Unexpected fleet configuration.")

    for _, group in df.groupby("fleet_configuration"):

        if (
            len(group) != 3
            or set(group["strategy"]) != set(STRATEGY_ORDER)
        ):

            raise ValueError(
                "Incomplete strategy comparison."
            )

    if not df["synthetic_only"].eq(True).all():

        raise ValueError("Unexpected data provenance.")

    eligible = df["eligible_for_comparison"].eq(True)

    if not df.loc[
        eligible, "assigned_students"
    ].eq(80).all():

        raise ValueError(
            "Invalid feasible student coverage."
        )

    if df.loc[~eligible, "pareto_efficient"].any():

        raise ValueError(
            "Ineligible Pareto combination."
        )

    if not df.loc[
        ~eligible, "estimated_fuel_cost_qar"
    ].isna().all():

        raise ValueError(
            "Invalid cost for unsuccessful combination."
        )

    return df


# ============================================================
# 2. FEASIBILITY MATRIX
# ============================================================

def create_feasibility_matrix(df):

    frame = df.copy()

    frame["Result"] = frame[
        "eligible_for_comparison"
    ].map({
        True: "Feasible",
        False: "No Validated Solution",
    })

    matrix = frame.pivot(
        index="fleet_configuration",
        columns="strategy",
        values="Result",
    )

    return matrix.reindex(
        index=FLEET_ORDER,
        columns=STRATEGY_ORDER,
    )


# ============================================================
# 3. PERFORMANCE CHARTS
# ============================================================

def create_cost_chart(df):

    feasible = df.loc[
        df["eligible_for_comparison"]
    ].copy()

    fig = px.bar(
        feasible,
        x="fleet_configuration",
        y="estimated_fuel_cost_qar",
        color="strategy",
        barmode="group",
        color_discrete_map=STRATEGY_COLORS,
        category_orders={
            "strategy": STRATEGY_ORDER,
        },
        labels={
            "fleet_configuration": "",
            "estimated_fuel_cost_qar": "Fuel Cost (QAR)",
            "strategy": "Pickup Strategy",
        },
    )

    fig.update_traces(
        texttemplate="%{y:.2f}",
        textposition="outside",
    )

    fig.update_layout(
        height=420,
        legend_title_text="",
    )

    fig.update_yaxes(rangemode="tozero")

    return fig


def create_tradeoff_chart(df):

    feasible = df.loc[
        df["eligible_for_comparison"]
    ].copy()

    fig = px.scatter(
        feasible,
        x="mean_ride_time_minutes",
        y="estimated_fuel_cost_qar",
        color="strategy",
        color_discrete_map=STRATEGY_COLORS,
        hover_name="fleet_configuration",
        hover_data={
            "total_stops": True,
            "used_buses": True,
            "mean_modelled_walking_distance_m": ":.2f",
            "pareto_efficient": True,
        },
        labels={
            "mean_ride_time_minutes":
                "Mean Student Ride Time (min)",

            "estimated_fuel_cost_qar":
                "Estimated Fuel Cost (QAR)",

            "mean_modelled_walking_distance_m":
                "Shared Walking Burden per Student (m)",

            "strategy": "Pickup Strategy",

            "pareto_efficient": "Pareto Efficient",
        },
    )

    fig.update_traces(
        marker=dict(
            size=16,
            line=dict(width=1, color="white"),
        )
    )

    fig.update_layout(
        height=420,
        legend_title_text="",
    )

    return fig


# ============================================================
# 4. DASHBOARD
# ============================================================

def render_integrated_optimisation(banner):

    banner(
        "Integrated Fleet & Pickup Optimisation",
        "Compare fleet configurations and pickup strategies "
        "through operational cost, service feasibility "
        "and student experience.",
    )

    st.info(
        "SYNTHETIC EXPERIMENT | Precomputed comparisons "
        "for 80 students using modelled pickup preferences. "
        "Independent of the active sidebar scenario."
    )

    try:

        df = load_integrated_results()

    except Exception as exc:

        st.error(
            f"Integrated results could not be loaded: {exc}"
        )

        return

    feasible = df.loc[
        df["eligible_for_comparison"]
    ].copy()

    pareto = df.loc[
        df["pareto_efficient"]
    ].copy()

    # --------------------------------------------------------
    # HEADLINE METRICS
    # --------------------------------------------------------

    a, b, c, d = st.columns(4)

    a.metric(
        "Combinations Evaluated",
        len(df),
    )

    b.metric(
        "Feasible Combinations",
        len(feasible),
    )

    c.metric(
        "Pareto-Efficient Solutions",
        len(pareto),
    )

    d.metric(
        "Lowest Estimated Fuel Cost",
        (
            f"{feasible['estimated_fuel_cost_qar'].min():.2f} QAR"
            if not feasible.empty
            else "N/A"
        ),
    )

    st.divider()

    # --------------------------------------------------------
    # FEASIBILITY MATRIX
    # --------------------------------------------------------

    st.subheader("Fleet & Pickup Feasibility Matrix")

    matrix = create_feasibility_matrix(df)

    def style_result(value):

        if value == "Feasible":

            return (
                "background-color: #DCFCE7;"
                "color: #166534;"
            )

        return (
            "background-color: #F1F5F9;"
            "color: #475569;"
        )

    styled = matrix.style.map(style_result)

    st.dataframe(
        styled,
        use_container_width=True,
    )

    st.caption(
        "No validated solution means that the experimental "
        "search did not produce a complete validated plan. "
        "It does not establish mathematical infeasibility."
    )

    st.divider()

    # --------------------------------------------------------
    # PERFORMANCE ANALYSIS
    # --------------------------------------------------------

    st.subheader("Operational Performance & Trade-offs")

    if not feasible.empty:

        left, right = st.columns(2)

        with left:

            st.markdown("**Estimated Fuel Cost**")

            st.plotly_chart(
                create_cost_chart(df),
                use_container_width=True,
            )

        with right:

            st.markdown("**Fuel Cost vs Student Ride Time**")

            st.plotly_chart(
                create_tradeoff_chart(df),
                use_container_width=True,
            )

        st.caption(
            "Only complete validated solutions are compared. "
            "Fuel cost excludes vehicle ownership, maintenance "
            "and driver costs. Values represent morning pickup."
        )

    else:

        st.warning(
            "No complete validated solution was found."
        )

    st.divider()

    # --------------------------------------------------------
    # PARETO SOLUTIONS
    # --------------------------------------------------------

    st.subheader("Pareto-Efficient Alternatives")

    st.caption(
        "Non-dominated alternatives across estimated fuel "
        "cost, used buses, mean ride time and modelled "
        "shared-pickup walking burden."
    )

    display_columns = {
        "fleet_configuration": "Fleet",
        "strategy": "Pickup Strategy",
        "used_buses": "Used Buses",
        "total_stops": "Pickup Stops",
        "distance_km": "Distance (km)",
        "estimated_fuel_cost_qar": "Fuel Cost (QAR)",
        "mean_ride_time_minutes": "Mean Ride (min)",
        "max_ride_time_minutes": "Max Ride (min)",
        "mean_modelled_walking_distance_m":
            "Shared Walking Burden per Student (m)",
        "reference_fuel_cost_saving_pct":
            "Fuel Cost Saving vs Reference (%)",
    }

    if not pareto.empty:

        st.dataframe(
            pareto[list(display_columns)]
            .rename(columns=display_columns)
            .round(2),
            hide_index=True,
            use_container_width=True,
        )

        st.caption(
            "Pareto efficiency is evaluated only among "
            "the tested and validated combinations."
        )

    else:

        st.info("No eligible alternatives.")

    st.divider()

    # --------------------------------------------------------
    # COMPLETE RESULTS
    # --------------------------------------------------------

    st.subheader("Complete Combination Comparison")

    selected = st.selectbox(
        "Filter by fleet",
        ["All Fleets"] + FLEET_ORDER,
        key="integrated_fleet_filter",
    )

    filtered = df.copy()

    if selected != "All Fleets":

        filtered = filtered.loc[
            filtered["fleet_configuration"].eq(selected)
        ]

    complete_columns = {
        **display_columns,
        "assigned_students": "Assigned Students",
        "status": "Solver Status",
        "eligible_for_comparison": "Validated Solution",
        "pareto_efficient": "Pareto Efficient",
    }

    st.dataframe(
        filtered[list(complete_columns)]
        .rename(columns=complete_columns)
        .round(2),
        hide_index=True,
        use_container_width=True,
    )

    st.download_button(
        "Download Integrated Results",
        data=df.to_csv(index=False),
        file_name="integrated_results.csv",
        mime="text/csv",
        key="integrated_results_export",
    )

    # --------------------------------------------------------
    # METHODOLOGY
    # --------------------------------------------------------

    with st.expander("Methodology & Limitations"):

        st.markdown("""
- Four fleet configurations and three pickup strategies.
- All experiments use the same 80 synthetic students.
- Shared Pickup assumes 100% synthetic consent.
- Hybrid Pickup assumes 70% synthetic consent.
- Maximum modelled shared walking distance: 300 metres.
- Maximum students per shared stop: five.
- OR-Tools search budget: 30 seconds per combination,
  with up to 50 initial solution attempts.
- Reference: four medium buses with Individual Pickup.
- Only complete feasible and validated solutions
  are eligible for performance rankings.
- Pareto analysis uses four minimisation objectives:
  fuel cost, used buses, mean ride time and modelled
  shared-pickup walking burden.
- Shared walking burden is averaged over all students.
  Zero shared walking burden does not mean zero
  home-to-pickup walking distance.
- No real student or guardian consent is inferred.
- Results do not establish a globally optimal fleet.
        """)


# ============================================================
# 5. SMOKE TEST
# ============================================================

def smoke_test():

    df = load_integrated_results()

    matrix = create_feasibility_matrix(df)

    create_cost_chart(df).to_json()

    create_tradeoff_chart(df).to_json()

    print("\n===== INTEGRATED OPTIMISATION DASHBOARD =====")

    print("Combinations:", len(df))

    print(
        "Feasible:",
        df["eligible_for_comparison"].sum(),
    )

    print(
        "Pareto-efficient:",
        df["pareto_efficient"].sum(),
    )

    print("Feasibility matrix:", matrix.shape)

    print("Data validation: PASS")

    print("Chart serialization: PASS")

    print("\nINTEGRATED DASHBOARD: SUCCESS")


if __name__ == "__main__":

    smoke_test()