import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from src.analytics.sustainability import (
    OUTPUT_DIR,
    DEFAULT_SERVICE_DAYS,
    DIESEL_CO2_KG_PER_LITRE,
    EMISSION_FACTOR_SOURCE,
    SOURCE_URL,
    calculate_sustainability,
    validate_sustainability,
)


RESULTS_PATH = (
    OUTPUT_DIR / "sustainability_results.csv"
)

STRATEGY_COLORS = {
    "Individual Pickup": "#64748B",
    "Shared Pickup": "#0D9488",
    "Hybrid Pickup": "#2563EB",
}


# ============================================================
# 1. DATA LOADING
# ============================================================

def load_sustainability_results():

    df = pd.read_csv(RESULTS_PATH)

    if len(df) != 12:

        raise ValueError(
            "Expected 12 sustainability evaluations."
        )

    validate_sustainability(df)

    return df


# ============================================================
# 2. CHARTS
# ============================================================

def create_emissions_chart(df):

    feasible = df.loc[
        df["eligible_for_comparison"]
    ]

    fig = px.bar(
        feasible,
        x="strategy",
        y="co2_kg_per_morning",
        color="strategy",
        color_discrete_map=STRATEGY_COLORS,
        hover_name="fleet_configuration",
        labels={
            "strategy": "",
            "co2_kg_per_morning":
                "Estimated CO2 per Morning (kg)",
        },
    )

    fig.update_traces(
        texttemplate="%{y:.2f}",
        textposition="outside",
    )

    fig.update_layout(
        height=420,
        showlegend=False,
        margin=dict(l=20, r=20, t=30, b=20),
    )

    fig.update_yaxes(rangemode="tozero")

    return fig


def create_annual_savings_chart(df):

    feasible = df.loc[
        df["eligible_for_comparison"]
    ]

    fig = px.bar(
        feasible,
        x="strategy",
        y="annual_co2_saving_kg",
        color="strategy",
        color_discrete_map=STRATEGY_COLORS,
        hover_name="fleet_configuration",
        labels={
            "strategy": "",
            "annual_co2_saving_kg":
                "Estimated Annual CO2 Savings (kg)",
        },
    )

    fig.update_traces(
        texttemplate="%{y:.2f}",
        textposition="outside",
    )

    fig.update_layout(
        height=420,
        showlegend=False,
        margin=dict(l=20, r=20, t=30, b=20),
    )

    fig.update_yaxes(rangemode="tozero")

    return fig


# ============================================================
# 3. DASHBOARD
# ============================================================

def render_sustainability(banner):

    banner(
        "Sustainability & CO2 Analysis",
        "Evaluate estimated fuel-related carbon emissions "
        "and environmental savings across school transport "
        "strategies.",
    )

    st.info(
        "MODELLED ENVIRONMENTAL IMPACT | "
        "Synthetic morning pickup experiments. "
        "Not measured fleet emissions."
    )

    try:

        source_results = load_sustainability_results()

    except Exception as exc:

        st.error(
            f"Sustainability results could not be loaded: {exc}"
        )

        return

    # --------------------------------------------------------
    # PROJECTION SETTINGS
    # --------------------------------------------------------

    st.subheader("Annual Projection Settings")

    service_days = st.slider(
        "Annual Morning Pickup Service Days",
        min_value=100,
        max_value=250,
        value=DEFAULT_SERVICE_DAYS,
        step=5,
        key="sustainability_service_days",
    )

    st.caption(
        "Illustrative service-day assumption, "
        "not an official Qatar school calendar. "
        "Changing this value updates annual projections only."
    )

    df = calculate_sustainability(
        source_results,
        service_days=int(service_days),
    )

    feasible = df.loc[
        df["eligible_for_comparison"]
    ].copy()

    if feasible.empty:

        st.warning(
            "No validated combination available."
        )

        return

    best = feasible.loc[
        feasible["co2_kg_per_morning"].idxmin()
    ]

    # --------------------------------------------------------
    # HEADLINE METRICS
    # --------------------------------------------------------

    st.subheader("Environmental Performance")

    a, b, c, d = st.columns(4)

    a.metric(
        "Lowest Morning CO2",
        f"{best['co2_kg_per_morning']:.2f} kg",
    )

    b.metric(
        "CO2 per Student",
        f"{best['co2_kg_per_student']:.3f} kg",
    )

    c.metric(
        "CO2 Reduction vs Reference",
        f"{best['co2_reduction_pct']:.2f}%",
    )

    d.metric(
        "Projected Annual CO2 Saving",
        f"{best['annual_co2_saving_kg']:.2f} kg",
    )

    st.caption(
        "Lowest-emission validated combination: "
        f"{best['fleet_configuration']} | "
        f"{best['strategy']}"
    )

    st.divider()

    # --------------------------------------------------------
    # EMISSIONS COMPARISON
    # --------------------------------------------------------

    st.subheader("Environmental Impact Comparison")

    left, right = st.columns(2)

    with left:

        st.markdown("**Morning Pickup CO2 Emissions**")

        st.plotly_chart(
            create_emissions_chart(df),
            use_container_width=True,
        )

    with right:

        st.markdown("**Projected Annual CO2 Savings**")

        st.plotly_chart(
            create_annual_savings_chart(df),
            use_container_width=True,
        )

    st.caption(
        "Only validated solutions are shown. "
        "Savings are measured against four medium buses "
        "using Individual Pickup."
    )

    st.divider()

    # --------------------------------------------------------
    # COMPLETE RESULTS
    # --------------------------------------------------------

    st.subheader("Sustainability Comparison")

    columns = {
        "fleet_configuration": "Fleet",
        "strategy": "Pickup Strategy",
        "estimated_fuel_liters": "Morning Fuel (L)",
        "co2_kg_per_morning": "Morning CO2 (kg)",
        "co2_kg_per_student": "CO2 per Student (kg)",
        "annual_fuel_litres": "Annual Fuel (L)",
        "annual_co2_tonnes": "Annual CO2 (tonnes)",
        "co2_reduction_pct": "CO2 Reduction (%)",
        "annual_co2_saving_kg": "Annual CO2 Saving (kg)",
        "eligible_for_comparison": "Validated Solution",
    }

    include_unsolved = st.checkbox(
        "Include combinations without validated solutions",
        value=False,
        key="sustainability_all_combinations",
    )

    display = df if include_unsolved else feasible

    st.dataframe(
        display[list(columns)]
        .rename(columns=columns)
        .round(3),
        hide_index=True,
        use_container_width=True,
    )

    st.download_button(
        "Download Sustainability Results",
        data=df.to_csv(index=False),
        file_name=f"sustainability_{service_days}_days.csv",
        mime="text/csv",
        key="sustainability_export",
    )

    st.divider()

    # --------------------------------------------------------
    # EMISSION FACTOR AND METHODOLOGY
    # --------------------------------------------------------

    st.subheader("Emission Factor & Methodology")

    a, b, c = st.columns(3)

    a.metric(
        "Diesel CO2 Factor",
        f"{DIESEL_CO2_KG_PER_LITRE:.4f} kg/L",
    )

    b.metric(
        "Service Days",
        service_days,
    )

    c.metric(
        "Emission Scope",
        "Tank-to-Wheel",
    )

    st.markdown(
        f"**Source:** [{EMISSION_FACTOR_SOURCE}]({SOURCE_URL})"
    )

    with st.expander("Calculation Methodology & Limitations"):

        st.markdown("""
- Diesel combustion factor: 10.21 kg CO2 per US gallon.
- Conversion: one US gallon equals 3.785411784 litres.
- Morning emissions = estimated fuel consumption
  multiplied by the diesel CO2 factor.
- Annual emissions = morning emissions multiplied
  by assumed annual service days.
- Per-student emissions use the number of students
  assigned to a validated solution.
- Savings are measured against the standard fleet
  with Individual Pickup.
- Annual projections assume identical morning
  operations on each selected service day.
- Afternoon return journeys are not included.
- Upstream fuel emissions and vehicle production
  emissions are excluded.
- Methane, nitrous oxide and other pollutants
  are excluded.
- The EPA factor is an external reference,
  not a Qatar-specific measured emission factor.
- No actual vehicle fuel or emission measurements
  are used.
        """)


# ============================================================
# 4. SMOKE TEST
# ============================================================

def smoke_test():

    df = load_sustainability_results()

    default = calculate_sustainability(
        df,
        service_days=180,
    )

    alternative = calculate_sustainability(
        df,
        service_days=200,
    )

    eligible = default["eligible_for_comparison"]

    if not np.allclose(

        default.loc[eligible, "co2_kg_per_morning"],

        alternative.loc[eligible, "co2_kg_per_morning"],

    ):

        raise ValueError(
            "Morning emissions changed with service days."
        )

    if not np.allclose(

        alternative.loc[eligible, "annual_co2_kg"],

        default.loc[eligible, "annual_co2_kg"] * 200 / 180,

    ):

        raise ValueError("Annual scaling failed.")

    create_emissions_chart(default).to_json()

    create_annual_savings_chart(default).to_json()

    print("\n===== SUSTAINABILITY DASHBOARD =====")

    print("Total combinations:", len(df))

    print(
        "Eligible combinations:",
        eligible.sum(),
    )

    print("Data validation: PASS")

    print("Morning emission consistency: PASS")

    print("Annual projection scaling: PASS")

    print("Chart serialization: PASS")

    print("\nSUSTAINABILITY DASHBOARD: SUCCESS")


if __name__ == "__main__":

    smoke_test()