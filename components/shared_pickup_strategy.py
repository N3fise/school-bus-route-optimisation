import copy
import hashlib

import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components

from src.data_generation.pickup_preferences import (
    ensure_pickup_preferences,
    generate_synthetic_preferences
)

from src.optimisation.route_evaluator import (
    build_default_fleet
)

from src.analytics.pickup_comparison import (
    compare_pickup_strategies
)

from components.shared_pickup_map import (
    create_shared_pickup_map
)


STRATEGY_COLORS = {
    "Individual Pickup": "#64748B",
    "Shared Pickup": "#0D9488",
    "Hybrid Pickup": "#2563EB"
}




def display_table(frame):
    """Format a display-only copy; leave calculation and export data unchanged."""
    labels = {
        "student_id": "Student ID", "bus_id": "Bus ID",
        "candidate_id": "Candidate ID", "school_id": "School ID",
        "fleet_name": "Fleet", "used_buses": "Used Buses",
        "estimated_fuel_cost_qar": "Estimated Fuel Cost (QAR)",
        "mean_ride_time_minutes": "Average Ride Time (min)",
        "max_ride_time_minutes": "Maximum Ride Time (min)",
        "additional_bus_cost_qar": "Additional Bus Cost (QAR)",
        "modelled_combined_cost_qar": "Modelled Combined Cost (QAR)",
        "decision_score": "Decision Score",
        "ride_time_minutes": "Ride Time (min)",
        "direct_travel_time_minutes": "Direct Travel Time (min)",
        "distance_km": "Distance (km)",
        "estimated_fuel_liters": "Estimated Fuel (L)",
        "walking_distance_m": "Walking Distance (m)",
        "pickup_node_id": "Pickup Node ID", "pickup_location_id": "Pickup Location ID",
    }
    shown = frame.copy()
    shown.columns = [labels.get(c, c.replace("_", " ").title() if "_" in c else c) for c in shown.columns]
    formats = {}
    for col in shown.columns:
        if not pd.api.types.is_numeric_dtype(shown[col]) or pd.api.types.is_bool_dtype(shown[col]):
            continue
        name = col.lower()
        if "latitude" in name or "longitude" in name:
            fmt = "%.6f"
        elif name.endswith(" id"):
            continue
        elif name == "decision score":
            fmt = "%.3f"
        elif "walking distance" in name:
            fmt = "%.1f"
        elif pd.api.types.is_integer_dtype(shown[col]) or name in {"available buses", "used buses", "buses used", "assigned students", "students served", "shared students", "pickup stops", "stops saved", "students at stop", "seats"}:
            fmt = "%d"
        else:
            fmt = "%.2f"
        formats[col] = st.column_config.NumberColumn(format=fmt)
    return shown, formats


def show_formatted_table(frame, **kwargs):
    shown, formats = display_table(frame)
    st.dataframe(shown, column_config=formats, **kwargs)


def render_shared_pickup_strategy(state, banner=None):

    if banner is not None:
        banner('Pickup Strategy & Accessibility', 'Evaluate pickup strategies while respecting student preferences, walking limits and operational constraints.')
    else:
        st.header('Pickup Strategy & Accessibility')
        st.caption('Evaluate pickup strategies while respecting student preferences, walking limits and operational constraints.')

    config = copy.deepcopy(
        state["config"]
    )

    students = ensure_pickup_preferences(
        state["students"]
    )

    fleet = build_default_fleet(config)

    synthetic = students[
        "data_type"
    ].eq("Synthetic").all()

    st.info(
        "Individual pickup is the default. "
        "Shared pickup is optional and requires "
        "student or guardian consent."
    )

    st.subheader("Active Scenario")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Students",
        len(students)
    )

    c2.metric(
        "Available Buses",
        len(fleet)
    )

    c3.metric(
        "Total Capacity",
        sum(bus.capacity for bus in fleet)
    )

    c4.metric(
        "Diesel Price",
        f"{config['fuel']['diesel_price_qar_per_liter']:.2f} QAR/L"
    )

    st.divider()

    st.subheader("1. Pickup Strategy Settings")

    mode = st.radio(
        "Pickup mode",
        options=[
            "Individual Pickup",
            "Shared Pickup",
            "Hybrid Pickup"
        ],
        index=0,
        horizontal=True,
        key="pickup_strategy_mode"
    )

    descriptions = {
        "Individual Pickup":
            "Each student retains an individual "
            "pickup location.",

        "Shared Pickup":
            "Group consenting students when "
            "walking and capacity constraints "
            "allow it.",

        "Hybrid Pickup":
            "Combine shared and individual "
            "pickup according to student "
            "preferences."
    }

    st.caption(
        descriptions[mode]
    )

    c1, c2, c3 = st.columns(3)

    walking_limit = c1.slider(
        "Maximum Walking Distance (m)",
        min_value=150,
        max_value=500,
        value=300,
        step=50
    )

    group_limit = c2.slider(
        "Maximum Students per Shared Stop",
        min_value=2,
        max_value=10,
        value=5
    )

    search_seconds = c3.selectbox(
        "Solver Search Time per Strategy",
        options=[10, 15, 30, 60],
        index=2,
        format_func=lambda value: (
            f"{value} seconds"
        )
    )

    st.divider()

    st.subheader("2. Student Pickup Preferences")

    simulate_consent = False

    consent_percent = 70

    if synthetic:

        simulate_consent = st.checkbox(
            "Simulate consent for synthetic students",
            value=False,
            help=(
                "Only for demonstration data. "
                "Never used for real uploaded students."
            )
        )

        if simulate_consent:

            consent_percent = st.slider(
                "Hybrid Consent Rate (%)",
                min_value=0,
                max_value=100,
                value=70,
                step=5
            )

            students = generate_synthetic_preferences(
                students,
                consent_percent=consent_percent,
                random_seed=42
            )

            st.caption(
                "Shared scenario assumes 100% "
                "simulated consent. Hybrid uses "
                "the selected consent rate."
            )

    else:

        st.warning(
            "Uploaded student data detected. "
            "Consent will not be simulated."
        )

    preference_columns = [
        "student_id",
        "shared_pickup_allowed"
    ]

    preference_table = students[
        preference_columns
    ].copy()

    scenario_key = hashlib.sha256(
        students.to_csv(index=False).encode()
    ).hexdigest()[:16]

    edited_preferences = st.data_editor(
        preference_table,
        hide_index=True,
        use_container_width=True,
        disabled=(
            preference_columns
            if simulate_consent
            else ["student_id"]
        ),
        column_config={
            "student_id":
                st.column_config.TextColumn(
                    "Student ID"
                ),

            "shared_pickup_allowed":
                st.column_config.CheckboxColumn(
                    "Shared Pickup Allowed",
                    default=False
                )
        },
        key=f"pickup_preferences_{scenario_key}"
    )

    if not simulate_consent:

        preference_map = (
            edited_preferences
            .set_index("student_id")[
                "shared_pickup_allowed"
            ]
        )

        students["shared_pickup_allowed"] = (
            students["student_id"]
            .map(preference_map)
            .fillna(False)
            .astype(bool)
        )

    consenting = int(
        students["shared_pickup_allowed"].sum()
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Shared Pickup Allowed",
        consenting
    )

    c2.metric(
        "Individual Pickup Required",
        len(students) - consenting
    )

    c3.metric(
        "Consent Rate",
        f"{consenting / len(students) * 100:.1f}%"
    )

    st.divider()

    st.subheader("3. Optimise & Compare Strategies")

    st.caption(
        "All strategies use the same student "
        "locations, fleet and solver search budget. "
        "Initial solution search adds extra runtime."
    )

    signature_text = (
        students.to_csv(index=False)
        + repr(config)
        + repr(fleet)
        + repr(walking_limit)
        + repr(group_limit)
        + repr(search_seconds)
        + repr(simulate_consent)
        + repr(consent_percent)
    )

    signature = hashlib.sha256(
        signature_text.encode()
    ).hexdigest()

    if st.button(
        "Compare Pickup Strategies",
        type="primary",
        use_container_width=True
    ):

        try:

            with st.spinner(
                "Optimising three pickup strategies. "
                "This may take several minutes..."
            ):

                results, details = (
                    compare_pickup_strategies(
                        students=students,
                        fleet=fleet,
                        config=config,
                        hybrid_consent_percent=(
                            consent_percent
                        ),
                        max_walking_distance_m=(
                            walking_limit
                        ),
                        max_students_per_stop=(
                            group_limit
                        ),
                        search_seconds=search_seconds,
                        initial_attempts=150,
                        random_seed=42,
                        simulate_consent=(
                            simulate_consent
                        )
                    )
                )

                st.session_state[
                    "pickup_strategy_result"
                ] = {
                    "signature": signature,
                    "results": results,
                    "details": details,
                    "maps": {}
                }

        except Exception as error:

            st.error(
                f"Comparison failed: {error}"
            )

    cached = st.session_state.get(
        "pickup_strategy_result"
    )

    if cached is None:

        st.info(
            "Configure preferences and run "
            "the strategy comparison."
        )

        return

    if cached["signature"] != signature:

        st.warning(
            "Scenario settings have changed. "
            "Run the comparison again."
        )

        return

    results = cached["results"]

    details = cached["details"]

    feasible = results.loc[
        results["operationally_feasible"]
    ].copy()

    st.divider()

    st.subheader("4. Strategy Performance")

    if len(feasible) == len(results):

        st.success(
            "All three strategies satisfy "
            "the modelled operational constraints."
        )

    else:

        st.warning(
            "Some strategies did not find a "
            "feasible solution within the "
            "search limit."
        )

    columns = st.columns(3)

    for column, (_, result) in zip(
        columns,
        results.iterrows()
    ):

        with column:

            st.markdown(
                f"#### {result['strategy']}"
            )

            st.metric(
                "Pickup Stops",
                int(result["total_stops"])
            )

            st.metric(
                "Shared Students",
                int(result["shared_students"])
            )

            st.metric(
                "Coverage",
                f"{result['coverage_percent']:.1f}%"
            )

            if result["operationally_feasible"]:

                st.metric(
                    "Route Distance",
                    f"{result['distance_km']:.2f} km"
                )

                st.metric(
                    "Estimated Fuel Cost",
                    f"{result['estimated_fuel_cost_qar']:.2f} QAR"
                )

            else:

                st.error(
                    "No feasible solution found"
                )

    display_columns = {
        "strategy": "Strategy",
        "assigned_students": "Assigned Students",
        "shared_students": "Shared Students",
        "total_stops": "Pickup Stops",
        "stops_saved": "Stops Saved",
        "used_buses": "Buses Used",
        "distance_km": "Distance (km)",
        "estimated_fuel_liters": "Fuel (L)",
        "estimated_fuel_cost_qar": "Fuel Cost (QAR)",
        "mean_ride_time_minutes": "Mean Ride (min)",
        "max_ride_time_minutes": "Max Ride (min)",
        "operationally_feasible": "Feasible"
    }

    comparison_table = results[
        list(display_columns)
    ].rename(
        columns=display_columns
    )

    show_formatted_table(
        comparison_table,
        hide_index=True,
        use_container_width=True
    )

    st.download_button(
        "Download Strategy Comparison",
        data=results.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="pickup_strategy_comparison.csv",
        mime="text/csv"
    )

    if not feasible.empty:

        st.subheader("5. Operational Trade-offs")

        chart_columns = st.columns(2)

        metrics = [
            (
                "distance_km",
                "Route Distance (km)"
            ),
            (
                "estimated_fuel_cost_qar",
                "Estimated Fuel Cost (QAR)"
            ),
            (
                "mean_ride_time_minutes",
                "Mean Student Ride (min)"
            ),
            (
                "total_stops",
                "Number of Pickup Stops"
            )
        ]

        for index, (metric, title) in enumerate(metrics):

            fig = px.bar(
                feasible,
                x="strategy",
                y=metric,
                color="strategy",
                color_discrete_map=STRATEGY_COLORS,
                text_auto=".0f" if metric == "total_stops" else ".2f",
                title=title
            )

            fig.update_layout(
                showlegend=False,
                xaxis_title=None,
                yaxis_title=None,
                height=350
            )

            if metric == "total_stops":
                fig.update_yaxes(
                    tickmode="auto",
                    nticks=6,
                    tickformat=".0f"
                )

            with chart_columns[index % 2]:
                st.plotly_chart(
                    fig,
                    use_container_width=True,
                    key=f"pickup_chart_{metric}"
                )

        st.subheader("Annual Fuel Cost Impact")

        annual_days = st.slider(
            "Annual School Days",
            min_value=100,
            max_value=220,
            value=180,
            step=5,
            key="pickup_annual_days"
        )

        annual = feasible[
            [
                "strategy",
                "estimated_fuel_cost_qar"
            ]
        ].copy()

        annual["Annual Fuel Cost (QAR)"] = (
            annual["estimated_fuel_cost_qar"]
            * annual_days
        )

        baseline = annual.loc[
            annual["strategy"].eq(
                "Individual Pickup"
            )
        ]

        if not baseline.empty:

            annual["Annual Savings (QAR)"] = (

                baseline.iloc[0][
                    "Annual Fuel Cost (QAR)"
                ]

                - annual[
                    "Annual Fuel Cost (QAR)"
                ]
            )

        annual = annual.rename(
            columns={
                "strategy": "Strategy",
                "estimated_fuel_cost_qar":
                    "Daily Fuel Cost (QAR)"
            }
        )

        show_formatted_table(
            annual,
            hide_index=True,
            use_container_width=True
        )

        st.caption(
            "Morning pickup only. Excludes "
            "separate idling, driver, maintenance "
            "and vehicle ownership costs."
        )

    st.divider()

    st.subheader("6. Selected Strategy Details")

    selected = details[mode]

    assigned = selected["students"]

    solution = selected["solution"]

    selected_metrics = selected["metrics"]

    st.markdown(
        f"#### {mode}"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Shared Stops",
        selected_metrics["shared_stops"]
    )

    c2.metric(
        "Individual Stops",
        selected_metrics["individual_stops"]
    )

    c3.metric(
        "Stops Saved",
        selected_metrics["stops_saved"]
    )

    shared = assigned.loc[
        assigned["assigned_pickup_type"]
        .eq("Shared")
    ].copy()

    if not shared.empty:

        c1, c2 = st.columns(2)

        c1.metric(
            "Mean Shared Walking Distance",
            f"{shared['walking_distance_m'].mean():.1f} m"
        )

        c2.metric(
            "Maximum Shared Walking Distance",
            f"{shared['walking_distance_m'].max():.1f} m"
        )

        walking_fig = px.bar(
            shared,
            x="student_id",
            y="walking_distance_m",
            color="shared_group_id",
            title="Walking Distance by Student"
        )

        walking_fig.add_hline(
            y=walking_limit,
            line_dash="dash",
            line_color="#DC2626",
            annotation_text="Walking Limit"
        )

        walking_fig.update_layout(
            xaxis_title="Student",
            yaxis_title="Walking Distance (m)",
            legend_title="Shared Group"
        )

        st.plotly_chart(
            walking_fig,
            use_container_width=True
        )

    else:

        st.info(
            "No shared pickup groups in "
            "the selected strategy."
        )

    assignment_columns = {

        "student_id": "Student ID",

        "shared_pickup_allowed": "Consent",

        "assigned_pickup_type": "Pickup Type",

        "pickup_location_id": "Pickup Location",

        "shared_group_id": "Shared Group",

        "students_at_stop": "Students at Stop",

        "walking_distance_m": "Walking Distance (m)"
    }

    assignment_table = assigned[
        list(assignment_columns)
    ].rename(
        columns=assignment_columns
    )

    assignment_table["Walking Distance (m)"] = assignment_table["Walking Distance (m)"].map(
        lambda value: "N/A" if pd.isna(value) else f"{value:.1f}"
    )

    show_formatted_table(
        assignment_table,
        hide_index=True,
        use_container_width=True
    )

    st.download_button(
        "Download Student Pickup Assignments",
        data=assigned.to_csv(
            index=False
        ).encode("utf-8"),
        file_name=(
            mode.lower().replace(" ", "_")
            + "_assignments.csv"
        ),
        mime="text/csv"
    )

    st.divider()

    st.subheader("7. Interactive Pickup Map")

    if not selected_metrics[
        "operationally_feasible"
    ]:

        st.warning(
            "A validated feasible solution "
            "is required to display routes."
        )

        return

    if st.button(
        "Generate Selected Strategy Map",
        use_container_width=True
    ):

        try:

            with st.spinner(
                "Building road and pedestrian "
                "network geometries..."
            ):

                map_object = create_shared_pickup_map(
                    scenario=selected["scenario"],
                    solution=solution,
                    standalone=False
                )

                standalone_map = create_shared_pickup_map(
                    scenario=selected["scenario"],
                    solution=solution,
                    standalone=True
                )

                cached["maps"][mode] = {
                    "online": map_object.get_root().render(),
                    "standalone": standalone_map.get_root().render()
                }

        except Exception as error:

            st.error(
                f"Map generation failed: {error}"
            )

    map_versions = cached["maps"].get(mode)

    if isinstance(map_versions, str):
        st.info("Generate the map again to enable standalone export.")

    if isinstance(map_versions, dict):

        map_html = map_versions["online"]

        components.html(
            map_html,
            height=700,
            scrolling=False
        )

        st.download_button(
            "Download Interactive Map",
            data=map_versions["standalone"].encode("utf-8"),
            file_name=(
                mode.lower().replace(" ", "_")
                + "_map.html"
            ),
            mime="text/html"
        )

        st.caption(
            "The downloaded HTML uses the local OSM road network "
            "instead of online raster tiles. Internet access may "
            "still be required for map libraries."
        )

    st.caption(
        "Walking routes are estimated using "
        "OpenStreetMap pedestrian networks. "
        "Off-network connectors are modelled. "
        "Actual pedestrian safety, accessibility "
        "and guardian approval require "
        "field verification."
    )