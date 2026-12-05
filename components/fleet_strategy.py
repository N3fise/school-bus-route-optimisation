import hashlib

import pandas as pd
import plotly.express as px
import streamlit as st

from src.analytics.fleet_comparison import (
    compare_fleets,
    get_fleet_scenarios,
    build_mixed_fleet,
)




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


def render_fleet_strategy(state, banner=None):

    if banner is not None:
        banner('Fleet Strategy & Trade-offs', 'Compare fleet configurations, estimated fuel costs and student journey performance.')
    else:
        st.header('Fleet Strategy & Trade-offs')
        st.caption('Compare fleet configurations, estimated fuel costs and student journey performance.')

    students = state["students"]
    config = state["config"]

    student_count = len(students)

    ride_limit = float(
        students["max_ride_time_minutes"].max()
    )

    diesel_price = config["fuel"][
        "diesel_price_qar_per_liter"
    ]

    a, b, c = st.columns(3)

    a.metric("Active Students", student_count)

    b.metric(
        "Maximum Ride Time",
        f"{ride_limit:.0f} min"
    )

    c.metric(
        "Diesel Price",
        f"{diesel_price:.2f} QAR/L"
    )

    st.info(
        "All fleet configurations are evaluated using "
        "the same student population, road network, "
        "arrival time and ride-time constraints."
    )

    st.subheader("Fleet Configuration")

    fleet_scenarios = get_fleet_scenarios(
        student_count
    )

    bus_types = config["fleet"]["bus_types"]

    with st.expander(
        "Custom Mixed Fleet",
        expanded=True
    ):

        columns = st.columns(4)

        default_counts = fleet_scenarios[
            "Mixed Fleet"
        ]

        custom_counts = []

        for index, bus_type in enumerate(bus_types):

            with columns[index]:

                st.markdown(
                    f"**{bus_type['name']}**"
                )

                st.caption(
                    f"{bus_type['capacity']} seats | "
                    f"{bus_type['fuel_consumption_l_per_100km']} "
                    "L/100 km"
                )

                count = st.number_input(
                    "Available buses",
                    min_value=0,
                    max_value=12,
                    value=default_counts[index],
                    step=1,
                    key=f"mixed_bus_count_{index}"
                )

                custom_counts.append(int(count))

        total_buses = sum(custom_counts)

        total_seats = sum(
            count * bus_type["capacity"]
            for count, bus_type in zip(
                custom_counts,
                bus_types
            )
        )

        a, b = st.columns(2)

        a.metric("Custom Fleet Size", total_buses)

        b.metric("Custom Fleet Capacity", total_seats)

    valid_fleet = True

    try:

        build_mixed_fleet(
            custom_counts,
            config
        )

    except ValueError as error:

        st.warning(str(error))

        valid_fleet = False

    if total_seats < student_count:

        st.warning(
            "Custom fleet capacity is insufficient "
            "for complete student coverage."
        )

        valid_fleet = False

    fleet_scenarios["Mixed Fleet"] = custom_counts

    configuration_rows = []

    for name, counts in fleet_scenarios.items():

        configuration_rows.append({

            "Fleet": name,

            "20-seat buses": counts[0],

            "30-seat buses": counts[1],

            "40-seat buses": counts[2],

            "50-seat buses": counts[3],

            "Total buses": sum(counts),

            "Total seats": sum(
                count * bus_type["capacity"]
                for count, bus_type in zip(
                    counts,
                    bus_types
                )
            )
        })

    show_formatted_table(
        pd.DataFrame(configuration_rows),
        hide_index=True,
        use_container_width=True
    )

    search_seconds = st.selectbox(
        "Solver Search Time per Fleet (seconds)",
        [10, 15, 30, 60],
        index=1
    )

    # Identify the active comparison inputs.
    signature_data = (
        students.to_csv(index=False)
        + repr(fleet_scenarios)
        + repr(config)
        + str(search_seconds)
    )

    signature = hashlib.sha256(
        signature_data.encode("utf-8")
    ).hexdigest()

    if st.button(
        "Compare Fleet Strategies",
        type="primary",
        use_container_width=True,
        disabled=not valid_fleet
    ):

        try:

            with st.spinner(
                "Evaluating five fleet strategies. "
                "This may take a few minutes..."
            ):

                comparison, solutions = compare_fleets(
                    students=students,
                    config=config,
                    fleet_scenarios=fleet_scenarios,
                    search_seconds=search_seconds,
                    initial_attempts=30
                )

                st.session_state[
                    "fleet_strategy_result"
                ] = {

                    "signature": signature,

                    "comparison": comparison,

                    "solutions": solutions
                }

        except Exception as error:

            st.error(
                f"Fleet comparison failed: {error}"
            )

            return

    result = st.session_state.get(
        "fleet_strategy_result"
    )

    if (
        result is None
        or result["signature"] != signature
    ):

        st.caption(
            "Run the comparison to evaluate the "
            "current fleet configurations."
        )

        return

    comparison = result["comparison"]

    feasible = comparison.loc[
        comparison["eligible_for_comparison"]
    ].copy()

    st.divider()

    st.subheader("Fleet Comparison Results")

    a, b, c = st.columns(3)

    a.metric(
        "Fleet Strategies",
        len(comparison)
    )

    b.metric(
        "Feasible Strategies",
        len(feasible)
    )

    c.metric(
        "Structural Checks Passed",
        int(comparison["validation_checks"].sum())
    )

    display_columns = {

        "fleet_name": "Fleet",

        "available_buses": "Available Buses",

        "used_buses": "Used Buses",

        "total_capacity": "Seats",

        "assigned_students": "Students Served",

        "distance_km": "Distance (km)",

        "estimated_fuel_liters": "Fuel (L)",

        "estimated_fuel_cost_qar": "Fuel Cost (QAR)",

        "mean_ride_time_minutes": "Mean Ride (min)",

        "max_ride_time_minutes": "Max Ride (min)",

        "operationally_feasible": "Feasible"
    }

    show_formatted_table(
        comparison[list(display_columns)]
        .rename(columns=display_columns)
        ,
        hide_index=True,
        use_container_width=True
    )

    st.download_button(
        "Download Fleet Comparison",
        comparison.to_csv(index=False),
        file_name="fleet_strategy_comparison.csv",
        mime="text/csv"
    )

    if feasible.empty:

        st.warning(
            "No complete feasible fleet solution "
            "was found within the selected search "
            "limits. This does not prove infeasibility."
        )

        return

    st.subheader("Best Observed Feasible Strategies")

    lowest_cost = feasible.loc[
        feasible["estimated_fuel_cost_qar"].idxmin()
    ]

    shortest_ride = feasible.loc[
        feasible["mean_ride_time_minutes"].idxmin()
    ]

    shortest_distance = feasible.loc[
        feasible["distance_km"].idxmin()
    ]

    a, b, c = st.columns(3)

    a.metric(
        "Lowest Estimated Fuel Cost",
        f"{lowest_cost['estimated_fuel_cost_qar']:.2f} QAR"
    )

    a.caption(lowest_cost["fleet_name"])

    b.metric(
        "Shortest Average Ride",
        f"{shortest_ride['mean_ride_time_minutes']:.2f} min"
    )

    b.caption(shortest_ride["fleet_name"])

    c.metric(
        "Shortest Total Distance",
        f"{shortest_distance['distance_km']:.2f} km"
    )

    c.caption(shortest_distance["fleet_name"])

    left, right = st.columns(2)

    with left:

        fig = px.bar(
            feasible,
            x="fleet_name",
            y="estimated_fuel_cost_qar",
            color="fleet_name",
            text_auto=".2f",
            title="Estimated Fuel Cost by Fleet",
            labels={
                "fleet_name": "Fleet",
                "estimated_fuel_cost_qar": "QAR"
            }
        )

        fig.update_layout(
            showlegend=False
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        fig = px.bar(
            feasible,
            x="fleet_name",
            y="mean_ride_time_minutes",
            color="fleet_name",
            text_auto=".2f",
            title="Average Student Ride Time",
            labels={
                "fleet_name": "Fleet",
                "mean_ride_time_minutes": "Minutes"
            }
        )

        fig.update_layout(
            showlegend=False
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.subheader("Cost vs. Student Ride Time")

    # Pareto-efficient solutions:
    # no other feasible strategy is better in one
    # objective without being worse in the other.

    pareto_flags = []

    for _, row in feasible.iterrows():

        cost = row["estimated_fuel_cost_qar"]

        ride = row["mean_ride_time_minutes"]

        dominated = (

            (
                feasible["estimated_fuel_cost_qar"]
                <= cost
            )

            & (
                feasible["mean_ride_time_minutes"]
                <= ride
            )

            & (
                (
                    feasible["estimated_fuel_cost_qar"]
                    < cost
                )

                | (
                    feasible["mean_ride_time_minutes"]
                    < ride
                )
            )

        ).any()

        pareto_flags.append(not dominated)

    feasible["Pareto Status"] = [

        "Pareto Efficient" if flag else "Dominated"

        for flag in pareto_flags
    ]

    fig = px.scatter(
        feasible,
        x="estimated_fuel_cost_qar",
        y="mean_ride_time_minutes",
        color="Pareto Status",
        size="used_buses",
        text="fleet_name",
        hover_data=[
            "distance_km",
            "used_buses",
            "max_ride_time_minutes"
        ],
        color_discrete_map={
            "Pareto Efficient": "#0D9488",
            "Dominated": "#94A3B8"
        },
        labels={
            "estimated_fuel_cost_qar":
                "Estimated Fuel Cost (QAR)",

            "mean_ride_time_minutes":
                "Average Student Ride Time (min)"
        }
    )

    fig.update_traces(
        textposition="top center"
    )

    fig.update_layout(
        height=450,
        margin=dict(
            l=30,
            r=80,
            t=50,
            b=30
        )
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "Lower-left positions are preferable. "
        "Marker size represents the number of used buses. "
        "Pareto efficiency is evaluated only among "
        "the tested feasible strategies."
    )

    st.subheader("Decision Priorities")

    cost_weight = st.slider(
        "Fuel Cost Priority (%)",
        min_value=0,
        max_value=100,
        value=50,
        step=5
    )

    ride_weight = 100 - cost_weight

    st.caption(
        f"Fuel cost weight: {cost_weight}% | "
        f"Student ride time weight: {ride_weight}%"
    )

    def normalise(series):

        spread = series.max() - series.min()

        if spread == 0:

            return pd.Series(
                0.0,
                index=series.index
            )

        return (
            series - series.min()
        ) / spread

    feasible["decision_score"] = (

        cost_weight / 100

        * normalise(
            feasible["estimated_fuel_cost_qar"]
        )

        + ride_weight / 100

        * normalise(
            feasible["mean_ride_time_minutes"]
        )
    )

    ranked = feasible.sort_values(
        "decision_score"
    )

    best_score = ranked[
        "decision_score"
    ].min()

    best_names = ranked.loc[
        (
            ranked["decision_score"] - best_score
        ).abs() < 1e-9,
        "fleet_name"
    ].tolist()

    st.success(
        "Preferred observed strategy under "
        "the selected priorities: "
        + ", ".join(best_names)
    )

    show_formatted_table(
        ranked[
            [
                "fleet_name",
                "estimated_fuel_cost_qar",
                "mean_ride_time_minutes",
                "used_buses",
                "Pareto Status",
                "decision_score"
            ]
        ],
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "The decision score uses min-max normalisation. "
        "Lower scores are preferred. Changing priorities "
        "re-ranks existing solutions; it does not "
        "re-optimise routes."
    )

    st.subheader("Operational Cost Considerations")

    additional_bus_cost = st.number_input(
        "Illustrative non-fuel cost per used bus "
        "per morning (QAR)",
        min_value=0.0,
        max_value=1000.0,
        value=0.0,
        step=5.0
    )

    sensitivity = feasible.copy()

    sensitivity["additional_bus_cost_qar"] = (
        sensitivity["used_buses"]
        * additional_bus_cost
    )

    sensitivity["modelled_combined_cost_qar"] = (

        sensitivity["estimated_fuel_cost_qar"]

        + sensitivity["additional_bus_cost_qar"]
    )

    show_formatted_table(
        sensitivity[
            [
                "fleet_name",
                "used_buses",
                "estimated_fuel_cost_qar",
                "additional_bus_cost_qar",
                "modelled_combined_cost_qar"
            ]
        ]
        .sort_values("modelled_combined_cost_qar")
        ,
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "Optional sensitivity analysis only. "
        "The additional per-bus cost is a user-defined "
        "assumption, not verified Karwa operating data."
    )

    unsuccessful = comparison.loc[
        ~comparison["eligible_for_comparison"]
    ]

    if not unsuccessful.empty:

        st.subheader("Unsuccessful Fleet Strategies")

        for _, row in unsuccessful.iterrows():

            st.warning(
                f"{row['fleet_name']}: No complete "
                "feasible solution was found within "
                "the selected search limits."
            )

    st.info(
        "Routes are optimised for distance, not directly "
        "for fuel cost or student ride time. Results "
        "represent observed solutions rather than "
        "guaranteed global optima. Fuel consumption "
        "rates are modelling assumptions."
    )