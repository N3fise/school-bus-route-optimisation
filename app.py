
import copy
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
import streamlit.components.v1 as components

from src.routing.routing_data import (
    load_config,
    load_road_network,
)
from src.routing.matrix_cache import (
    get_scenario_matrices,
)
from src.data_generation.generate_students import (
    generate_students,
)
from src.data_generation.upload_students import load_uploaded_students

from src.optimisation.route_models import BusSpec

from src.optimisation.basic_baseline import (
    solve_basic_nearest_neighbour,
)
from src.optimisation.ortools_solver import (
    solve_ortools,
)
from src.optimisation.initial_solution import (
    find_initial_solution,
)
from src.analytics.fuel_cost import (
    calculate_solution_fuel_cost,
    calculate_savings,
)
from src.analytics.student_experience import (
    calculate_student_experience,
)
from components.route_map import create_route_map
from components.fleet_strategy import render_fleet_strategy
from components.shared_pickup_strategy import (
    render_shared_pickup_strategy
)
from components.reliability_analysis import (
    render_reliability_analysis,
)
from components.integrated_optimisation import (
    render_integrated_optimisation,
)
from components.sustainability import (
    render_sustainability,
)


BASE_DIR = Path(__file__).resolve().parent

COLORS = [
    "#0D9488",
    "#2563EB",
    "#EA580C",
    "#9333EA",
    "#DC2626",
    "#0891B2",
    "#CA8A04",
    "#DB2777",
    "#4F46E5",
    "#65A30D",
    "#475569",
    "#92400E",
]


st.set_page_config(
    page_title="School Transport Intelligence",
    page_icon="🚌",
    layout="wide",
    initial_sidebar_state="expanded",
)


def load_styles():
    css_path = BASE_DIR / "assets" / "style.css"
    if css_path.is_file():
        st.markdown(
            "<style>" + css_path.read_text(encoding="utf-8") + "</style>",
            unsafe_allow_html=True,
        )


load_styles()


@st.cache_data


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


def get_config():

    return load_config()


@st.cache_resource
def get_graph():

    return load_road_network()


def to_dict(value):

    if isinstance(value, dict):
        return value

    return value.to_dict()


def build_fleet(
    bus_count,
    capacity,
    config,
):

    bus_types = config["fleet"]["bus_types"]

    matching = next(
        (
            bus_type
            for bus_type in bus_types
            if bus_type["capacity"] == capacity
        ),
        None,
    )

    if matching is None:

        raise ValueError(
            "Unsupported bus capacity."
        )

    return [

        BusSpec(
            bus_id=f"BUS-{index + 1:03d}",
            capacity=capacity,
            bus_type=matching["name"],
            fuel_consumption_l_per_100km=(
                matching[
                    "fuel_consumption_l_per_100km"
                ]
            ),
        )

        for index in range(bus_count)
    ]


def solve_scenario(
    students,
    fleet,
    config,
    search_seconds=30,
):

    scenario = get_scenario_matrices(
        students
    )

    target = config["school"][
        "target_arrival_time"
    ]

    bell = config["school"]["bell_time"]

    basic = solve_basic_nearest_neighbour(
        scenario=scenario,
        fleet=fleet,
        target_arrival_time=target,
        bell_time=bell,
    )

    optimised = solve_ortools(
        scenario=scenario,
        fleet=fleet,
        target_arrival_time=target,
        bell_time=bell,
        time_limit_seconds=search_seconds,
        use_warm_start=True,
        initial_attempts=100,
    )

    return {

        "students": students,

        "scenario": scenario,

        "fleet": fleet,

        "basic": to_dict(basic),

        "optimised": to_dict(optimised),

        "config": copy.deepcopy(config),
    }


def load_default_scenario(config):

    students = generate_students(
        student_count=config["students"][
            "default_count"
        ],
        random_seed=config["students"][
            "random_seed"
        ],
    )

    fleet = build_fleet(
        config["fleet"]["default_bus_count"],
        config["fleet"]["default_capacity"],
        config,
    )

    scenario = get_scenario_matrices(
        students
    )

    result_dir = BASE_DIR / "data" / "results"

    basic_path = (
        result_dir / "basic_baseline_solution.json"
    )

    opt_path = (
        result_dir / "optimised_solution.json"
    )

    if basic_path.exists() and opt_path.exists():

        with basic_path.open(
            encoding="utf-8"
        ) as file:

            basic = json.load(file)

        with opt_path.open(
            encoding="utf-8"
        ) as file:

            optimised = json.load(file)

        expected_ids = students[
            "student_id"
        ].tolist()

        expected_locations = scenario[
            "locations"
        ]["location_id"].tolist()

        def matches_default(solution):

            if solution["student_count"] != len(students):
                return False

            if solution["available_bus_count"] != len(fleet):
                return False

            seen = []

            for route in solution["routes"]:

                if route["bus_capacity"] != fleet[0].capacity:
                    return False

                if route["fuel_consumption_l_per_100km"] != (
                    fleet[0].fuel_consumption_l_per_100km
                ):
                    return False

                indices = route["stop_sequence"]

                if any(
                    i < 0 or i >= len(expected_locations)
                    for i in indices
                ):
                    return False

                if route["location_sequence"] != [
                    expected_locations[i]
                    for i in indices
                ]:
                    return False

                seen.extend(
                    j["student_id"]
                    for j in route["student_journeys"]
                )

            seen.extend(
                solution["unassigned_students"]
            )

            return sorted(seen) == sorted(expected_ids)

        if (
            matches_default(basic)
            and matches_default(optimised)
            and optimised["is_feasible"]
        ):

            return {

                "students": students,

                "scenario": scenario,

                "fleet": fleet,

                "basic": basic,

                "optimised": optimised,

                "config": copy.deepcopy(config),
            }

    return solve_scenario(
        students,
        fleet,
        config,
    )


def get_analyses(state):

    price = state["config"]["fuel"][
        "diesel_price_qar_per_liter"
    ]

    basic_fuel = calculate_solution_fuel_cost(
        state["basic"],
        price,
    )

    opt_fuel = calculate_solution_fuel_cost(
        state["optimised"],
        price,
    )

    basic_experience = calculate_student_experience(
        state["basic"]
    )

    opt_experience = calculate_student_experience(
        state["optimised"]
    )

    savings = calculate_savings(
        basic_fuel,
        opt_fuel,
    )

    return {

        "basic_fuel": basic_fuel,

        "opt_fuel": opt_fuel,

        "basic_experience": basic_experience,

        "opt_experience": opt_experience,

        "savings": savings,
    }


def banner(title, subtitle):

    st.markdown(
        f"""
        <div class="section-banner">
            <h2>{title}</h2>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_chart(fig):

    fig.update_layout(
        paper_bgcolor="white",
        plot_bgcolor="white",
        font_color="#334155",
        margin=dict(
            l=20,
            r=20,
            t=50,
            b=20,
        ),
        legend_title_text="",
    )

    fig.update_xaxes(
        showgrid=False
    )

    fig.update_yaxes(
        gridcolor="#E2E8F0"
    )

    return fig


def show_solution_status(solution):

    if solution["is_feasible"]:

        st.success(
            "All students are assigned and "
            "all modelled operational constraints "
            "are satisfied."
        )

    else:

        st.error(
            "No complete feasible solution was "
            "found for the selected scenario. "
            "This does not prove infeasibility."
        )

        st.write(
            "Unassigned students:",
            len(solution["unassigned_students"]),
        )

        violations = solution["violations"]
        if violations:
            with st.expander(
                f"Constraint violation details ({len(violations)})",
                expanded=False,
            ):
                for violation in violations:
                    st.write("•", violation)


def comparison_table(state, analyses):

    records = []

    for key, label in [

        ("basic", "Basic Nearest Neighbour"),

        ("optimised", "Optimised Solution"),
    ]:

        solution = state[key]

        fuel = analyses[
            "basic_fuel"
            if key == "basic"
            else "opt_fuel"
        ]["summary"]

        records.append({

            "Method": label,

            "Students served":
                solution["assigned_student_count"],

            "Unassigned":
                len(solution["unassigned_students"]),

            "Buses used":
                solution["used_bus_count"],

            "Distance (km)":
                solution["total_distance_km"],

            "Fuel (L)":
                fuel["estimated_fuel_liters"],

            "Fuel cost (QAR)":
                fuel["estimated_fuel_cost_qar"],

            "Mean ride (min)":
                solution[
                    "mean_student_ride_time_minutes"
                ] if solution["routes"] else None,

            "Max ride (min)":
                solution[
                    "max_student_ride_time_minutes"
                ] if solution["routes"] else None,

            "Feasible":
                solution["is_feasible"],
        })

    return pd.DataFrame(records)


def render_overview(state, analyses):

    banner(
        "Executive Overview",
        "School transport operational performance",
    )

    solution = state["optimised"]

    fuel = analyses["opt_fuel"]["summary"]

    experience = analyses[
        "opt_experience"
    ]["summary"]

    savings = analyses["savings"]

    st.caption(
        state["config"]["school"]["name"]
        + " | Morning pickup scenario"
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "Students Served",
        f"{solution['assigned_student_count']}"
        f" / {solution['student_count']}",
    )

    b.metric(
        "Total Distance",
        f"{solution['total_distance_km']:.2f} km"
        if solution["routes"] else "N/A",
    )

    c.metric(
        "Estimated Fuel Cost",
        f"{fuel['estimated_fuel_cost_qar']:.2f} QAR"
        if solution["routes"] else "N/A",
    )

    d.metric(
        "Average Ride Time",
        f"{experience['mean_ride_time_minutes']:.2f} min"
        if solution["routes"] else "N/A",
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "Buses Used",
        f"{solution['used_bus_count']}"
        f" / {solution['available_bus_count']}",
    )

    b.metric(
        "Fleet Occupancy",
        f"{solution['fleet_occupancy_percent']:.1f}%",
    )

    c.metric(
        "Ride Time Violations",
        experience["students_exceeding_ride_limit"],
    )

    d.metric(
        "Compliant Coverage",
        f"{experience['compliant_service_coverage_percent']:.1f}%",
    )

    show_solution_status(solution)

    st.subheader("Baseline Comparison")

    comparison = comparison_table(
        state,
        analyses,
    )

    show_formatted_table(
        comparison,
        hide_index=True,
        use_container_width=True,
    )

    if savings["comparable_student_coverage"]:

        a, b, c = st.columns(3)

        a.metric(
            "Distance Saving",
            f"{savings['distance_saving_percent']:.2f}%",
        )

        b.metric(
            "Fuel Saving",
            f"{savings['fuel_saving']:.2f} L",
        )

        c.metric(
            "Fuel Cost Saving",
            f"{savings['cost_saving']:.2f} QAR",
        )

        st.caption(
            savings["comparison_note"]
        )

        left, right = st.columns(2)

        with left:

            fig = px.bar(
                comparison,
                x="Method",
                y="Distance (km)",
                color="Method",
                text_auto=".2f",
                title="Total Route Distance",
                color_discrete_sequence=[
                    "#94A3B8",
                    "#0D9488",
                ],
            )

            fig.update_layout(
                showlegend=False
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True,
            )

        with right:

            fig = px.bar(
                comparison,
                x="Method",
                y="Fuel cost (QAR)",
                color="Method",
                text_auto=".2f",
                title="Estimated Fuel Cost",
                color_discrete_sequence=[
                    "#94A3B8",
                    "#0D9488",
                ],
            )

            fig.update_layout(
                showlegend=False
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True,
            )

    else:

        st.warning(
            "Savings are not calculated because "
            "the solutions do not have comparable "
            "complete student coverage."
        )

    st.info(
        "Real OpenStreetMap road network. "
        "Synthetic or user-uploaded student locations; synthetic depot. "
        "Estimated fuel costs, not actual operating costs."
    )


def render_scenario_builder(state):

    banner(
        "Scenario Builder",
        "Configure demand, fleet and routing constraints",
    )

    config = get_config()

    st.info("Generate synthetic students or upload a CSV of student locations.")
    source = st.radio("Student Data Source", ["Generate Synthetic Students", "Upload Student Locations (CSV)"], index=int(state["students"]["data_type"].eq("User Uploaded").all()))
    uploaded_mode = source == "Upload Student Locations (CSV)"
    uploaded_file = None
    if uploaded_mode:
        template = BASE_DIR / "data" / "templates" / "student_locations_template.csv"
        if template.exists():
            st.download_button("Download Example CSV Template", template.read_bytes(), file_name=template.name, mime="text/csv")
        st.caption("Required columns: student_id, latitude, longitude. Optional: shared_pickup_allowed (true/false; defaults to false). Use anonymised or synthetic locations only. Locations must be within the supported catchment and pickup network.")
        uploaded_file = st.file_uploader("Upload Student Locations", type=["csv"])

    with st.form("scenario_form"):

        left, right = st.columns(2)

        with left:

            student_count = len(state["students"])
            if not uploaded_mode:
                student_count = st.slider("Number of Students", min_value=10, max_value=200, value=max(10, min(200, student_count)), step=1)

            bus_count = st.slider(
                "Available Buses",
                min_value=1,
                max_value=12,
                value=len(state["fleet"]),
            )

            capacities = [20, 30, 40, 50]

            current_capacity = state[
                "fleet"
            ][0].capacity

            capacity = st.selectbox(
                "Bus Capacity",
                capacities,
                index=capacities.index(
                    current_capacity
                ),
            )

        with right:

            ride_limit = st.slider(
                "Maximum Student Ride Time (min)",
                min_value=15,
                max_value=90,
                value=int(
                    state["students"][
                        "max_ride_time_minutes"
                    ].iloc[0]
                ),
                step=5,
            )

            seed = st.number_input(
                "Random Seed",
                min_value=0,
                max_value=999999,
                value=int(
                    state["config"]["students"][
                        "random_seed"
                    ]
                ),
                step=1,
                disabled=uploaded_mode,
            )

            search_seconds = st.selectbox(
                "Solver Search Time (seconds)",
                [10, 20, 30, 60],
                index=2,
            )

        diesel_price = st.number_input(
            "Diesel Price (QAR/L)",
            min_value=0.01,
            max_value=20.0,
            value=float(
                state["config"]["fuel"][
                    "diesel_price_qar_per_liter"
                ]
            ),
            step=0.05,
        )

        submitted = st.form_submit_button(
            "Upload & Optimise Routes" if uploaded_mode else "Generate Students & Optimise Routes",
            type="primary",
            use_container_width=True,
        )

    st.subheader("Active Scenario")

    a, b, c = st.columns(3)

    a.metric(
        "Students",
        len(state["students"]),
    )

    b.metric(
        "Available Seats",
        sum(
            bus.capacity
            for bus in state["fleet"]
        ),
    )

    c.metric(
        "Available Buses",
        len(state["fleet"]),
    )

    if submitted:

        if uploaded_mode and uploaded_file is None:
            st.error("Please upload a CSV file first.")
            return

        scenario_config = copy.deepcopy(config)

        scenario_config["students"][
            "random_seed"
        ] = int(seed)

        scenario_config["students"][
            "max_ride_time_minutes"
        ] = ride_limit

        scenario_config["fuel"][
            "diesel_price_qar_per_liter"
        ] = float(diesel_price)

        try:

            with st.spinner(
                "Generating students and optimising "
                "routes. Please wait..."
            ):

                if uploaded_mode:
                    uploaded_file.seek(0)
                    students = load_uploaded_students(uploaded_file, max_ride_time_minutes=ride_limit)
                else:
                    students = generate_students(student_count=student_count, random_seed=int(seed))
                if bus_count * capacity < len(students):
                    st.error(f"Insufficient fleet capacity: {bus_count * capacity} seats for {len(students)} students.")
                    return
                scenario_config["students"]["location_source"] = "User Uploaded" if uploaded_mode else "Synthetic"

                students[
                    "max_ride_time_minutes"
                ] = ride_limit

                fleet = build_fleet(
                    bus_count,
                    capacity,
                    scenario_config,
                )

                result = solve_scenario(
                    students,
                    fleet,
                    scenario_config,
                    search_seconds,
                )

                st.session_state["active_scenario"] = (
                    result
                )

                st.session_state["map_cache"] = {}

            st.rerun()

        except Exception as error:

            st.exception(error)

    show_solution_status(
        state["optimised"]
    )

    st.subheader("Active Student Dataset")
    st.caption("Data source: " + ", ".join(state["students"]["data_type"].unique()))

    show_formatted_table(
        state["students"],
        hide_index=True,
        use_container_width=True,
    )

    st.download_button(
        "Download Student Dataset",
        state["students"].to_csv(index=False),
        file_name="scenario_students.csv",
        mime="text/csv",
    )

    if st.button("Restore Default Scenario"):

        with st.spinner(
            "Restoring default scenario..."
        ):

            st.session_state["active_scenario"] = (
                load_default_scenario(config)
            )

            st.session_state["map_cache"] = {}

        st.rerun()


def render_route_optimisation(state, analyses):

    banner(
        "Route Optimisation",
        "Interactive road-network routing and bus schedules",
    )

    selected = st.radio(
        "Solution",
        [
            "Optimised Solution",
            "Basic Nearest Neighbour",
        ],
        horizontal=True,
    )

    key = (
        "optimised"
        if selected == "Optimised Solution"
        else "basic"
    )

    solution = state[key]

    show_solution_status(solution)

    a, b, c = st.columns(3)

    a.metric(
        "Used Buses",
        solution["used_bus_count"],
    )

    b.metric(
        "Total Distance",
        f"{solution['total_distance_km']:.2f} km"
        if solution["routes"] else "N/A",
    )

    c.metric(
        "Students Assigned",
        solution["assigned_student_count"],
    )

    show_homes = st.checkbox(
        "Show student homes",
        value=False,
    )

    cache_key = (
        key,
        show_homes,
    )

    if cache_key not in st.session_state[
        "map_cache"
    ]:

        with st.spinner(
            "Building actual road-network geometries..."
        ):

            route_map, metadata = create_route_map(
                graph=get_graph(),
                scenario=state["scenario"],
                students=state["students"],
                solution=solution,
                config=state["config"],
                show_homes=show_homes,
            )

            st.session_state["map_cache"][
                cache_key
            ] = route_map.get_root().render()

    map_html = st.session_state[
        "map_cache"
    ][cache_key]

    components.html(
        map_html,
        height=650,
        scrolling=False,
    )

    st.caption(
        "Numbered markers indicate pickup order. "
        "Click a marker or route for details. "
        "Bus routes follow actual OSM road geometry."
    )

    # Build a standalone export only when requested, using the active scenario.
    export_key = (key, show_homes, "standalone")
    if st.button("Prepare HTML Map Download", key="prepare_route_map"):
        if export_key not in st.session_state["map_cache"]:
            with st.spinner("Preparing local road-network map..."):
                export_map, _ = create_route_map(
                    graph=get_graph(),
                    scenario=state["scenario"],
                    students=state["students"],
                    solution=solution,
                    config=state["config"],
                    show_homes=show_homes,
                    standalone=True,
                )
                st.session_state["map_cache"][export_key] = (
                    export_map.get_root().render()
                )

    if export_key in st.session_state["map_cache"]:
        st.download_button(
            "Download Route Map (HTML)",
            data=st.session_state["map_cache"][export_key].encode("utf-8"),
            file_name=f"{key}_route_map.html",
            mime="text/html",
            key="download_route_map",
        )
    st.caption(
        "HTML exports use the local OSM road network instead of online "
        "raster tiles. Browser libraries may still require internet access."
    )

    st.subheader("Bus Route Details")

    fuel_key = (
        "opt_fuel"
        if key == "optimised"
        else "basic_fuel"
    )

    fuel_routes = {

        record["bus_id"]: record

        for record in analyses[fuel_key]["routes"]
    }

    records = []

    for route in solution["routes"]:

        fuel = fuel_routes[route["bus_id"]]

        records.append({

            "Bus": route["bus_id"],

            "Type": route["bus_type"],

            "Students": route["student_count"],

            "Capacity": route["bus_capacity"],

            "Distance (km)": route["distance_km"],

            "Departure": route["departure_time"],

            "Arrival": route["arrival_time"],

            "Mean Ride (min)":
                route["mean_ride_time_minutes"],

            "Max Ride (min)":
                route["max_ride_time_minutes"],

            "Fuel (L)":
                fuel["estimated_fuel_liters"],

            "Cost (QAR)":
                fuel["estimated_fuel_cost_qar"],

            "Feasible": route["is_feasible"],
        })

    route_df = pd.DataFrame(records)

    show_formatted_table(
        route_df,
        hide_index=True,
        use_container_width=True,
    )

    if solution["routes"]:

        selected_bus = st.selectbox(
            "View Pickup Schedule",
            [
                route["bus_id"]
                for route in solution["routes"]
            ],
        )

        route = next(

            route

            for route in solution["routes"]

            if route["bus_id"] == selected_bus
        )

        journeys = pd.DataFrame(
            route["student_journeys"]
        )

        columns = [

            "student_id",

            "pickup_order",

            "pickup_time",

            "school_arrival_time",

            "ride_time_minutes",

            "within_ride_time_limit",
        ]

        show_formatted_table(
            journeys[columns],
            hide_index=True,
            use_container_width=True,
        )

    st.download_button(
        "Download Route Details",
        route_df.to_csv(index=False),
        file_name="bus_routes.csv",
        mime="text/csv",
    )

    st.download_button(
        "Download Complete Solution",
        json.dumps(
            solution,
            indent=2,
            allow_nan=False,
        ),
        file_name="routing_solution.json",
        mime="application/json",
    )


def render_student_experience(state, analyses):

    banner(
        "Student Experience",
        "Ride time, service coverage and pickup performance",
    )

    analysis = analyses["opt_experience"]

    summary = analysis["summary"]

    if summary["assigned_students"] == 0:

        st.warning(
            "No student journeys are available."
        )

        return

    a, b, c, d = st.columns(4)

    a.metric(
        "Average Ride",
        f"{summary['mean_ride_time_minutes']:.2f} min",
    )

    b.metric(
        "Median Ride",
        f"{summary['median_ride_time_minutes']:.2f} min",
    )

    c.metric(
        "P95 Ride Time",
        f"{summary['p95_ride_time_minutes']:.2f} min",
    )

    d.metric(
        "Maximum Ride",
        f"{summary['maximum_ride_time_minutes']:.2f} min",
    )

    a, b, c = st.columns(3)

    a.metric(
        "Compliant Coverage",
        f"{summary['compliant_service_coverage_percent']:.1f}%",
    )

    b.metric(
        "Earliest Pickup",
        summary["earliest_pickup_time"],
    )

    c.metric(
        "Latest Pickup",
        summary["latest_pickup_time"],
    )

    distribution = pd.DataFrame(

        analyses["basic_experience"]["distribution"]

        + analysis["distribution"]
    )

    fig = px.bar(
        distribution,
        x="ride_time_band",
        y="student_count",
        text_auto=".0f",
        color="algorithm",
        barmode="group",
        title="Student Ride Time Distribution",
        labels={
            "ride_time_band": "Ride Time",
            "student_count": "Students",
        },
        color_discrete_sequence=[
            "#94A3B8",
            "#0D9488",
        ],
    )

    st.plotly_chart(
        style_chart(fig),
        use_container_width=True,
    )

    journeys = analysis["journeys"]

    fig = px.box(
        journeys,
        x="bus_id",
        y="ride_time_minutes",
        color="bus_id",
        points="all",
        title="Ride Time by Bus",
        color_discrete_sequence=COLORS,
        labels={
            "bus_id": "Bus",
            "ride_time_minutes": "Ride Time (min)",
        },
    )

    limits = journeys[
        "max_allowed_ride_time_minutes"
    ].unique()

    if len(limits) == 1:

        fig.add_hline(
            y=float(limits[0]),
            line_dash="dash",
            line_color="#DC2626",
            annotation_text="Maximum allowed ride",
        )

    fig.update_layout(
        showlegend=False
    )

    st.plotly_chart(
        style_chart(fig),
        use_container_width=True,
    )

    st.subheader("Bus-Level Student Experience")

    show_formatted_table(
        pd.DataFrame(
            analysis["bus_analysis"]
        ),
        hide_index=True,
        use_container_width=True,
    )

    st.subheader("Individual Student Journeys")

    bus_filter = st.multiselect(
        "Filter by Bus",
        sorted(
            journeys["bus_id"].unique()
        ),
    )

    filtered = journeys.copy()

    if bus_filter:

        filtered = filtered[
            filtered["bus_id"].isin(bus_filter)
        ]

    columns = [

        "student_id",

        "bus_id",

        "pickup_order",

        "pickup_time",

        "school_arrival_time",

        "ride_time_minutes",

        "direct_travel_time_minutes",

        "detour_ratio",

        "service_status",
    ]

    show_formatted_table(
        filtered[columns],
        hide_index=True,
        use_container_width=True,
    )

    st.download_button(
        "Download Student Journey Analysis",
        filtered.to_csv(index=False),
        file_name="student_journeys.csv",
        mime="text/csv",
    )

    st.caption(
        "Ride time starts after boarding and ends "
        "at school arrival. These are modelled "
        "service-quality indicators."
    )


def render_fleet_cost(state, analyses):

    banner(
        "Fleet & Cost Analysis",
        "Diesel consumption and financial performance",
    )

    solution = state["optimised"]

    if not solution["routes"]:

        st.warning(
            "No routes are available for cost analysis."
        )

        return

    fuel = analyses["opt_fuel"]["summary"]

    a, b, c, d = st.columns(4)

    a.metric(
        "Estimated Fuel",
        f"{fuel['estimated_fuel_liters']:.2f} L",
    )

    b.metric(
        "Morning Fuel Cost",
        f"{fuel['estimated_fuel_cost_qar']:.2f} QAR",
    )

    c.metric(
        "Fuel Cost per Student",
        f"{fuel['fuel_cost_per_student_qar']:.2f} QAR",
    )

    d.metric(
        "Diesel Price",
        f"{fuel['diesel_price_qar_per_liter']:.2f} QAR/L",
    )

    routes = pd.DataFrame(
        analyses["opt_fuel"]["routes"]
    )

    left, right = st.columns(2)

    with left:

        fig = px.bar(
            routes,
            x="bus_id",
            y="estimated_fuel_cost_qar",
            color="bus_id",
            text_auto=".2f",
            title="Estimated Fuel Cost by Bus",
            color_discrete_sequence=COLORS,
            labels={
                "bus_id": "Bus",
                "estimated_fuel_cost_qar": "Cost (QAR)",
            },
        )

        fig.update_layout(
            showlegend=False
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True,
        )

    with right:

        fig = px.bar(
            routes,
            x="bus_id",
            y=["student_count", "bus_capacity"],
            text_auto=".0f",
            labels={"bus_id": "Bus", "value": "Students / Seats", "variable": "Metric"},
            barmode="group",
            title="Fleet Capacity Utilisation",
            color_discrete_sequence=[
                "#0D9488",
                "#CBD5E1",
            ],
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True,
        )

    st.subheader("Annual Fuel Cost Projection")

    days = st.slider(
        "Number of Morning Operations",
        min_value=100,
        max_value=220,
        value=180,
        step=5,
    )

    basic_cost = analyses[
        "basic_fuel"
    ]["summary"]["estimated_fuel_cost_qar"]

    opt_cost = fuel["estimated_fuel_cost_qar"]

    a, b = st.columns(2)

    a.metric(
        "Projected Optimised Fuel Cost",
        f"{opt_cost * days:,.2f} QAR",
    )

    if analyses["savings"][
        "comparable_student_coverage"
    ]:

        b.metric(
            "Projected Fuel Cost Saving",
            f"{(basic_cost - opt_cost) * days:,.2f} QAR",
        )

        st.caption(
            analyses["savings"]["comparison_note"]
        )

    else:

        b.metric(
            "Projected Fuel Cost Saving",
            "N/A",
        )

    st.caption(
        "Projection assumes identical morning "
        "pickup operations. Not an actual "
        "school-year operating budget."
    )

    st.subheader("Fleet Fuel Cost Details")

    show_formatted_table(
        routes,
        hide_index=True,
        use_container_width=True,
    )

    st.download_button(
        "Download Fuel Cost Analysis",
        routes.to_csv(index=False),
        file_name="fleet_fuel_cost.csv",
        mime="text/csv",
    )

    st.info(
        "Fuel = Distance × Consumption / 100. "
        "Cost = Fuel × Diesel Price. "
        "Separate idling, AC, maintenance, "
        "driver and capital costs are excluded."
    )


def render_methodology(state):

    banner(
        "Data Sources & Methodology",
        "Transparent assumptions and reproducible modelling",
    )
    st.subheader("Algorithmic Architecture")


    st.markdown("""
    | Algorithm / Technique | Application |
    |---|---|
    | Directed Multigraph | Real road network representation |
    | KD-Tree | Spatial matching of student pickup locations |
    | Dijkstra | Shortest road-network distance calculation |
    | Distance & Time Matrices | Precomputed routing costs |
    | K-Means | Geographical student clustering |
    | Linear Sum Assignment | Capacity-aware initial allocation |
    | Nearest Neighbour | Baseline route construction |
    | OR-Tools (CVRP) | Constrained vehicle routing |
    | Warm Start | Feasible initial route assignment |
    | Guided Local Search | Iterative route improvement |
    | Bounded Dijkstra | Pedestrian walking-distance estimation |
    | Scenario-Based Stress Testing | Fleet failures, traffic delays and demand growth |
    | Recovery Optimisation | Replanning under disrupted operational constraints |
    | Pareto Dominance Analysis | Comparison of validated fleet and pickup combinations |
    | Emission Factor Modelling | Estimated direct CO2 emissions from diesel consumption |
    """)

    st.info(
        "Dijkstra calculates distances along actual roads, "
        "while OR-Tools determines vehicle assignments "
        "and optimal pickup sequences within the "
        "configured search budget."
    )

    st.subheader("Project Scope")

    st.write(
        "school bus route optimisation for "
        "Mowasalat (Karwa), Technical Affairs "
        "& Innovation, using a real school in Qatar."
    )

    sources = pd.DataFrame([

        {
            "Component": "School",
            "Source": "Doha College - Al Wajba Campus",
            "Data Type": "Real location",
        },

        {
            "Component": "Road Network",
            "Source": "OpenStreetMap / OSMnx",
            "Data Type": "Real geospatial data",
        },

        {
            "Component": "Student Homes",
            "Source": "CSV upload or residential candidate sampling",
            "Data Type": ", ".join(state["students"]["data_type"].unique()),
        },

        {
            "Component": "Bus Depot",
            "Source": "Modelled road-network location",
            "Data Type": "Synthetic",
        },

        {
            "Component": "Fleet",
            "Source": "Illustrative bus specifications",
            "Data Type": "Assumption",
        },

        {
            "Component": "Fuel Price",
            "Source": "Configured Qatar diesel reference",
            "Data Type": "Adjustable reference",
        },
                {
            "Component": "Disruption Scenarios",
            "Source": "Project-defined experimental scenarios",
            "Data Type": "Synthetic assumptions",
        },

        {
            "Component": "Integrated Strategy Results",
            "Source": "OR-Tools fleet and pickup experiments",
            "Data Type": "Modelled results",
        },

        {
            "Component": "Diesel CO2 Emission Factor",
            "Source": "US EPA 2025, Table 2",
            "Data Type": "External reference",
        },
    ])

    show_formatted_table(
        sources,
        hide_index=True,
        use_container_width=True,
    )

    st.subheader("Extended Decision Support Methodology")

    st.markdown("""
    | Analysis | Method | Experimental Scope |
    |---|---|---|
    | Operational Reliability | Stress testing and route replanning | 9 scenarios, 18 evaluations |
    | Integrated Optimisation | Fleet and pickup strategy comparison | 12 configurations |
    | Sustainability | Fuel-based direct CO2 estimation | Validated morning pickup solutions |
    """)

    st.markdown(
        "**Emission factor source:** "
        "[US EPA — Emission Factors for Greenhouse "
        "Gas Inventories 2025, Table 2]"
        "(https://www.epa.gov/system/files/documents/"
        "2025-01/ghg-emission-factors-hub-2025.pdf)"
    )

    st.info(
        "The extended analyses use precomputed synthetic "
        "experiments independently of the active dashboard "
        "scenario. Solver results are subject to search "
        "budgets. Environmental projections represent "
        "estimated direct diesel combustion CO2 from "
        "morning pickup operations only."
    )

    st.subheader("Routing Methodology")

    st.markdown(
        """
        1. Collect a directed road network using OSMnx.
        2. Generate synthetic residential student locations or validate uploaded coordinates.
        3. Assign eligible road-network pickup points.
        4. Compute directed shortest-distance matrices.
        5. Construct a nearest-neighbour baseline.
        6. Generate geographically clustered initial routes.
        7. Improve routes using Google OR-Tools.
        8. Validate coverage, capacity and ride-time constraints.
        9. Calculate estimated fuel and student journey metrics.
        """
    )

    st.subheader("Operational Constraints")

    config = state["config"]

    st.write(
        "School:", config["school"]["name"]
    )

    st.write(
        "Target arrival:",
        config["school"]["target_arrival_time"],
    )

    st.write(
        "Modelled bell time:",
        config["school"]["bell_time"],
    )

    st.write(
        "Maximum ride time:",
        state["students"][
            "max_ride_time_minutes"
        ].max(),
        "minutes",
    )

    st.write(
        "Available buses:",
        len(state["fleet"]),
    )

    st.write(
        "Total available capacity:",
        sum(
            bus.capacity
            for bus in state["fleet"]
        ),
    )

    st.subheader("Limitations")

    st.markdown(
        """
        - Student locations are synthetic or user-uploaded; uploaded coordinates are not independently verified home addresses.
        - The depot is not a verified operating facility.
        - The school access node is modelled.
        - School hours are modelling assumptions.
        - Actual bus access and stopping safety require field validation.
        - Travel times use estimated road speeds, not live traffic.
        - Fuel consumption rates are illustrative.
        - A globally optimal solution is not guaranteed.
        - Failure to find a feasible solution is not proof of infeasibility.
        - Morning pickup only; afternoon transport is excluded.
        """
    )

    st.subheader("Scaling to Multiple Schools")

    st.write(
        "A production system could extend the "
        "single-school model to multiple schools, "
        "shared depots, staggered school schedules "
        "and reusable vehicle assignments. "
        "A multi-depot vehicle routing and scheduling "
        "model would coordinate fleet resources "
        "across schools while preserving student "
        "ride-time and arrival constraints."
    )

    st.subheader("References")

    st.markdown(
        """
        - [Mowasalat (Karwa)](https://www.mowasalat.com/)
        - [Doha College](https://www.dohacollege.com/)
        - [OpenStreetMap](https://www.openstreetmap.org/)
        - [OSMnx Documentation](https://osmnx.readthedocs.io/)
        - [Google OR-Tools](https://developers.google.com/optimization/routing/)
        - [Alternative Fuels Data Center](https://afdc.energy.gov/data/10310)
        """
    )

    with st.expander(
        "Active Scenario Configuration"
    ):

        st.json(config)


def main():

    config = get_config()

    if "active_scenario" not in st.session_state:

        with st.spinner(
            "Initialising school transport scenario..."
        ):

            st.session_state["active_scenario"] = (
                load_default_scenario(config)
            )

    if "map_cache" not in st.session_state:

        st.session_state["map_cache"] = {}

    state = st.session_state[
        "active_scenario"
    ]

    analyses = get_analyses(state)

    with st.sidebar:

        st.markdown("# KARWA")

        st.markdown(
            "### School Transport Intelligence"
        )

        st.caption(
            "Technical Affairs & Innovation"
        )

        st.divider()

        page = st.radio(
            "Navigation",
            [
                "Executive Overview",
                "Scenario Builder",
                "Route Optimisation",
                "Student Experience",
                "Fleet & Cost Analysis",
                "Fleet Strategy & Trade-offs",
                "Pickup Strategy & Accessibility",
                "Reliability & Disruption Analysis",
                "Integrated Fleet & Pickup Optimisation",
                "Sustainability & CO2 Analysis",
                "Data Sources & Methodology",
            ],
            label_visibility="collapsed",
        )

        st.divider()

        st.markdown("### Active Scenario")

        st.write(
            f"Students: {len(state['students'])}"
        )

        st.write(
            f"Buses: {len(state['fleet'])}"
        )

        st.write(
            "School: Doha College"
        )

        st.write(
            "Location: Al Wajba, Qatar"
        )

        st.divider()

      

    st.title(
        "School Bus Route Optimisation"
    )

    st.caption(
        "Mowasalat (Karwa) | "
        "Technical Affairs & Innovation | "
        "Doha, Qatar"
    )

    if page == "Executive Overview":

        render_overview(
            state,
            analyses,
        )

    elif page == "Scenario Builder":

        render_scenario_builder(state)

    elif page == "Route Optimisation":

        render_route_optimisation(
            state,
            analyses,
        )

    elif page == "Student Experience":

        render_student_experience(
            state,
            analyses,
        )

    elif page == "Fleet & Cost Analysis":

        render_fleet_cost(
            state,
            analyses,
        )

    elif page == "Fleet Strategy & Trade-offs":

        render_fleet_strategy(state, banner=banner)

    elif page == "Data Sources & Methodology":

        render_methodology(state)
        
    elif page == "Pickup Strategy & Accessibility":

        render_shared_pickup_strategy(state, banner=banner)

    elif page == "Reliability & Disruption Analysis":

        render_reliability_analysis(banner=banner)

    elif page == "Integrated Fleet & Pickup Optimisation":

        render_integrated_optimisation(banner=banner)

    elif page == "Sustainability & CO2 Analysis":

        render_sustainability(banner=banner)

    st.divider()

    st.caption(
        "School Transport Intelligence | "
        "Real road network · Configurable demand · "
        "Explainable route optimisation"
    )


if __name__ == "__main__":

    main()
