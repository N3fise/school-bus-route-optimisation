# School Bus Route Optimisation

### School Transportation Intelligence & Decision Support

**Technical Affairs & Innovation — Mowasalat (Karwa)**

![Python](https://img.shields.io/badge/Python-3.12.3-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red)
![OR-Tools](https://img.shields.io/badge/Optimisation-OR--Tools-green)
![Tests](https://img.shields.io/badge/Tests-117%20Passed-brightgreen)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

## 1. Project Overview

This project is an interactive school transportation decision-support application developed as an independent technical assessment for the Technical Affairs & Innovation team at Mowasalat (Karwa).

The application combines real-world geospatial data, vehicle routing optimisation, operational analytics, fleet comparison, and student accessibility considerations to support efficient school transportation planning in Doha, Qatar.

The primary objective is to minimise total school bus travel distance while satisfying operational constraints related to vehicle capacity, student ride times, school arrival deadlines, and service coverage.

The project goes beyond conventional route optimisation by incorporating mixed-fleet strategies, operational trade-off analysis, and consent-based shared pickup planning.

## 2. Executive Summary

The default scenario models morning school transportation for 80 synthetic students travelling to Doha College — Al Wajba Campus.

### Default Scenario Results

| Performance Indicator | Baseline | Optimised |
|---|---:|---:|
| Students served | 80 | 80 |
| Total route distance | 91.67 km | 83.73 km |
| Mean student ride time | 37.04 min | 23.86 min |
| Maximum student ride time | 86.52 min | 43.33 min |
| Ride-time violations | 26 | 0 |
| Service coverage | 100% | 100% |

### Key Operational Outcomes

- 8.66% reduction in total route distance.
- 35.58% reduction in average student ride time.
- Complete student service coverage.
- Elimination of ride-time violations in the optimised default scenario.
- Estimated daily morning fuel consumption of 23.44 litres.
- Estimated daily morning fuel cost of QAR 48.06.
- Projected annual morning fuel savings of approximately QAR 820.55 over 180 school days.

These results represent a modelled demonstration scenario rather than actual Mowasalat operational performance.

### V2 — Extended Decision Support

The second development phase introduces three additional analytical capabilities:

- **Operational Reliability:** Nine disruption scenarios and 18 strategy evaluations compare existing routes with recovery optimisation under fleet failures, traffic delays and demand growth.
- **Integrated Optimisation:** Twelve fleet and pickup combinations are evaluated using operational constraints and Pareto-based trade-off analysis. Three validated combinations were obtained.
- **Sustainability Analysis:** Estimated diesel-related CO2 emissions, per-student emissions and configurable annual environmental projections.

The Shared Pickup strategy reduced pickup stops from 80 to 74 and estimated fuel consumption by 1.87% relative to the integrated Individual Pickup reference. Under an illustrative 180-day morning pickup schedule, the estimated annual CO2 saving is 213.45 kg.

All experiments use synthetic student demand and modelled operational assumptions. Results are precomputed, and unsuccessful solver searches are not presented as proof of mathematical infeasibility.

## 3. Application Features

The application consists of eleven interactive dashboard pages.

| Dashboard Page | Purpose |
|---|---|
| Executive Overview | Operational KPIs and baseline comparison |
| Scenario Builder | Dynamic scenario configuration and student CSV upload |
| Route Optimisation | Route visualisation, optimisation results and downloads |
| Student Experience | Ride-time distribution, accessibility and service compliance |
| Fleet & Cost Analysis | Fuel consumption, cost estimation and annual projections |
| Fleet Strategy & Trade-offs | Mixed-fleet comparison and decision-support analysis |
| Pickup Strategy & Accessibility | Individual, shared and hybrid pickup planning |
| Reliability & Disruption Analysis | Operational stress testing and recovery planning |
| Integrated Fleet & Pickup Optimisation | Joint fleet and pickup strategy comparison |
| Sustainability & CO2 Analysis | Estimated emissions and annual environmental savings |
| Data Sources & Methodology | Data provenance, assumptions and technical methodology |

### Core Features

- Real OpenStreetMap road network.
- Real school location in Doha.
- Geographically realistic synthetic student locations.
- Dynamic student population and fleet configuration.
- Capacity-constrained vehicle routing.
- Maximum student ride-time constraints.
- School arrival-time constraints.
- Nearest-neighbour baseline comparison.
- Interactive road-network-based route maps.
- Estimated fuel consumption and fuel costs in QAR.
- Student-level journey analysis.
- Downloadable CSV, JSON and HTML outputs.
- Responsive dashboard interface.

### Advanced Features

- Student location CSV upload.
- Mixed vehicle fleet comparison.
- Cost versus student ride-time trade-off analysis.
- Pareto-based operational comparison.
- Adjustable decision-making priorities.
- Individual, shared and hybrid pickup strategies.
- Student-level shared pickup consent management.
- Walking-distance estimation using a real pedestrian network.
- Configurable shared pickup group sizes.
- Multi-school scalability methodology.

### Application Preview

#### Executive Overview

![Executive Overview](screenshots/02_executive_overview/executive_overview_01.png)

#### Route Optimisation

![Optimised School Bus Routes](screenshots/04_route_optimisation/optimised_route_map.png)

#### Student Experience

![Student Experience](screenshots/05_student_experience/student_experience_01.png)

### Dashboard Screenshot Gallery

Additional screenshots are organised by application module.

| Module | Screenshots |
|---|---|
| Geospatial Validation | [View screenshots](screenshots/01_geospatial_validation/) |
| Executive Overview | [View screenshots](screenshots/02_executive_overview/) |
| Scenario Builder | [View screenshots](screenshots/03_scenario_builder/) |
| Route Optimisation | [View screenshots](screenshots/04_route_optimisation/) |
| Student Experience | [View screenshots](screenshots/05_student_experience/) |
| Fleet & Cost Analysis | [View screenshots](screenshots/06_fleet_cost_analysis/) |
| Fleet Strategy & Trade-offs | [View screenshots](screenshots/07_fleet_strategy/) |
| Pickup Strategy & Accessibility | [View screenshots](screenshots/08_pickup_strategy/) |
| Data Sources & Methodology | [View screenshots](screenshots/09_data_methodology/) |
| Reliability & Disruption Analysis | [View screenshots](screenshots/10_reliability_analysis/) |
| Integrated Fleet & Pickup Optimisation | [View screenshots](screenshots/11_integrated_optimisation/) |
| Sustainability & CO2 Analysis | [View screenshots](screenshots/12_sustainability/) |

### Supporting Documentation

- [Technical Write-up (PDF)](docs/School_Bus_Route_Optimisation_Technical_Writeup_Final.pdf)
- [Automated Test Results — 117 Tests Passed](docs/test_results.txt)

## 4. Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.12.3 | Core application development |
| Streamlit | Interactive web application |
| Google OR-Tools | Vehicle routing optimisation |
| OSMnx | Road and pedestrian network processing |
| NetworkX | Graph analysis and shortest-path calculations |
| GeoPandas | Geospatial data processing |
| Shapely | Spatial geometry operations |
| PyProj | Coordinate reference system transformations |
| SciPy | Spatial assignment and numerical optimisation |
| Scikit-learn | Geographical clustering |
| Pandas and NumPy | Data processing and numerical analysis |
| Folium | Interactive geospatial visualisation |
| Plotly | Operational analytics and interactive charts |

## 5. System Architecture

The application follows a modular architecture separating data collection, routing infrastructure, optimisation, analytics, and presentation.

```mermaid
flowchart TD
    A[OpenStreetMap Data] --> B[Geospatial Processing]
    B --> C[Validated Pickup Locations]
    B --> D[Road and Pedestrian Networks]
    C --> E[Synthetic Students or CSV Upload]
    E --> F[Scenario Builder]
    D --> G[Distance and Travel Time Matrices]
    F --> H[Routing Engine]
    G --> H
    H --> I[Nearest Neighbour Baseline]
    H --> J[OR-Tools Optimisation]
    I --> K[Operational Analytics]
    J --> K
    F --> L[Pickup Strategy Analysis]
    D --> L
    L --> H
    K --> M[Streamlit Dashboard]
    K --> N[Interactive Maps and Exports]
```

Precomputed road networks, pedestrian networks, routing matrices and default scenario solutions are included to reduce initial setup time and avoid unnecessary repeated data collection.

## 6. Data Sources and Geospatial Methodology

### Selected School

- School: Doha College — Al Wajba Campus
- City: Doha
- Country: Qatar
- OpenStreetMap feature ID: 1115121414
- Modelled school coordinates: 25.3027993, 51.4041485

The school is a real geographical location. Its use in this project does not imply an existing transportation contract or operational relationship with Mowasalat.

### Geospatial Dataset

| Dataset Component | Quantity |
|---|---:|
| Road network nodes | 19,403 |
| Road network edges | 42,732 |
| Pedestrian network nodes | 16,655 |
| Pedestrian network edges | 46,752 |
| Validated candidate home locations | 1,841 |
| Validated pickup locations | 304 |
| Master routing locations | 306 |

The road network was obtained from OpenStreetMap using OSMnx within an approximately eight-kilometre radius around the selected school.

Residential buildings and residential land-use areas were processed to identify geographically realistic candidate student home locations.

Candidate locations were screened using spatial criteria, including school catchment boundaries, water-area exclusions and proximity to eligible residential pickup roads.

### Data Classification

| Data Component | Classification |
|---|---|
| School geographical location | Real |
| Road network | Real OpenStreetMap data |
| Pedestrian network | Real OpenStreetMap data |
| Residential geographical features | Real OpenStreetMap data |
| Student identities and assignments | Synthetic |
| Bus depot | Modelled |
| Fleet composition | Assumed |
| School operating schedule | Assumed |
| Vehicle fuel consumption | Estimated |
| Uploaded student coordinates | User-provided |

No actual student records or confidential Mowasalat operational datasets are included.

## 6.1. Algorithmic Architecture

The application combines graph-based routing, spatial indexing, geographical clustering and combinatorial optimisation to provide an efficient and geographically realistic transportation planning system.

| Algorithm / Technique | Purpose |
|---|---|
| Directed Multigraph | Represents real road connectivity and directionality using OSMnx and NetworkX. |
| KD-Tree | Efficiently matches student homes to eligible pickup locations. |
| Single-Source Dijkstra | Calculates shortest-path distances along the actual road network rather than straight-line distances. |
| Distance and Travel-Time Matrices | Precomputes routing costs using 306 × 306 matrices to reduce repeated calculations. |
| K-Means Clustering | Creates geographically coherent student groups during initial route construction. |
| Linear Sum Assignment | Supports capacity-aware student allocation and unique pickup location matching. |
| Nearest Neighbour | Provides a transparent baseline for performance comparison. |
| Capacitated Vehicle Routing (CVRP) | Optimises vehicle routes under capacity, ride-time and school arrival constraints using Google OR-Tools. |
| Parallel Cheapest Insertion | Provides an initial route construction strategy. |
| Guided Local Search | Iteratively explores and improves routing solutions. |
| Warm Start | Starts optimisation from an existing feasible route assignment when available. |
| Bounded Dijkstra Search | Estimates pedestrian-network distances for consent-based shared pickup planning. |
| Matrix Caching | Reuses precomputed routing data to improve computational efficiency. |

### Engineering Rationale

The road network is represented as a directed graph containing 19,403 nodes and 42,732 edges. Dijkstra's algorithm calculates shortest road-network distances, while estimated travel times are derived from the corresponding road segments.

Spatial indexing and precomputed matrices reduce repeated geographical computations. Geographical clustering and linear assignment support initial route construction, while OR-Tools optimises vehicle allocation and pickup sequences under operational constraints.

A separate pedestrian network supports shared pickup planning based on student consent, walking-distance limits and group capacity.

### Key Implementation Files

| Source File | Responsibility |
|---|---|
| `src/data_collection/validate_pickup_locations.py` | Spatial indexing and pickup validation |
| `src/routing/shortest_path.py` | Dijkstra shortest-path computation |
| `src/routing/distance_matrix.py` | Distance matrix construction |
| `src/routing/travel_time_matrix.py` | Travel-time estimation |
| `src/routing/matrix_cache.py` | Routing matrix reuse |
| `src/optimisation/initial_solution.py` | Clustering and initial assignment |
| `src/optimisation/basic_baseline.py` | Nearest-neighbour baseline |
| `src/optimisation/ortools_solver.py` | Constrained route optimisation |
| `src/data_generation/upload_students.py` | Uploaded student location assignment |
| `src/data_generation/shared_pickup.py` | Pedestrian-based shared pickup grouping |
| `src/optimisation/shared_solver.py` | Shared pickup route optimisation |

The detailed optimisation constraints, modelling assumptions and limitations are described in the following sections.


## 7. Optimisation Methodology

### Problem Formulation

The transportation problem is modelled as a capacitated vehicle routing problem with student ride-time and school arrival constraints.

The optimisation objective is to minimise the total distance travelled by the active school bus fleet.

### Operational Constraints

- Every student must be assigned to a route in a feasible solution.
- Vehicle capacity must not be exceeded.
- Each used vehicle starts at the modelled depot.
- Each used vehicle completes its morning route at the school.
- Student ride times must remain within the configured maximum.
- Vehicles must arrive before the school bell.
- Shared pickup assignments require student consent.
- Shared pickup walking distances must remain within the configured limit.

### Default Scenario Configuration

| Parameter | Default Value |
|---|---:|
| Number of students | 80 |
| Available buses | 4 |
| Bus capacity | 30 students |
| Maximum student ride time | 45 minutes |
| Boarding time | 30 seconds per student |
| School bell time | 07:00 |
| Target school arrival | 06:50 |
| School catchment radius | 5 km |
| Random seed | 42 |
| Optimisation search time | 30 seconds |

### Baseline Algorithm

A basic nearest-neighbour routing heuristic is used as the reference solution.

The baseline provides a transparent comparison against a conventional distance-oriented routing approach. It respects vehicle capacity but may violate student ride-time constraints.

Consequently, the baseline is a performance reference rather than an operationally compliant transportation plan.

### Optimisation Algorithm

The primary optimisation engine uses Google OR-Tools.

The implementation incorporates:

- Capacitated vehicle routing.
- Directed distance and travel-time matrices.
- Geographical clustering for initial solution construction.
- Local route improvement.
- Warm-start optimisation.
- Parallel Cheapest Insertion.
- Guided Local Search.

Initial solutions are constructed to improve the likelihood of finding feasible routes within the configured computational budget.

Because the solver operates under a finite search-time limit, the returned solution is not guaranteed to be globally optimal.

A scenario for which no feasible solution is found within the search budget is not necessarily mathematically infeasible.

## 8. Fuel and Cost Estimation

The application estimates fuel consumption using route distance and vehicle-specific fuel consumption assumptions.

```text
Estimated Fuel (L) =
    Route Distance (km) × Fuel Consumption (L/100 km) / 100

Estimated Fuel Cost (QAR) =
    Estimated Fuel (L) × Diesel Price (QAR/L)

Annual Morning Fuel Cost =
    Daily Morning Fuel Cost × Number of School Days
```

### Vehicle Assumptions

| Vehicle Type | Capacity | Estimated Consumption |
|---|---:|---:|
| Small School Bus | 20 | 20 L/100 km |
| Medium School Bus | 30 | 28 L/100 km |
| Large School Bus | 40 | 36 L/100 km |
| Extra-Large School Bus | 50 | 40 L/100 km |

The default diesel price is QAR 2.05 per litre and can be adjusted through the application.

Vehicle consumption values are modelling assumptions and do not represent verified Mowasalat vehicle specifications.

The estimated fuel cost does not include separate idling, air-conditioning, maintenance, insurance, driver salaries, depreciation or vehicle acquisition costs.

The annual projections represent morning pickup operations only.

## 9. Mixed-Fleet Strategy and Operational Trade-offs

The application evaluates alternative fleet compositions using different vehicle capacities and estimated fuel consumption rates.

Supported comparisons include:

- Standard medium-bus fleet.
- Small-bus fleet.
- Large-bus fleet.
- Extra-large-bus fleet.
- Mixed-capacity fleet.
- Custom fleet configuration.

The analysis evaluates:

- Total distance.
- Estimated fuel consumption.
- Estimated fuel cost.
- Number of vehicles used.
- Student ride times.
- Fleet occupancy.
- Service coverage.
- Operational feasibility.

A Pareto-based comparison helps identify non-dominated alternatives across estimated cost and student ride-time objectives.

Users can adjust decision-making priorities and include an illustrative additional cost per active bus.

These decision-support weights rank evaluated alternatives rather than rerunning the underlying routing objective as a multi-objective optimisation problem.

The analysis demonstrates that the shortest route, lowest fuel cost and best student experience may correspond to different fleet configurations.

## 10. Pickup Strategy and Accessibility

School transportation planning involves balancing operational efficiency with accessibility and individual student preferences.

The application supports three pickup strategies.

### Individual Pickup

Each student is assigned a separate validated pickup location near their modelled home.

Shared pickup is disabled by default.

### Shared Pickup

Eligible and consenting students may be grouped at common pickup locations.

For synthetic scenarios, full consent can be simulated for comparative analysis.

Uploaded student consent is not automatically overridden.

### Hybrid Pickup

Individual and shared pickup assignments are combined according to student-level preferences and geographical feasibility.

Students who do not consent remain individually assigned.

### Accessibility Constraints

- Configurable maximum walking distance.
- Configurable maximum students per shared stop.
- Student-level consent preservation.
- Pedestrian-network-based walking-distance estimation.
- Individual pickup fallback when grouping is not suitable.
- Preservation of student demand and boarding-time accounting.

The pedestrian network is used to estimate walking distances rather than relying solely on straight-line distances.

Short connectors between locations and the pedestrian network are estimated geometrically.

Walking-distance compliance does not constitute a verified pedestrian safety assessment.

Shared pickup does not necessarily produce lower costs in every scenario. The application reports the actual modelled comparison rather than assuming that fewer stops always lead to better operational performance.

## 11. Student CSV Upload

Users can upload student locations through the Scenario Builder.

Required columns:

```csv
student_id,latitude,longitude
```

An optional consent column is supported:

```csv
student_id,latitude,longitude,shared_pickup_allowed
STUDENT-001,25.3000,51.4100,true
STUDENT-002,25.3010,51.4110,false
```

The coordinates above are illustrative formatting examples. Use the included validated template for a working upload demonstration.

The application validates:

- Required columns.
- Student count.
- Unique student identifiers.
- Coordinate validity.
- School catchment boundaries.
- Availability of validated pickup locations.
- Maximum home-to-pickup distance.
- Shared pickup consent values.

Supported consent values include true/false, yes/no and 1/0.

Missing consent defaults to false.

A working CSV template is available at:

```text
data/templates/student_locations_template.csv
```

Uploaded locations must fall within the supported geographical area and satisfy the current pickup assignment requirements.

## 12. Interactive Maps and Exports

The application visualises school bus routes using actual road-network geometries rather than straight lines connecting pickup locations.

Map features include:

- Colour-coded bus routes.
- School and depot markers.
- Student pickup locations.
- Optional student home markers.
- Shared pickup markers.
- Pedestrian walking paths.
- Route and student information popups.

Interactive HTML maps can be downloaded for independent viewing.

Standalone map exports use embedded road-network geometry to avoid dependence on external raster map tiles. Internet access may still be required to load JavaScript and CSS libraries.

Additional exports include student datasets, route details, journey information, fleet comparisons and pickup strategy comparisons.

## 13. Installation and Usage

### Prerequisites

- Python 3.12.3 recommended.
- Git.
- Internet access for initial dependency installation and online map resources.

### Clone the Repository

```bash
git clone https://github.com/N3fise/school-bus-route-optimisation.git
cd school-bus-route-optimisation
```

### Create a Virtual Environment

```bash
python -m venv venv
```

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Linux or macOS:

```bash
source venv/bin/activate
```

### Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### Run the Application

```bash
streamlit run app.py
```

Open the local application URL displayed in the terminal, typically:

```text
http://localhost:8501
```

The application includes a preconfigured default scenario. Users can modify the student population, fleet composition and operational constraints through the dashboard.

## 14. Project Structure

```text
school-bus-route-optimisation/
├── .streamlit/
├── assets/
│   └── style.css
├── components/
│   ├── route_map.py
│   ├── fleet_strategy.py
│   ├── shared_pickup_map.py
│   ├── shared_pickup_strategy.py
│   ├── reliability_analysis.py
│   ├── integrated_optimisation.py
│   └── sustainability.py
├── config/
│   └── scenario.json
├── data/
│   ├── raw/
│   ├── processed/
│   ├── synthetic/
│   ├── sources/
│   ├── templates/
│   └── results/
├── docs/
│   └── test_results.txt
├── screenshots/
├── scripts/
├── src/
│   ├── analytics/
│   ├── data_collection/
│   ├── data_generation/
│   ├── optimisation/
│   ├── routing/
│   └── utils/
├── tests/
│   ├── test_routing_engine.py
│   ├── test_shared_pickup.py
│   └── test_student_upload.py
├── app.py
├── requirements.txt
├── .gitignore
└── README.md
```

## 15. Testing and Validation

The project includes automated tests covering routing infrastructure, student data integrity, accessibility constraints and CSV upload behaviour.

### Final Automated Test Results

| Test Module | Passed | Failed |
|---|---:|---:|
| Routing Engine | 62 | 0 |
| Shared Pickup | 25 | 0 |
| Student CSV Upload | 30 | 0 |
| **Total** | **117** | **0** |

**Automated test success rate: 100%.**

### V2 Validation

The existing 117 automated regression tests were rerun successfully after the V2 integration.

Additional smoke tests validated scenario completeness, strategy comparisons, Pareto eligibility, emission calculations, annual projection scaling and chart serialization across all three new dashboard components.

The final development environment also passed Python compilation and dependency consistency checks.

Run the automated test suite using:

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

The recorded test output is available in:

```text
docs/test_results.txt
```

## 16. Multi-School Scalability

Although the current implementation focuses on a single school, the modular architecture provides a foundation for future multi-school transportation planning.

A larger implementation could incorporate:

- Multiple school destinations.
- Shared vehicle depots.
- Staggered school starting times.
- Vehicle reuse across consecutive trips.
- Multi-depot vehicle routing.
- School-specific service constraints.
- Regional demand clustering.
- Reusable geospatial routing matrices.

Scaling to a city-wide transportation network would require additional operational data, computational benchmarking and more advanced fleet scheduling methods.

## 17. Assumptions and Limitations

This application is a technical demonstration and decision-support prototype rather than a production-ready transportation management system.

Important limitations include:

- Student locations and identities are synthetic unless supplied by the user.
- The depot location is modelled rather than an actual verified facility.
- School operating hours and vehicle specifications are assumed.
- The selected school routing node is not a verified school bus entrance.
- Travel-time estimates do not incorporate live traffic conditions.
- OpenStreetMap completeness and accuracy may vary.
- Pickup locations have not undergone physical safety inspections.
- Walking-distance compliance does not guarantee pedestrian safety.
- Fuel consumption is estimated using simplified distance-based calculations.
- Full operational costs are not included.
- Solver results depend on the available computational search budget.
- The current implementation focuses on morning school pickup operations.
- The supported student population is limited to 10–200 students per scenario.
- Uploaded student locations must satisfy the existing geographical and pickup assignment constraints.

Real-world deployment would require operational data integration, privacy safeguards, field validation and collaboration with transportation specialists.

## 18. Future Enhancements and Innovation Roadmap

Within the limited development timeframe, I prioritised delivering a functional, reliable and interactive decision-support system that addresses the core requirements while incorporating additional capabilities such as mixed-fleet optimisation, operational trade-off analysis and consent-based shared pickup strategies.

With additional development time and access to operational data, I would explore the following enhancements.

### Traffic-Aware Routing

Integrate real-time and historical traffic data to improve travel-time estimation and adapt route planning to changing road conditions.

### Multi-School Fleet Optimisation

Coordinate shared fleets across multiple schools with different schedules, destinations and operational requirements.


### AI-Based Demand Forecasting

Use historical transportation and enrolment data to anticipate future demand, improve fleet allocation and support long-term capacity planning.

### Pickup Safety Scoring

Develop a location assessment framework incorporating pedestrian infrastructure, road characteristics, crossing availability, traffic conditions and accessibility requirements.

## 19. References and Attribution

- Mowasalat (Karwa): https://www.mowasalat.com/
- Doha College: https://www.dohacollege.com/
- OpenStreetMap: https://www.openstreetmap.org/
- OpenStreetMap copyright and licensing: https://www.openstreetmap.org/copyright
- OSMnx documentation: https://osmnx.readthedocs.io/
- Google OR-Tools: https://developers.google.com/optimization/routing/
- NetworkX: https://networkx.org/
- Streamlit: https://streamlit.io/
- Alternative Fuels Data Center: https://afdc.energy.gov/
- Qatar News Agency: https://qna.org.qa/
- US EPA (2025), Emission Factors for Greenhouse Gas Inventories, Table 2: https://www.epa.gov/system/files/documents/2025-01/ghg-emission-factors-hub-2025.pdf

Geospatial data © OpenStreetMap contributors, available under the Open Database License (ODbL).

Additional geospatial source documentation is included in the data sources directory.

## 20. Disclaimer

This project was independently developed for a technical assessment associated with the Technical Affairs & Innovation team at Mowasalat (Karwa).

It is not an official Mowasalat product, does not represent an operationally deployed transportation system and does not use confidential company data.

All modelled operational results are intended for technical demonstration and decision-support evaluation.

---

**School Bus Route Optimisation**

Real Geospatial Data · Intelligent Routing · Operational Analytics · Student Accessibility · Innovation