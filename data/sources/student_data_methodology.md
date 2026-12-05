# Synthetic Student Data — Methodology

## 1. Purpose

The synthetic student dataset supports school bus route optimisation for Doha College – Al Wajba Campus, Qatar.

No actual student records, personal information or private school transportation data are used.

## 2. Data Sources

Student home locations are generated from validated residential building candidates derived from OpenStreetMap.

The underlying geospatial dataset contains:

- 1,841 validated residential home candidates.
- 304 unique eligible pickup nodes.
- A directed road network containing 19,403 nodes and 42,732 edges.

Source: https://www.openstreetmap.org/

Licence: Open Database Licence (ODbL).

## 3. Student Generation Method

The generation process uses reproducible random sampling.

1. Load validated residential home candidates.
2. Select unique pickup nodes without replacement.
3. Randomly select one associated residential candidate for each selected pickup node.
4. Assign a unique synthetic student identifier.
5. Attach operational parameters and routing location identifiers.
6. Validate the generated dataset.

The default random seed is 42.

The sampling method is not population-weighted and does not represent actual student enrolment or residential demographics.

## 4. Scenario Parameters

| Parameter | Value |
|---|---|
| Default student count | 80 |
| Minimum student count | 10 |
| Maximum student count | 200 |
| Default random seed | 42 |
| Student demand | 1 seat |
| Catchment radius | 5 km |
| Maximum home-to-pickup distance | 150 m |
| Pickup service duration | 30 seconds |
| Maximum student ride time | 45 minutes |
| School bell time | 07:00 |
| Target arrival time | 06:50 |
| Shared pickup | Disabled |

Operational parameters are modelling assumptions rather than verified school policies.

## 5. Default Scenario Results

Scenario ID: SCENARIO-080-SEED-42

| Metric | Result |
|---|---:|
| Synthetic students | 80 |
| Unique home candidates | 80 |
| Unique pickup nodes | 80 |
| Dataset columns | 16 |
| Missing values | 0 |
| Average home-to-pickup distance | 56.96 m |
| Maximum home-to-pickup distance | 136.38 m |
| Average home-to-school distance | 3.436 km |
| Maximum home-to-school distance | 4.996 km |

## 6. Validation and Testing

The student dataset passed all 45 automated validation checks.

Eight valid scenarios covering student counts from 10 to 200 and multiple random seeds were tested.

All 108 scenario checks passed, including reproducibility, invalid input handling and pickup location consistency.

Together with the 33 geospatial validation checks, the project has completed 186 successful automated data and scenario checks.

## 7. Visualisation

An interactive Folium map displays:

- School campus and modelled school access node.
- Synthetic depot.
- Student home locations.
- Individual pickup points.
- Home-to-pickup connections.
- Student catchment boundary.
- Student information popups.
- Scenario statistics and interactive map layers.

## 8. Limitations

- All student records are synthetic.
- Residential candidates do not represent actual student addresses.
- Pickup nodes are modelled locations, not verified bus stops.
- Home-to-pickup distances are projected Euclidean distances, not pedestrian network distances.
- Physical pickup safety has not been verified.
- The school bus entrance and depot are modelled locations.
- Actual route distances, student ride times and operational feasibility will be evaluated during subsequent routing and optimisation stages.

## 9. Implementation

Student generation: `src/data_generation/generate_students.py`

Student validation: `src/data_generation/validate_students.py`

Scenario testing: `src/data_generation/test_student_scenarios.py`

Student visualisation: `src/data_generation/visualize_students.py`

Data generation date: 2026-12-04.