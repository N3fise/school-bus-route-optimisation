# Routing Engine Methodology

## 1. Purpose

The routing engine provides road-network-based distances,
estimated travel times and route geometries for the School
Bus Route Optimisation project.

It supports baseline routing, vehicle route optimisation,
student journey analysis and interactive route visualisation.

## 2. Road Network

The road network was collected from OpenStreetMap using OSMnx.

- Location: Doha, Qatar
- School: Doha College - Al Wajba Campus
- Network type: Drive
- Graph type: Directed MultiDiGraph
- Road nodes: 19,403
- Directed road edges: 42,732
- Strongly connected: Yes

The directed graph preserves directional road accessibility
and asymmetric travel distances.

## 3. Routing Locations

The master routing dataset contains:

- 1 modelled school access point
- 1 synthetic depot
- 304 validated pickup locations
- 306 total routing locations

The default scenario contains 80 synthetic students,
resulting in 82 routing locations.

The supported synthetic student range is 10 to 200.

## 4. Shortest Path Algorithm

Dijkstra's algorithm is used to calculate shortest-distance
paths over the directed road network.

The edge weight is road length in metres.

Travel time is calculated along the selected
shortest-distance path using modelled road speeds.

The shortest-distance path is not necessarily
the fastest possible path.

## 5. Distance Matrix

A master distance matrix is precomputed using
single-source Dijkstra calculations.

- Dimensions: 306 x 306
- Total entries: 93,636
- Directed location pairs: 93,330
- Unit: metres
- Data type: float64
- Generation time: 22.866 seconds

Approximately 94.93% of unordered location pairs
have asymmetric road distances.

The matrix is not forced to be symmetric.

## 6. Travel Time Matrix

The travel time matrix uses the same shortest-distance
paths as the distance matrix.

- Dimensions: 306 x 306
- Unit: seconds
- Data type: float64
- Generation time: 62.048 seconds
- Distance mismatches: 0
- Modelled edge speed range: 15-80 km/h

Pickup service time is excluded from the matrix
and added separately during route evaluation.

Live traffic is not included.

## 7. Route Geometry

Route geometries are reconstructed from the selected
directed road edges.

OpenStreetMap edge geometries are used where available.

For edges without explicit geometry, the corresponding
road-node endpoints are used.

Multi-stop routes concatenate consecutive road-network
paths from the depot through student pickup locations
to the school.

The demonstration route was visually inspected using
an interactive OpenStreetMap-based map.

## 8. Matrix Caching

Master matrices are stored in compressed NPZ files.

An in-memory LRU cache avoids repeated matrix loading
and repeated shortest-path calculations.

Source signatures and fingerprints are used to detect
changes and verify matrix compatibility.

Scenario matrices are extracted using the selected
student pickup locations.

Measured performance:

- Cold cache load: 122.7 milliseconds
- Average warm cache load: 0.4348 milliseconds
- Average scenario extraction: 12.0429 milliseconds
- Maximum scenario extraction: 16.0341 milliseconds
- Master matrix memory: 1,463.06 KiB

Performance measurements are hardware-dependent.

Optimisation runtime is not included.

## 9. Validation

Routing-stage validation results:

| Component | Passed | Total |
|---|---:|---:|
| Routing data integration | 12 | 12 |
| Shortest path engine | 107 | 107 |
| Distance matrix | 49 | 49 |
| Travel time matrix | 60 | 60 |
| Route geometry | 124 | 124 |
| Matrix cache | 111 | 111 |
| Automated regression tests | 62 | 62 |
| Total | 525 | 525 |

The automated regression suite completed in 6.769 seconds.

Validation includes independent NetworkX distance
comparisons, matrix consistency, directional asymmetry,
reproducibility, cache isolation and invalid input handling.

Run the automated tests using:

    python -m unittest tests.test_routing_engine -v

## 10. Limitations

- Road network data may be incomplete or outdated.
- Modelled road speeds do not represent live traffic.
- The road graph is not a fully verified bus-specific network.
- Physical pickup safety has not been independently verified.
- The school access node is modelled.
- The depot is synthetic.
- Student locations are synthetic.
- New locations outside the master matrix may require
  additional routing calculations.
- The cache is local to the Python process.
- Route capacity and maximum student ride-time feasibility
  have not yet been evaluated.
- Route optimisation has not yet been completed.

## 11. Implementation Files

- src/routing/routing_data.py
- src/routing/shortest_path.py
- src/routing/distance_matrix.py
- src/routing/travel_time_matrix.py
- src/routing/route_geometry.py
- src/routing/matrix_cache.py
- src/routing/finalize_routing.py
- tests/test_routing_engine.py

## 12. Data Attribution

Road network and geographic data:
OpenStreetMap contributors.

https://www.openstreetmap.org/copyright

Routing libraries:
OSMnx and NetworkX.