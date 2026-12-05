# Geospatial Data Sources and Methodology

## 1. Project Scope

- Project: School Bus Route Optimisation
- Organisation: Mowasalat (Karwa)
- Location: Doha, Qatar
- Operation: Morning school bus pickup
- Data collection date: 4 December 2026
- Selected school: Doha College – Al Wajba Campus

This is an independent demonstration project. It does not use confidential Mowasalat operational data or actual student records.

## 2. Data Sources

| Source | Purpose |
|---|---|
| OpenStreetMap | Road network, school boundary, residential buildings, residential areas and water polygons |
| OSMnx | Geospatial data collection and road network processing |
| Doha College | School identity and campus location reference |
| NetworkX | Graph processing and network connectivity validation |
| GeoPandas | Spatial processing and validation |
| Folium | Interactive geospatial validation map |

### Reference Links

- OpenStreetMap: https://www.openstreetmap.org/
- OpenStreetMap licence: https://www.openstreetmap.org/copyright
- OSMnx: https://osmnx.readthedocs.io/
- Doha College: https://www.dohacollege.com/
- NetworkX: https://networkx.org/
- GeoPandas: https://geopandas.org/
- Folium: https://python-visualization.github.io/folium/

## 3. Selected School

- Name: Doha College – Al Wajba Campus
- OSM Way ID: 1115121414
- Latitude: 25.3027993
- Longitude: 51.4041485
- Routing reference node: 9527773809
- School location: Real
- School access node: Modelled

The school identity and campus location were cross-checked. The routing reference node is not a verified school bus entrance.

## 4. Road Network

The road network was collected using OSMnx and OpenStreetMap.

- Network type: Drive
- Download distance: 8,000 metres using a bounding box
- Graph type: Directed multigraph
- Road nodes: 19,403
- Directed road edges: 42,732
- Total directed edge length: 4,259.25 km
- Strongly connected: Yes
- Invalid road edges: 0

The largest strongly connected component was retained to ensure network reachability.

Travel times are estimated using road lengths and modelled road speeds.

## 5. Residential Data

- Student catchment radius: 5 km
- Residential areas: 73
- Downloaded buildings: 36,544
- Mapped water polygons: 27
- Initial home candidates: 2,026
- Validated home candidates: 1,841
- Rejected home candidates: 185
- Validation rate: 90.87%

Residential building geometries were used to generate potential synthetic student home locations.

No actual student addresses or personal information were collected.

## 6. Pickup Location Methodology

Pickup nodes were selected from eligible residential and living street roads.

- Eligible road edges: 32,016
- Filtered eligible pickup nodes: 12,035
- Unique assigned pickup nodes: 304
- Maximum permitted home-to-pickup distance: 150 m
- Mean home-to-pickup distance: 66.14 m
- Median home-to-pickup distance: 59.25 m
- Maximum observed distance: 149.71 m

Distances were calculated using projected Euclidean distance in EPSG:32639.

These distances do not represent actual pedestrian walking routes.

## 7. Synthetic Depot

- Depot ID: DEPOT-001
- OSM Node ID: 2611239250
- Latitude: 25.2759715
- Longitude: 51.4082917
- Straight-line distance to school: 2,999.92 m
- Road distance to provisional school access node: 3.599 km
- Estimated direct travel time: 8.45 minutes

The depot was selected from suitable road network nodes approximately 3 km from the school.

It is a synthetic routing origin, not an actual Mowasalat depot.

## 8. Integrated Dataset

- School locations: 1
- Depot locations: 1
- Pickup locations: 304
- Total routing locations: 306
- Missing routing location values: 0
- Duplicate routing location IDs: 0
- Duplicate routing nodes: 0

All routing locations are reachable from the depot and can reach the school through the modelled road network.

## 9. Data Validation

A total of 33 automated geospatial validation checks were performed.

- Passed: 33
- Failed: 0
- Pass rate: 100%

An interactive Folium map was generated to inspect the spatial distribution of residential areas, candidate homes, pickup nodes, the road network, the school and the synthetic depot.

## 10. Limitations

- OpenStreetMap data may be incomplete or outdated.
- Student home assignments are synthetic.
- The depot does not represent an actual transport facility.
- The school access node is provisional.
- Pickup locations are not certified school bus stops.
- Home-to-pickup distances are straight-line distances.
- Physical pedestrian accessibility is not verified.
- Bus-specific road restrictions may be incomplete.
- Estimated travel times do not include live traffic.
- Directed road edge lengths may count the same physical road in both directions.
- This project is a decision-support demonstration, not a certified operational routing system.

## 11. Attribution

Road network and geographic data © OpenStreetMap contributors.

OpenStreetMap data is available under the Open Database License (ODbL).

https://www.openstreetmap.org/copyright