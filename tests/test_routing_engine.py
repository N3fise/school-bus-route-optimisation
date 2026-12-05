import json
import unittest
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from src.routing.routing_data import (
    load_config,
    load_road_network,
    load_routing_locations,
    load_default_students,
    validate_edge_attributes,
)

from src.routing.matrix_cache import (
    get_master_matrices,
    get_scenario_matrices,
    clear_matrix_cache,
    get_cache_statistics,
)

from src.data_generation.generate_students import (
    generate_students,
)


BASE_DIR = Path(__file__).resolve().parents[1]
PROCESSED_DIR = BASE_DIR / "data" / "processed"


class TestRoutingEngine(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.config = load_config()
        cls.graph = load_road_network()
        cls.locations = load_routing_locations()
        cls.students = load_default_students()

        clear_matrix_cache()

        cls.master = get_master_matrices()

        cls.scenario = get_scenario_matrices(
            cls.students
        )

        cls.distance = cls.master[
            "distance_matrix"
        ]

        cls.travel_time = cls.master[
            "time_matrix"
        ]

        cls.node_ids = cls.master[
            "locations"
        ]["node_id"].to_numpy()

        cls.location_index = cls.master[
            "location_index"
        ]

        cls.depot_index = cls.location_index[
            "DEPOT-001"
        ]

        cls.school_index = cls.location_index[
            "SCHOOL-001"
        ]

    # ==============================================
    # 1. ROAD NETWORK TESTS
    # ==============================================

    def test_01_graph_is_multidigraph(self):

        self.assertIsInstance(
            self.graph,
            nx.MultiDiGraph,
        )

    def test_02_graph_is_directed(self):

        self.assertTrue(
            self.graph.is_directed()
        )

    def test_03_graph_is_strongly_connected(self):

        self.assertTrue(
            nx.is_strongly_connected(self.graph)
        )

    def test_04_graph_node_count(self):

        self.assertEqual(
            self.graph.number_of_nodes(),
            self.config["road_network"]["node_count"],
        )

    def test_05_graph_edge_count(self):

        self.assertEqual(
            self.graph.number_of_edges(),
            self.config["road_network"]["edge_count"],
        )

    def test_06_edge_attributes(self):

        report = validate_edge_attributes(
            self.graph
        )

        self.assertTrue(
            report["all_edges_valid"]
        )

    def test_07_all_master_nodes_exist(self):

        self.assertTrue(
            all(
                int(node) in self.graph
                for node in self.node_ids
            )
        )

    def test_08_unique_master_locations(self):

        self.assertTrue(
            self.locations["location_id"].is_unique
        )

    def test_09_unique_master_nodes(self):

        self.assertTrue(
            self.locations["node_id"].is_unique
        )

    # ==============================================
    # 2. MASTER MATRIX TESTS
    # ==============================================

    def test_10_distance_matrix_shape(self):

        count = len(self.locations)

        self.assertEqual(
            self.distance.shape,
            (count, count),
        )

    def test_11_time_matrix_shape(self):

        self.assertEqual(
            self.travel_time.shape,
            self.distance.shape,
        )

    def test_12_distance_matrix_finite(self):

        self.assertTrue(
            np.isfinite(self.distance).all()
        )

    def test_13_time_matrix_finite(self):

        self.assertTrue(
            np.isfinite(self.travel_time).all()
        )

    def test_14_distance_matrix_non_negative(self):

        self.assertTrue(
            (self.distance >= 0).all()
        )

    def test_15_time_matrix_non_negative(self):

        self.assertTrue(
            (self.travel_time >= 0).all()
        )

    def test_16_distance_diagonal_zero(self):

        np.testing.assert_allclose(
            np.diag(self.distance),
            0,
            atol=1e-9,
            rtol=0,
        )

    def test_17_time_diagonal_zero(self):

        np.testing.assert_allclose(
            np.diag(self.travel_time),
            0,
            atol=1e-9,
            rtol=0,
        )

    def test_18_distinct_locations_positive_distance(self):

        mask = ~np.eye(
            len(self.locations),
            dtype=bool,
        )

        self.assertTrue(
            (self.distance[mask] > 0).all()
        )

    def test_19_distinct_locations_positive_time(self):

        mask = ~np.eye(
            len(self.locations),
            dtype=bool,
        )

        self.assertTrue(
            (self.travel_time[mask] > 0).all()
        )

    def test_20_distance_matrix_asymmetry(self):

        self.assertTrue(
            np.any(
                np.abs(
                    self.distance - self.distance.T
                ) > 1e-6
            )
        )

    def test_21_time_matrix_asymmetry(self):

        self.assertTrue(
            np.any(
                np.abs(
                    self.travel_time
                    - self.travel_time.T
                ) > 1e-6
            )
        )

    def test_22_distance_triangle_inequality(self):

        count = len(self.locations)

        for k in range(count):

            alternative = (
                self.distance[:, k, None]
                + self.distance[None, k, :]
            )

            self.assertTrue(
                np.all(
                    self.distance
                    <= alternative + 1e-6
                ),
                msg=f"Violation via index {k}",
            )

    # ==============================================
    # 3. SCENARIO INTEGRATION TESTS
    # ==============================================

    def test_23_default_student_count(self):

        self.assertEqual(
            len(self.students),
            self.config["students"]["default_count"],
        )

    def test_24_default_scenario_dimensions(self):

        count = len(self.students) + 2

        self.assertEqual(
            self.scenario["distance_matrix_m"].shape,
            (count, count),
        )

        self.assertEqual(
            self.scenario[
                "travel_time_matrix_seconds"
            ].shape,
            (count, count),
        )

    def test_25_depot_is_first(self):

        self.assertEqual(
            self.scenario["locations"]
            .iloc[0]["location_type"],
            "depot",
        )

    def test_26_school_is_last(self):

        self.assertEqual(
            self.scenario["locations"]
            .iloc[-1]["location_type"],
            "school",
        )

    def test_27_total_student_demand(self):

        self.assertEqual(
            int(
                self.scenario["locations"][
                    "demand"
                ].sum()
            ),
            len(self.students),
        )

    def test_28_student_order_preserved(self):

        locations = self.scenario["locations"]

        pickups = locations[
            locations["location_type"] == "pickup"
        ]

        self.assertEqual(
            pickups["student_id"].tolist(),
            self.students["student_id"].tolist(),
        )

    def test_29_pickup_node_order_preserved(self):

        locations = self.scenario["locations"]

        pickups = locations[
            locations["location_type"] == "pickup"
        ]

        self.assertEqual(
            pickups["node_id"].tolist(),
            self.students["pickup_node_id"].tolist(),
        )

    def test_30_scenario_distance_matches_master(self):

        indices = self.scenario["master_indices"]

        np.testing.assert_array_equal(
            self.scenario["distance_matrix_m"],
            self.distance[np.ix_(indices, indices)],
        )

    def test_31_scenario_time_matches_master(self):

        indices = self.scenario["master_indices"]

        np.testing.assert_array_equal(
            self.scenario[
                "travel_time_matrix_seconds"
            ],
            self.travel_time[
                np.ix_(indices, indices)
            ],
        )

    # ==============================================
    # 4. INDEPENDENT ROUTING ACCURACY TESTS
    # ==============================================

    def test_32_depot_school_reference_distance(self):

        distance = self.distance[
            self.depot_index,
            self.school_index,
        ]

        self.assertAlmostEqual(
            distance / 1000,
            3.599,
            delta=0.001,
        )

    def test_33_depot_school_reference_time(self):

        travel_time = self.travel_time[
            self.depot_index,
            self.school_index,
        ]

        self.assertAlmostEqual(
            travel_time / 60,
            8.448,
            delta=0.002,
        )

    def test_34_independent_dijkstra_reference(self):

        origin = int(
            self.node_ids[self.depot_index]
        )

        destination = int(
            self.node_ids[self.school_index]
        )

        expected = nx.shortest_path_length(
            self.graph,
            source=origin,
            target=destination,
            weight="length",
            method="dijkstra",
        )

        actual = self.distance[
            self.depot_index,
            self.school_index,
        ]

        self.assertAlmostEqual(
            actual,
            expected,
            delta=1e-6,
        )

    def test_35_random_distance_cross_validation(self):

        rng = np.random.default_rng(2026)

        count = len(self.locations)

        for _ in range(25):

            i, j = rng.choice(
                count,
                size=2,
                replace=False,
            )

            origin = int(self.node_ids[i])
            destination = int(self.node_ids[j])

            with self.subTest(
                origin=origin,
                destination=destination,
            ):

                expected = nx.shortest_path_length(
                    self.graph,
                    source=origin,
                    target=destination,
                    weight="length",
                    method="dijkstra",
                )

                self.assertAlmostEqual(
                    self.distance[i, j],
                    expected,
                    delta=1e-6,
                )

    def test_36_directional_reference_difference(self):

        first = self.location_index[
            "PICKUP-0225"
        ]

        second = self.location_index[
            "PICKUP-0198"
        ]

        forward = self.distance[first, second]
        reverse = self.distance[second, first]

        self.assertAlmostEqual(
            abs(forward - reverse),
            341.47,
            delta=0.1,
        )

    # ==============================================
    # 5. TRAVEL TIME TESTS
    # ==============================================

    def test_37_average_speed_bounds(self):

        speeds = [
            float(data["speed_kph"])

            for _, _, data
            in self.graph.edges(data=True)
        ]

        mask = self.travel_time > 0

        average_speeds = (
            self.distance[mask]
            / self.travel_time[mask]
            * 3.6
        )

        self.assertTrue(
            (
                average_speeds
                >= min(speeds) - 0.1
            ).all()
        )

        self.assertTrue(
            (
                average_speeds
                <= max(speeds) + 0.1
            ).all()
        )

    def test_38_time_lower_bound(self):

        maximum_speed = max(
            float(data["speed_kph"])

            for _, _, data
            in self.graph.edges(data=True)
        )

        minimum_time = (
            self.distance
            / (maximum_speed / 3.6)
        )

        self.assertTrue(
            (
                self.travel_time
                >= minimum_time * 0.99 - 0.1
            ).all()
        )

    def test_39_time_upper_bound(self):

        minimum_speed = min(
            float(data["speed_kph"])

            for _, _, data
            in self.graph.edges(data=True)
        )

        maximum_time = (
            self.distance
            / (minimum_speed / 3.6)
        )

        self.assertTrue(
            (
                self.travel_time
                <= maximum_time * 1.01 + 0.1
            ).all()
        )

    def test_40_default_direct_ride_times(self):

        travel_time = self.scenario[
            "travel_time_matrix_seconds"
        ]

        direct_times = travel_time[
            1:-1,
            -1,
        ] / 60

        limit = self.config[
            "students"
        ]["max_ride_time_minutes"]

        self.assertTrue(
            (direct_times <= limit).all()
        )

    # ==============================================
    # 6. REPRODUCIBILITY TESTS
    # ==============================================

    def test_41_same_seed_students(self):

        first = generate_students(
            student_count=80,
            random_seed=42,
        )

        second = generate_students(
            student_count=80,
            random_seed=42,
        )

        pd.testing.assert_frame_equal(
            first,
            second,
        )

    def test_42_same_seed_distance_matrix(self):

        first = get_scenario_matrices(
            generate_students(80, 42)
        )

        second = get_scenario_matrices(
            generate_students(80, 42)
        )

        np.testing.assert_array_equal(
            first["distance_matrix_m"],
            second["distance_matrix_m"],
        )

    def test_43_same_seed_time_matrix(self):

        first = get_scenario_matrices(
            generate_students(80, 42)
        )

        second = get_scenario_matrices(
            generate_students(80, 42)
        )

        np.testing.assert_array_equal(
            first["travel_time_matrix_seconds"],
            second["travel_time_matrix_seconds"],
        )

    def test_44_different_seed_changes_pickups(self):

        first = generate_students(80, 42)
        second = generate_students(80, 123)

        self.assertNotEqual(
            set(first["pickup_node_id"]),
            set(second["pickup_node_id"]),
        )

    def test_45_supported_scenario_sizes(self):

        for count in [10, 50, 80, 100, 150, 200]:

            with self.subTest(student_count=count):

                students = generate_students(
                    count,
                    42,
                )

                scenario = get_scenario_matrices(
                    students
                )

                expected = (
                    count + 2,
                    count + 2,
                )

                self.assertEqual(
                    scenario[
                        "distance_matrix_m"
                    ].shape,
                    expected,
                )

                self.assertEqual(
                    scenario[
                        "travel_time_matrix_seconds"
                    ].shape,
                    expected,
                )

    # ==============================================
    # 7. CACHE ISOLATION TESTS
    # ==============================================

    def test_46_master_distance_read_only(self):

        self.assertFalse(
            self.distance.flags.writeable
        )

    def test_47_master_time_read_only(self):

        self.assertFalse(
            self.travel_time.flags.writeable
        )

    def test_48_distance_scenario_memory_isolation(self):

        self.assertFalse(
            np.shares_memory(
                self.scenario["distance_matrix_m"],
                self.distance,
            )
        )

    def test_49_time_scenario_memory_isolation(self):

        self.assertFalse(
            np.shares_memory(
                self.scenario[
                    "travel_time_matrix_seconds"
                ],
                self.travel_time,
            )
        )

    def test_50_scenario_mutation_protection(self):

        first = get_scenario_matrices(
            self.students
        )

        original_distance = float(
            first["distance_matrix_m"][0, 1]
        )

        original_time = float(
            first[
                "travel_time_matrix_seconds"
            ][0, 1]
        )

        first["distance_matrix_m"][0, 1] = -999

        first[
            "travel_time_matrix_seconds"
        ][0, 1] = -999

        second = get_scenario_matrices(
            self.students
        )

        self.assertEqual(
            second["distance_matrix_m"][0, 1],
            original_distance,
        )

        self.assertEqual(
            second[
                "travel_time_matrix_seconds"
            ][0, 1],
            original_time,
        )

    def test_51_cache_hit_increases(self):

        before = get_cache_statistics()["hits"]

        get_master_matrices()

        after = get_cache_statistics()["hits"]

        self.assertEqual(
            after,
            before + 1,
        )

    def test_52_cache_reset_preserves_values(self):

        clear_matrix_cache()

        self.assertEqual(
            get_cache_statistics()["current_size"],
            0,
        )

        reloaded = get_master_matrices()

        np.testing.assert_array_equal(
            reloaded["distance_matrix"],
            self.distance,
        )

        np.testing.assert_array_equal(
            reloaded["time_matrix"],
            self.travel_time,
        )

    # ==============================================
    # 8. ERROR HANDLING TESTS
    # ==============================================

    def test_53_student_count_below_minimum(self):

        with self.assertRaises(
            (ValueError, TypeError)
        ):

            generate_students(9, 42)

    def test_54_student_count_above_maximum(self):

        with self.assertRaises(
            (ValueError, TypeError)
        ):

            generate_students(201, 42)

    def test_55_negative_random_seed(self):

        with self.assertRaises(
            (ValueError, TypeError)
        ):

            generate_students(80, -1)

    def test_56_duplicate_pickup_rejected(self):

        students = self.students.copy()

        students.loc[
            students.index[1],
            "pickup_node_id",
        ] = students.iloc[0]["pickup_node_id"]

        students.loc[
            students.index[1],
            "pickup_location_id",
        ] = students.iloc[0]["pickup_location_id"]

        with self.assertRaises(
            (ValueError, KeyError)
        ):

            get_scenario_matrices(students)

    def test_57_unknown_pickup_rejected(self):

        students = self.students.copy()

        students.loc[
            students.index[0],
            "pickup_location_id",
        ] = "UNKNOWN-PICKUP"

        with self.assertRaises(
            (ValueError, KeyError)
        ):

            get_scenario_matrices(students)

    def test_58_mismatched_pickup_node_rejected(self):

        students = self.students.copy()

        students.loc[
            students.index[0],
            "pickup_node_id",
        ] = -999

        with self.assertRaises(
            (ValueError, KeyError)
        ):

            get_scenario_matrices(students)

    # ==============================================
    # 9. REGRESSION REPORT TESTS
    # ==============================================

    def validate_report(self, filename):

        path = PROCESSED_DIR / filename

        self.assertTrue(
            path.is_file(),
            msg=f"Missing report: {filename}",
        )

        with path.open(
            "r",
            encoding="utf-8",
        ) as file:

            report = json.load(file)

        self.assertTrue(
            report["all_checks_passed"]
        )

        self.assertEqual(
            report["failed_checks"],
            0,
        )

        self.assertEqual(
            report["total_checks"],
            report["passed_checks"],
        )

    def test_59_distance_validation_report(self):

        self.validate_report(
            "distance_matrix_metadata.json"
        )

    def test_60_time_validation_report(self):

        self.validate_report(
            "travel_time_matrix_metadata.json"
        )

    def test_61_geometry_validation_report(self):

        self.validate_report(
            "route_geometry_validation.json"
        )

    def test_62_cache_validation_report(self):

        self.validate_report(
            "matrix_cache_performance.json"
        )


if __name__ == "__main__":

    unittest.main(verbosity=2)