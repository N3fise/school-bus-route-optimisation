
import unittest

from src.data_generation.generate_students import generate_students

from src.data_generation.pickup_preferences import (
    parse_preference,
    ensure_pickup_preferences,
    generate_synthetic_preferences,
    update_student_preferences,
    apply_pickup_mode,
)

from src.data_generation.shared_pickup import (
    assign_shared_pickups,
    calculate_pickup_summary,
)


class TestSharedPickup(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.students = generate_students(
            student_count=80,
            random_seed=42
        )

        cls.consent_students = generate_synthetic_preferences(
            cls.students,
            consent_percent=100,
            random_seed=42
        )

        cls.hybrid_students = generate_synthetic_preferences(
            cls.students,
            consent_percent=70,
            random_seed=42
        )

        cls.individual = assign_shared_pickups(
            cls.consent_students,
            mode="individual"
        )

        cls.shared = assign_shared_pickups(
            cls.consent_students,
            mode="shared",
            max_walking_distance_m=300,
            max_students_per_stop=5
        )

        cls.hybrid = assign_shared_pickups(
            cls.hybrid_students,
            mode="hybrid",
            max_walking_distance_m=300,
            max_students_per_stop=5
        )

        cls.strict_walking = assign_shared_pickups(
            cls.consent_students,
            mode="hybrid",
            max_walking_distance_m=150,
            max_students_per_stop=5
        )

    def test_01_parse_true_preferences(self):
        for value in [True, "true", "yes", "1"]:
            with self.subTest(value=value):
                self.assertTrue(parse_preference(value))

    def test_02_parse_false_preferences(self):
        for value in [False, "false", "no", "0", "", None]:
            with self.subTest(value=value):
                self.assertFalse(parse_preference(value))

    def test_03_invalid_preference_rejected(self):
        with self.assertRaises(ValueError):
            parse_preference("invalid")

    def test_04_default_consent_is_false(self):
        students = self.students.drop(
            columns=["shared_pickup_allowed"],
            errors="ignore"
        )

        result = ensure_pickup_preferences(students)

        self.assertFalse(
            result["shared_pickup_allowed"].any()
        )

    def test_05_zero_percent_consent(self):
        result = generate_synthetic_preferences(
            self.students,
            consent_percent=0,
            random_seed=42
        )

        self.assertEqual(
            result["shared_pickup_allowed"].sum(), 0
        )

    def test_06_full_consent(self):
        self.assertEqual(
            self.consent_students[
                "shared_pickup_allowed"
            ].sum(),
            80
        )

    def test_07_partial_consent(self):
        self.assertEqual(
            self.hybrid_students[
                "shared_pickup_allowed"
            ].sum(),
            56
        )

    def test_08_manual_preference_update(self):
        student_id = self.students.iloc[0]["student_id"]

        result = update_student_preferences(
            self.students,
            {student_id: True}
        )

        value = result.loc[
            result["student_id"] == student_id,
            "shared_pickup_allowed"
        ].iloc[0]

        self.assertTrue(value)

    def test_09_unknown_student_rejected(self):
        with self.assertRaises(ValueError):
            update_student_preferences(
                self.students,
                {"UNKNOWN-STUDENT": True}
            )

    def test_10_individual_mode_disables_sharing(self):
        result = apply_pickup_mode(
            self.consent_students,
            mode="individual"
        )

        self.assertFalse(
            result["shared_pickup_eligible"].any()
        )

    def test_11_individual_pickup_count(self):
        summary = calculate_pickup_summary(
            self.individual
        )

        self.assertEqual(summary["total_stops"], 80)
        self.assertEqual(summary["shared_students"], 0)

    def test_12_all_students_preserved(self):
        expected = set(self.students["student_id"])

        for result in [
            self.individual,
            self.shared,
            self.hybrid,
            self.strict_walking
        ]:
            self.assertEqual(
                set(result["student_id"]),
                expected
            )

            self.assertEqual(len(result), 80)

    def test_13_no_duplicate_students(self):
        for result in [
            self.individual,
            self.shared,
            self.hybrid
        ]:
            self.assertFalse(
                result["student_id"].duplicated().any()
            )

    def test_14_shared_students_have_consent(self):
        for result in [self.shared, self.hybrid]:
            shared = result.loc[
                result["assigned_pickup_type"]
                .str.lower() == "shared"
            ]

            self.assertTrue(
                shared["shared_pickup_allowed"].all()
            )

    def test_15_non_consent_students_remain_individual(self):
        non_consent = self.hybrid.loc[
            ~self.hybrid["shared_pickup_allowed"]
        ]

        self.assertEqual(len(non_consent), 24)

        self.assertTrue(
            non_consent["assigned_pickup_type"]
            .str.lower()
            .eq("individual")
            .all()
        )

    def test_16_walking_distance_limit(self):
        for result in [self.shared, self.hybrid]:
            shared = result.loc[
                result["assigned_pickup_type"]
                .str.lower() == "shared"
            ]

            self.assertGreater(len(shared), 0)

            self.assertTrue(
                shared["walking_distance_m"]
                .between(0, 300)
                .all()
            )

    def test_17_strict_walking_distance_limit(self):
        shared = self.strict_walking.loc[
            self.strict_walking["assigned_pickup_type"]
            .str.lower() == "shared"
        ]

        self.assertGreater(len(shared), 0)

        self.assertTrue(
            shared["walking_distance_m"]
            .between(0, 150)
            .all()
        )

    def test_18_maximum_group_size(self):
        for result in [self.shared, self.hybrid]:
            shared = result.loc[
                result["assigned_pickup_type"]
                .str.lower() == "shared"
            ]

            group_sizes = shared.groupby(
                "shared_group_id"
            ).size()

            self.assertTrue(
                group_sizes.between(2, 5).all()
            )

    def test_19_shared_group_uses_same_pickup(self):
        shared = self.hybrid.loc[
            self.hybrid["assigned_pickup_type"]
            .str.lower() == "shared"
        ]

        unique_stops = shared.groupby(
            "shared_group_id"
        )["pickup_location_id"].nunique()

        self.assertTrue(unique_stops.eq(1).all())

    def test_20_shared_walking_distance_verified(self):
        shared = self.hybrid.loc[
            self.hybrid["assigned_pickup_type"]
            .str.lower() == "shared"
        ]

        self.assertTrue(
            shared["walking_distance_verified"].all()
        )

    def test_21_total_student_demand_preserved(self):
        for result in [
            self.individual,
            self.shared,
            self.hybrid
        ]:
            self.assertEqual(result["demand"].sum(), 80)

    def test_22_total_boarding_time_preserved(self):
        expected = self.students[
            "pickup_service_seconds"
        ].sum()

        for result in [
            self.individual,
            self.shared,
            self.hybrid
        ]:
            self.assertEqual(
                result["pickup_service_seconds"].sum(),
                expected
            )

    def test_23_shared_pickup_reduces_stops(self):
        summary = calculate_pickup_summary(self.shared)

        self.assertLess(summary["total_stops"], 80)
        self.assertGreater(summary["stops_saved"], 0)

    def test_24_summary_student_accounting(self):
        for result in [
            self.individual,
            self.shared,
            self.hybrid
        ]:
            summary = calculate_pickup_summary(result)

            self.assertEqual(
                summary["shared_students"]
                + summary["individual_students"],
                80
            )

    def test_25_summary_stop_accounting(self):
        for result in [
            self.individual,
            self.shared,
            self.hybrid
        ]:
            summary = calculate_pickup_summary(result)

            self.assertEqual(
                summary["shared_stops"]
                + summary["individual_stops"],
                summary["total_stops"]
            )

            self.assertEqual(
                80 - summary["total_stops"],
                summary["stops_saved"]
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
