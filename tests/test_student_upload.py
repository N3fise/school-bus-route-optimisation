
import unittest
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

from src.data_generation.upload_students import (
    load_uploaded_students,
)


BASE_DIR = Path(__file__).resolve().parents[1]


class TestStudentUpload(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        template_path = (
            BASE_DIR
            / "data"
            / "templates"
            / "student_locations_template.csv"
        )

        cls.template = pd.read_csv(
            template_path,
            dtype={"student_id": "string"}
        )

        cls.students = cls.upload(cls.template)

    @staticmethod
    def upload(df, max_ride_time_minutes=None):
        csv_buffer = StringIO(
            df.to_csv(index=False)
        )

        return load_uploaded_students(
            csv_buffer,
            max_ride_time_minutes=max_ride_time_minutes
        )

    def test_01_valid_csv_upload(self):
        self.assertEqual(
            len(self.students),
            len(self.template)
        )

    def test_02_student_ids_preserved(self):
        self.assertEqual(
            set(self.students["student_id"]),
            set(self.template["student_id"])
        )

    def test_03_unique_student_ids(self):
        self.assertFalse(
            self.students["student_id"]
            .duplicated().any()
        )

    def test_04_unique_pickup_nodes(self):
        self.assertFalse(
            self.students["pickup_node_id"]
            .duplicated().any()
        )

    def test_05_no_missing_values(self):
        self.assertEqual(
            self.students.isna().sum().sum(),
            0
        )

    def test_06_uploaded_data_type(self):
        self.assertTrue(
            self.students["data_type"]
            .eq("User Uploaded").all()
        )

    def test_07_pickup_distance_limit(self):
        self.assertTrue(
            self.students["home_to_pickup_distance_m"]
            .between(0, 150).all()
        )

    def test_08_school_catchment_limit(self):
        self.assertTrue(
            self.students["distance_to_school_m"]
            .between(0, 5000.1).all()
        )

    def test_09_total_demand_preserved(self):
        self.assertEqual(
            self.students["demand"].sum(),
            len(self.template)
        )

    def test_10_default_consent_is_false(self):
        df = self.template.drop(
            columns=["shared_pickup_allowed"],
            errors="ignore"
        )

        result = self.upload(df)

        self.assertFalse(
            result["shared_pickup_allowed"].any()
        )

    def test_11_explicit_consent_preserved(self):
        df = self.template.copy()

        df["shared_pickup_allowed"] = [
            i % 2 == 0
            for i in range(len(df))
        ]

        expected = df.set_index(
            "student_id"
        )["shared_pickup_allowed"].to_dict()

        result = self.upload(df)

        actual = result.set_index(
            "student_id"
        )["shared_pickup_allowed"].to_dict()

        self.assertEqual(actual, expected)

    def test_12_full_consent_preserved(self):
        df = self.template.copy()
        df["shared_pickup_allowed"] = True

        result = self.upload(df)

        self.assertTrue(
            result["shared_pickup_allowed"].all()
        )

    def test_13_missing_consent_defaults_false(self):
        df = self.template.copy()
        df["shared_pickup_allowed"] = None

        result = self.upload(df)

        self.assertFalse(
            result["shared_pickup_allowed"].any()
        )

    def test_14_text_consent_values(self):
        df = self.template.copy()

        df["shared_pickup_allowed"] = "no"

        df.loc[df.index[0], "shared_pickup_allowed"] = "yes"
        df.loc[df.index[1], "shared_pickup_allowed"] = "true"
        df.loc[df.index[2], "shared_pickup_allowed"] = "1"

        result = self.upload(df)

        self.assertEqual(
            result["shared_pickup_allowed"].sum(),
            3
        )

    def test_15_invalid_consent_rejected(self):
        df = self.template.copy()
        df["shared_pickup_allowed"] = "invalid"

        with self.assertRaises(ValueError):
            self.upload(df)

    def test_16_missing_required_column(self):
        df = self.template.drop(
            columns=["latitude"]
        )

        with self.assertRaises(ValueError):
            self.upload(df)

    def test_17_duplicate_student_ids_rejected(self):
        df = self.template.copy()

        df.loc[df.index[1], "student_id"] = (
            df.iloc[0]["student_id"]
        )

        with self.assertRaises(ValueError):
            self.upload(df)

    def test_18_empty_student_id_rejected(self):
        df = self.template.copy()
        df.loc[df.index[0], "student_id"] = ""

        with self.assertRaises(ValueError):
            self.upload(df)

    def test_19_missing_coordinates_rejected(self):
        df = self.template.copy()
        df.loc[df.index[0], "latitude"] = np.nan

        with self.assertRaises(ValueError):
            self.upload(df)

    def test_20_invalid_latitude_rejected(self):
        df = self.template.copy()
        df.loc[df.index[0], "latitude"] = 100

        with self.assertRaises(ValueError):
            self.upload(df)

    def test_21_invalid_longitude_rejected(self):
        df = self.template.copy()
        df.loc[df.index[0], "longitude"] = 200

        with self.assertRaises(ValueError):
            self.upload(df)

    def test_22_outside_catchment_rejected(self):
        df = self.template.copy()

        df.loc[df.index[0], "latitude"] = 26.0
        df.loc[df.index[0], "longitude"] = 51.4

        with self.assertRaises(ValueError):
            self.upload(df)

    def test_23_duplicate_coordinates_rejected(self):
        df = self.template.copy()

        df.loc[
            df.index[1],
            ["latitude", "longitude"]
        ] = df.loc[
            df.index[0],
            ["latitude", "longitude"]
        ].to_numpy()

        with self.assertRaises(ValueError):
            self.upload(df)

    def test_24_student_count_below_minimum(self):
        df = self.template.head(5).copy()

        with self.assertRaises(ValueError):
            self.upload(df)

    def test_25_student_count_above_maximum(self):
        df = pd.concat(
            [self.template] * 21,
            ignore_index=True
        ).head(201).copy()

        df["student_id"] = [
            f"TEST-{i:04d}"
            for i in range(len(df))
        ]

        with self.assertRaises(ValueError):
            self.upload(df)

    def test_26_custom_maximum_ride_time(self):
        result = self.upload(
            self.template,
            max_ride_time_minutes=35
        )

        self.assertTrue(
            result["max_ride_time_minutes"]
            .eq(35).all()
        )

    def test_27_invalid_ride_time_rejected(self):
        with self.assertRaises(ValueError):
            self.upload(
                self.template,
                max_ride_time_minutes=-10
            )

    def test_28_column_normalisation(self):
        df = self.template.copy()

        df.columns = [
            f" {column.upper()} "
            for column in df.columns
        ]

        result = self.upload(df)

        self.assertEqual(
            len(result),
            len(self.template)
        )

    def test_29_home_coordinates_preserved(self):
        original = self.template.set_index(
            "student_id"
        ).sort_index()

        result = self.students.set_index(
            "student_id"
        ).sort_index()

        np.testing.assert_allclose(
            original["latitude"].to_numpy(),
            result["home_latitude"].to_numpy(),
            rtol=0,
            atol=1e-9
        )

        np.testing.assert_allclose(
            original["longitude"].to_numpy(),
            result["home_longitude"].to_numpy(),
            rtol=0,
            atol=1e-9
        )

    def test_30_upload_is_reproducible(self):
        first = self.upload(self.template)
        second = self.upload(self.template)

        pd.testing.assert_frame_equal(
            first,
            second
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
