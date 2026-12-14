"""
Lightweight unit tests for the Cognifyz Restaurant Intelligence ML project.

Verifies module import safety, preprocessing functions, recommendation ranking,
spatial summaries, and error handling using synthetic fixtures so tests pass
without requiring the external Dataset.csv file.
"""

from pathlib import Path
import importlib
import sys
import unittest
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import (  # noqa: E402
    task1_rating_prediction,
    task2_restaurant_recommendation,
    task3_cuisine_classification,
    task4_location_analysis,
)


def make_sample_dataframe() -> pd.DataFrame:
    """Create a minimal synthetic restaurant DataFrame matching Dataset.csv schema."""
    return pd.DataFrame(
        [
            {
                "Restaurant ID": 1,
                "Restaurant Name": "Spice Villa",
                "Country Code": 1,
                "City": "New Delhi",
                "Address": "Connaught Place",
                "Locality": "Connaught Place",
                "Locality Verbose": "Connaught Place, New Delhi",
                "Longitude": 77.2197,
                "Latitude": 28.6328,
                "Cuisines": "North Indian, Mughlai",
                "Average Cost for two": 1200,
                "Currency": "Indian Rupees(Rs.)",
                "Has Table booking": "Yes",
                "Has Online delivery": "Yes",
                "Is delivering now": "No",
                "Switch to order menu": "No",
                "Price range": 3,
                "Aggregate rating": 4.2,
                "Rating color": "Green",
                "Rating text": "Very Good",
                "Votes": 350,
            },
            {
                "Restaurant ID": 2,
                "Restaurant Name": "Cafe Cloud",
                "Country Code": 1,
                "City": "Gurgaon",
                "Address": "Cyber Hub",
                "Locality": "DLF Cyber City",
                "Locality Verbose": "DLF Cyber City, Gurgaon",
                "Longitude": 77.0895,
                "Latitude": 28.4950,
                "Cuisines": "Cafe, Desserts",
                "Average Cost for two": 800,
                "Currency": "Indian Rupees(Rs.)",
                "Has Table booking": "No",
                "Has Online delivery": "Yes",
                "Is delivering now": "No",
                "Switch to order menu": "No",
                "Price range": 2,
                "Aggregate rating": 3.8,
                "Rating color": "Yellow",
                "Rating text": "Good",
                "Votes": 140,
            },
            {
                "Restaurant ID": 3,
                "Restaurant Name": "Quick Bite",
                "Country Code": 1,
                "City": "New Delhi",
                "Address": "Rohini",
                "Locality": "Rohini",
                "Locality Verbose": "Rohini, New Delhi",
                "Longitude": 0.0,
                "Latitude": 0.0,
                "Cuisines": None,
                "Average Cost for two": 300,
                "Currency": "Indian Rupees(Rs.)",
                "Has Table booking": "No",
                "Has Online delivery": "No",
                "Is delivering now": "No",
                "Switch to order menu": "No",
                "Price range": 1,
                "Aggregate rating": 0.0,
                "Rating color": "White",
                "Rating text": "Not rated",
                "Votes": 2,
            },
            {
                "Restaurant ID": 4,
                "Restaurant Name": "Royal Tandoor",
                "Country Code": 1,
                "City": "New Delhi",
                "Address": "Connaught Place",
                "Locality": "Connaught Place",
                "Locality Verbose": "Connaught Place, New Delhi",
                "Longitude": 77.2200,
                "Latitude": 28.6330,
                "Cuisines": "North Indian, Mughlai",
                "Average Cost for two": 1100,
                "Currency": "Indian Rupees(Rs.)",
                "Has Table booking": "Yes",
                "Has Online delivery": "No",
                "Is delivering now": "No",
                "Switch to order menu": "No",
                "Price range": 3,
                "Aggregate rating": 4.6,
                "Rating color": "Dark Green",
                "Rating text": "Excellent",
                "Votes": 500,
            },
        ]
    )


class TestProjectModules(unittest.TestCase):
    """Test suite verifying structure, preprocessing, and core functions."""

    def test_imports_do_not_trigger_training(self) -> None:
        """Importing modules should expose callables without executing main()."""
        modules = [
            "src.task1_rating_prediction",
            "src.task2_restaurant_recommendation",
            "src.task3_cuisine_classification",
            "src.task4_location_analysis",
        ]
        for mod_name in modules:
            mod = importlib.import_module(mod_name)
            self.assertTrue(callable(getattr(mod, "main")))

    def test_missing_dataset_raises_clear_error(self) -> None:
        """All load_dataset helpers should fail clearly if Dataset.csv is absent."""
        missing = PROJECT_ROOT / "data" / "__nonexistent_dataset__.csv"
        for mod in (
            task1_rating_prediction,
            task2_restaurant_recommendation,
            task3_cuisine_classification,
            task4_location_analysis,
        ):
            with self.assertRaises(FileNotFoundError):
                mod.load_dataset(missing)

    def test_task1_prepare_features_prevents_leakage(self) -> None:
        """Task 1 must drop rating proxy columns and engineer cuisine features cleanly."""
        df = make_sample_dataframe()
        X, y = task1_rating_prediction.prepare_features(df)

        self.assertEqual(len(X), len(df))
        self.assertEqual(len(y), len(df))
        for forbidden in ("Aggregate rating", "Rating color", "Rating text", "Cuisines"):
            self.assertNotIn(forbidden, X.columns)

        self.assertIn("Primary Cuisine", X.columns)
        self.assertIn("Cuisine Count", X.columns)
        self.assertEqual(X.loc[0, "Primary Cuisine"], "North Indian")
        self.assertEqual(int(X.loc[0, "Cuisine Count"]), 2)
        self.assertEqual(X.loc[2, "Primary Cuisine"], "Unknown")
        self.assertEqual(int(X.loc[2, "Cuisine Count"]), 0)

    def test_task2_recommendation_ranking_and_validation(self) -> None:
        """Task 2 recommender returns expected columns, ranks top match first, and validates input."""
        df = make_sample_dataframe()
        prepared = task2_restaurant_recommendation.prepare_data(df)
        vectorizer, tfidf_matrix = task2_restaurant_recommendation.build_recommender(prepared)

        recs = task2_restaurant_recommendation.recommend_restaurants(
            prepared,
            vectorizer,
            tfidf_matrix,
            cuisine="North Indian, Mughlai",
            location="New Delhi",
            price_range=3,
            top_n=2,
        )

        expected_cols = [
            "Restaurant Name",
            "Cuisines",
            "City",
            "Locality",
            "Price range",
            "Aggregate rating",
            "Similarity Score",
        ]
        self.assertEqual(list(recs.columns), expected_cols)
        self.assertEqual(len(recs), 2)
        # Royal Tandoor (4.6) ties Spice Villa (4.2) on profile similarity and wins on rating
        self.assertEqual(recs.iloc[0]["Restaurant Name"], "Royal Tandoor")

        with self.assertRaises(ValueError):
            task2_restaurant_recommendation.recommend_restaurants(
                prepared, vectorizer, tfidf_matrix
            )

    def test_task3_prepare_data_groups_rare_cuisines(self) -> None:
        """Task 3 drops null Cuisines, groups rare classes into 'Other', and excludes Cuisines."""
        df = make_sample_dataframe()
        X, y = task3_cuisine_classification.prepare_data(df, min_cuisine_count=2)

        # Row 2 has None Cuisines and must be excluded
        self.assertEqual(len(X), 3)
        self.assertEqual(len(y), 3)
        self.assertNotIn("Cuisines", X.columns)
        self.assertEqual(set(y.unique()), {"North Indian", "Other"})
        self.assertEqual((y == "North Indian").sum(), 2)
        self.assertEqual((y == "Other").sum(), 1)

    def test_task4_spatial_filtering_and_summaries(self) -> None:
        """Task 4 excludes (0, 0) coordinates and produces sorted city/locality summaries."""
        df = make_sample_dataframe()
        geo_df, excluded_count = task4_location_analysis.filter_valid_coordinates(df)

        self.assertEqual(excluded_count, 1)
        self.assertEqual(len(geo_df), 3)

        city_summary, locality_summary = task4_location_analysis.compute_summaries(df)
        self.assertEqual(city_summary.iloc[0]["City"], "New Delhi")
        self.assertEqual(int(city_summary.iloc[0]["Restaurant_Count"]), 3)
        self.assertEqual(locality_summary.iloc[0]["Locality"], "Connaught Place")
        self.assertEqual(int(locality_summary.iloc[0]["Restaurant_Count"]), 2)


if __name__ == "__main__":
    unittest.main()

