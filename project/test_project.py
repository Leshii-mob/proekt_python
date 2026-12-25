"""Проверки на приложенном CSV. Выполнить из корня проекта после сборки отчёта."""

from pathlib import Path
import unittest

import joblib
import numpy as np
import pandas as pd
from openpyxl import load_workbook

from src import prep

BASE = Path(__file__).resolve().parent
REPORTS = BASE / "reports"


class TestProject(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = prep.read_data(BASE / "data/raw/data.csv")
        cls.clean = prep.clean(cls.raw)
        cls.processor = joblib.load(REPORTS / "preprocessor.joblib")
        cls.parts = prep.split_data(cls.clean)

    def test_bad_values(self):
        rows = self.raw.head()
        for bad in [rows.iloc[:0], rows.assign(bath=-1), rows.assign(price="abc"),
                    rows.assign(price=0), rows.assign(total_sqft="300 - 100")]:
            with self.assertRaises(ValueError):
                prep.clean(bad)
        with self.assertRaisesRegex(ValueError, "bath, price"):
            prep.validate(rows.drop(columns=["bath", "price"]))

    def test_formats(self):
        areas = prep.parse_area(pd.Series(["2100 - 2850", "10Sq. Yards", "4Acres"]))
        np.testing.assert_allclose(areas, [2475, 90, 174240])
        periods, years = prep.parse_availability(pd.Series(["19-Dec", "Ready To Move"]))
        self.assertEqual(periods.tolist(), ["2019-12", "ready"])
        self.assertEqual(years.tolist(), ["2019", "ready"])

    def test_no_leakage(self):
        train, test, _, _ = self.parts
        self.assertTrue(train.index.intersection(test.index).empty)
        self.assertNotIn("price", self.processor.feature_names_in_)
        imputer = self.processor.named_transformers_["num"].named_steps["impute"]
        np.testing.assert_allclose(imputer.statistics_, train[prep.NUM].median())
        unseen = test.head(2).assign(location="new district not in training")
        self.assertTrue(np.isfinite(self.processor.transform(unseen)).all())

    def test_saved_matrices_and_targets(self):
        ids = pd.read_csv(REPORTS / "split_index.csv")
        self.assertTrue(ids.raw_index.is_unique)
        for key, x, y in zip(["train", "test"], self.parts[:2], self.parts[2:]):
            observed = pd.read_csv(REPORTS / f"X_{key}.csv")
            labels = pd.read_csv(REPORTS / f"y_{key}.csv")["price"]
            self.assertListEqual(list(observed), list(self.processor.get_feature_names_out()))
            self.assertTrue(np.isfinite(observed.to_numpy()).all())
            np.testing.assert_allclose(observed, self.processor.transform(x), atol=1e-10)
            np.testing.assert_array_equal(ids.loc[ids.split == key, "raw_index"], x.index)
            np.testing.assert_allclose(labels, y)

    def test_report(self):
        table = pd.read_csv(REPORTS / "cleaned.csv")
        self.assertEqual(len(table), len(self.clean))
        self.assertEqual(table.isna().sum().sum(), 0)
        self.assertEqual(table.duplicated().sum(), 0)
        np.testing.assert_allclose(table.price, self.clean.price)
        book = load_workbook(REPORTS / "report.xlsx")
        for sheet in ["quality_before", "quality_after", "summary", "features"]:
            self.assertEqual(book[sheet].freeze_panes, "B2")
        self.assertEqual(book["quality_after"]["B2"].value, len(table))
        book.close()
        self.assertGreaterEqual(len(list(REPORTS.glob("*.png"))), 6)


if __name__ == "__main__":
    unittest.main(verbosity=2)

