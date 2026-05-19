"""
Unit tests for DataCleaner module.
Run with: pytest tests/test_data_cleaner.py -v
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
from src.data_cleaner import DataCleaner
from src.data_loader import DataLoader
from src.feature_engineering import FeatureEngineer


@pytest.fixture(scope="module")
def raw_df() -> pd.DataFrame:
    loader = DataLoader()
    return loader.load_raw_data()


@pytest.fixture(scope="module")
def cleaned_df(raw_df) -> pd.DataFrame:
    cleaner = DataCleaner()
    return cleaner.run_pipeline(raw_df.copy())


@pytest.fixture(scope="module")
def featured_df(cleaned_df) -> pd.DataFrame:
    fe = FeatureEngineer()
    return fe.run_pipeline(cleaned_df.copy())


@pytest.fixture(scope="module")
def cleaner() -> DataCleaner:
    return DataCleaner()


# ---------------------------------------------------------------------------
# test_drop_useless_columns
# ---------------------------------------------------------------------------
class TestDropUselessColumns:
    def test_employee_count_dropped(self, raw_df, cleaner):
        result = cleaner.drop_useless_columns(raw_df.copy())
        assert "EmployeeCount" not in result.columns

    def test_over18_dropped(self, raw_df, cleaner):
        result = cleaner.drop_useless_columns(raw_df.copy())
        assert "Over18" not in result.columns

    def test_standard_hours_dropped(self, raw_df, cleaner):
        result = cleaner.drop_useless_columns(raw_df.copy())
        assert "StandardHours" not in result.columns

    def test_employee_id_dropped(self, raw_df, cleaner):
        result = cleaner.drop_useless_columns(raw_df.copy())
        assert "EmployeeID" not in result.columns

    def test_remaining_columns_intact(self, raw_df, cleaner):
        result = cleaner.drop_useless_columns(raw_df.copy())
        essential = ["Age", "Department", "MonthlyIncome", "Attrition"]
        for col in essential:
            assert col in result.columns, f"'{col}' should remain after dropping useless columns"


# ---------------------------------------------------------------------------
# test_attrition_binary_encoding
# ---------------------------------------------------------------------------
class TestAttritionBinaryEncoding:
    def test_attrition_flag_exists(self, cleaned_df):
        assert "AttritionFlag" in cleaned_df.columns

    def test_attrition_flag_is_binary(self, cleaned_df):
        unique_vals = set(cleaned_df["AttritionFlag"].unique())
        assert unique_vals.issubset({0, 1}), f"AttritionFlag should be 0/1, got {unique_vals}"

    def test_attrition_flag_dtype(self, cleaned_df):
        assert pd.api.types.is_integer_dtype(cleaned_df["AttritionFlag"])

    def test_attrition_flag_matches_attrition(self, cleaned_df):
        if "Attrition" in cleaned_df.columns:
            yes_rows = cleaned_df["Attrition"] == "Yes"
            assert (cleaned_df.loc[yes_rows, "AttritionFlag"] == 1).all()
            assert (cleaned_df.loc[~yes_rows, "AttritionFlag"] == 0).all()


# ---------------------------------------------------------------------------
# test_overtime_binary_encoding
# ---------------------------------------------------------------------------
class TestOvertimeBinaryEncoding:
    def test_overtime_is_binary(self, cleaned_df):
        unique_vals = set(cleaned_df["OverTime"].unique())
        assert unique_vals.issubset({0, 1}), f"OverTime should be 0/1, got {unique_vals}"

    def test_overtime_dtype(self, cleaned_df):
        assert pd.api.types.is_numeric_dtype(cleaned_df["OverTime"])

    def test_overtime_no_nulls(self, cleaned_df):
        assert cleaned_df["OverTime"].isnull().sum() == 0


# ---------------------------------------------------------------------------
# test_no_negative_income
# ---------------------------------------------------------------------------
class TestNoNegativeIncome:
    def test_monthly_income_non_negative(self, cleaned_df):
        assert (cleaned_df["MonthlyIncome"] >= 0).all(), "MonthlyIncome should have no negative values"

    def test_monthly_income_within_bounds(self, cleaned_df):
        assert cleaned_df["MonthlyIncome"].max() <= 210000, "MonthlyIncome exceeds max cap"
        assert cleaned_df["MonthlyIncome"].min() >= 0


# ---------------------------------------------------------------------------
# test_satisfaction_range_valid
# ---------------------------------------------------------------------------
class TestSatisfactionRangeValid:
    SAT_COLS = ["JobSatisfaction", "EnvironmentSatisfaction",
                "RelationshipSatisfaction", "WorkLifeBalance"]

    def test_satisfaction_min(self, cleaned_df):
        for col in self.SAT_COLS:
            assert cleaned_df[col].min() >= 1, f"{col} min should be >= 1"

    def test_satisfaction_max(self, cleaned_df):
        for col in self.SAT_COLS:
            assert cleaned_df[col].max() <= 4, f"{col} max should be <= 4"

    def test_satisfaction_integer(self, cleaned_df):
        for col in self.SAT_COLS:
            assert pd.api.types.is_integer_dtype(cleaned_df[col]), \
                f"{col} should be integer dtype"


# ---------------------------------------------------------------------------
# test_risk_score_range
# ---------------------------------------------------------------------------
class TestRiskScoreRange:
    def test_risk_score_exists(self, featured_df):
        assert "AttritionRiskScore" in featured_df.columns

    def test_risk_score_min(self, featured_df):
        assert featured_df["AttritionRiskScore"].min() >= 0

    def test_risk_score_max(self, featured_df):
        assert featured_df["AttritionRiskScore"].max() <= 100

    def test_risk_category_exists(self, featured_df):
        assert "RiskCategory" in featured_df.columns

    def test_risk_category_values(self, featured_df):
        valid = {"Low Risk", "Medium Risk", "High Risk"}
        actual = set(featured_df["RiskCategory"].astype(str).unique())
        # All values should be in valid set (NaN becomes "nan" — ok to exclude)
        unexpected = actual - valid - {"nan"}
        assert not unexpected, f"Unexpected RiskCategory values: {unexpected}"


# ---------------------------------------------------------------------------
# test_cleaning_report_generated
# ---------------------------------------------------------------------------
class TestCleaningReportGenerated:
    def test_report_is_dict(self, raw_df, cleaned_df):
        cleaner = DataCleaner()
        cleaner._imputed_columns = []
        cleaner._outlier_columns = ["MonthlyIncome"]
        report = cleaner.generate_cleaning_report(raw_df, cleaned_df)
        assert isinstance(report, dict)

    def test_report_has_required_keys(self, raw_df, cleaned_df):
        cleaner = DataCleaner()
        cleaner._imputed_columns = []
        cleaner._outlier_columns = []
        report = cleaner.generate_cleaning_report(raw_df, cleaned_df)
        required_keys = [
            "rows_before", "rows_after", "rows_removed",
            "columns_before", "columns_after", "columns_dropped",
            "nulls_before", "nulls_after", "nulls_fixed",
            "imputed_columns", "outlier_columns_capped",
        ]
        for key in required_keys:
            assert key in report, f"Report missing key: '{key}'"

    def test_rows_removed_non_negative(self, raw_df, cleaned_df):
        cleaner = DataCleaner()
        cleaner._imputed_columns = []
        cleaner._outlier_columns = []
        report = cleaner.generate_cleaning_report(raw_df, cleaned_df)
        assert report["rows_removed"] >= 0

    def test_columns_dropped_list(self, raw_df, cleaned_df):
        cleaner = DataCleaner()
        cleaner._imputed_columns = []
        cleaner._outlier_columns = []
        report = cleaner.generate_cleaning_report(raw_df, cleaned_df)
        assert isinstance(report["columns_dropped"], list)
        assert len(report["columns_dropped"]) >= 4  # at least 4 useless columns dropped
