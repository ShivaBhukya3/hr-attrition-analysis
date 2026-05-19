"""
Data Cleaner module for HR Attrition Analysis.
Handles deduplication, missing value imputation, type fixing, and outlier treatment.
"""

import logging
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s — %(name)s — %(levelname)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def _load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


class DataCleaner:
    """Cleans raw HR attrition data through a multi-step pipeline.

    Args:
        config_path: Path to the YAML configuration file.
    """

    def __init__(self, config_path: str = "config/config.yaml") -> None:
        self.config = _load_config(config_path)
        self.logger = logging.getLogger(self.__class__.__name__)
        self._imputed_columns: List[str] = []
        self._outlier_columns: List[str] = []

    # ------------------------------------------------------------------
    # Pipeline steps
    # ------------------------------------------------------------------

    def remove_duplicates(self, df: pd.DataFrame) -> pd.DataFrame:
        """Remove exact duplicate rows.

        Args:
            df: Input DataFrame.

        Returns:
            DataFrame with duplicates removed.
        """
        before = len(df)
        df = df.drop_duplicates().reset_index(drop=True)
        removed = before - len(df)
        self.logger.info(f"Duplicates removed: {removed}")
        return df

    def drop_useless_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Drop constant-value and identifier columns that add no signal.

        Drops: EmployeeCount, Over18, StandardHours, EmployeeID.

        Args:
            df: Input DataFrame.

        Returns:
            DataFrame with useless columns dropped.
        """
        cols_to_drop = [
            c for c in self.config["data"]["columns_to_drop"] if c in df.columns
        ]
        df = df.drop(columns=cols_to_drop)
        self.logger.info(f"Dropped columns: {cols_to_drop}")
        return df

    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """Impute missing values: median for numeric, mode for categorical.

        Args:
            df: Input DataFrame.

        Returns:
            DataFrame with no missing values.
        """
        self._imputed_columns = []
        for col in df.columns:
            n_missing = df[col].isna().sum()
            if n_missing == 0:
                continue
            if pd.api.types.is_numeric_dtype(df[col]):
                fill_val = df[col].median()
                strategy = "median"
            else:
                fill_val = df[col].mode()[0]
                strategy = "mode"
            df[col] = df[col].fillna(fill_val)
            self._imputed_columns.append(col)
            self.logger.info(
                f"Imputed '{col}' ({n_missing} nulls) with {strategy} = {fill_val}"
            )
        if not self._imputed_columns:
            self.logger.info("No missing values found — no imputation needed.")
        return df

    def fix_data_types(self, df: pd.DataFrame) -> pd.DataFrame:
        """Fix data types: encode binary columns, cast satisfaction columns.

        Converts:
        - Attrition Yes/No → AttritionFlag (1/0)
        - OverTime Yes/No → 1/0
        - BusinessTravel → ordered categorical
        - Satisfaction columns → int

        Args:
            df: Input DataFrame.

        Returns:
            DataFrame with corrected data types.
        """
        # Binary encode Attrition
        if "Attrition" in df.columns:
            df["AttritionFlag"] = (df["Attrition"] == "Yes").astype(int)
            self.logger.info("Created AttritionFlag (1=Yes, 0=No) from Attrition.")

        # Binary encode OverTime
        if "OverTime" in df.columns:
            df["OverTime"] = (df["OverTime"] == "Yes").astype(int)
            self.logger.info("Encoded OverTime: Yes=1, No=0.")

        # Ordered category for BusinessTravel
        if "BusinessTravel" in df.columns:
            travel_order = self.config["business_travel_order"]
            df["BusinessTravel"] = pd.Categorical(
                df["BusinessTravel"], categories=travel_order, ordered=True
            )
            self.logger.info("BusinessTravel converted to ordered categorical.")

        # Cast satisfaction/rating columns to int
        sat_cols = self.config["data"]["satisfaction_columns"]
        for col in sat_cols:
            if col in df.columns:
                df[col] = df[col].astype(int)
        self.logger.info(f"Cast to int: {sat_cols}")

        return df

    def remove_outliers(self, df: pd.DataFrame) -> pd.DataFrame:
        """Cap outliers using IQR for MonthlyIncome and hard caps elsewhere.

        Args:
            df: Input DataFrame.

        Returns:
            DataFrame with outliers capped.
        """
        self._outlier_columns = []

        # IQR cap for MonthlyIncome
        if "MonthlyIncome" in df.columns:
            q1 = df["MonthlyIncome"].quantile(0.25)
            q3 = df["MonthlyIncome"].quantile(0.75)
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            n_before = ((df["MonthlyIncome"] < lower) | (df["MonthlyIncome"] > upper)).sum()
            df["MonthlyIncome"] = df["MonthlyIncome"].clip(lower=lower, upper=upper)
            self._outlier_columns.append("MonthlyIncome")
            self.logger.info(
                f"MonthlyIncome IQR cap [{lower:.0f}, {upper:.0f}] — {n_before} values capped."
            )

        # Hard cap for TotalWorkingYears
        if "TotalWorkingYears" in df.columns:
            n = (df["TotalWorkingYears"] > 45).sum()
            df["TotalWorkingYears"] = df["TotalWorkingYears"].clip(upper=45)
            if n:
                self._outlier_columns.append("TotalWorkingYears")
            self.logger.info(f"TotalWorkingYears capped at 45 — {n} values capped.")

        # Hard cap for YearsAtCompany
        if "YearsAtCompany" in df.columns:
            n = (df["YearsAtCompany"] > 40).sum()
            df["YearsAtCompany"] = df["YearsAtCompany"].clip(upper=40)
            if n:
                self._outlier_columns.append("YearsAtCompany")
            self.logger.info(f"YearsAtCompany capped at 40 — {n} values capped.")

        return df

    def validate_ranges(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clip rating columns to valid ranges and flag out-of-range values.

        Args:
            df: Input DataFrame.

        Returns:
            DataFrame with values clipped to valid ranges.
        """
        rating_cols = self.config["data"]["rating_columns"]
        for col in rating_cols:
            if col in df.columns:
                n = ((df[col] < 1) | (df[col] > 4)).sum()
                df[col] = df[col].clip(1, 4)
                if n:
                    self.logger.warning(f"'{col}': clipped {n} out-of-range values to [1, 4].")

        if "JobLevel" in df.columns:
            n = ((df["JobLevel"] < 1) | (df["JobLevel"] > 5)).sum()
            df["JobLevel"] = df["JobLevel"].clip(1, 5)
            if n:
                self.logger.warning(f"JobLevel: clipped {n} values to [1, 5].")

        if "Age" in df.columns:
            n = ((df["Age"] < 18) | (df["Age"] > 65)).sum()
            df["Age"] = df["Age"].clip(18, 65)
            if n:
                self.logger.warning(f"Age: clipped {n} values to [18, 65].")

        self.logger.info("Range validation complete.")
        return df

    def generate_cleaning_report(
        self, before_df: pd.DataFrame, after_df: pd.DataFrame
    ) -> Dict:
        """Generate a summary report comparing before and after cleaning.

        Args:
            before_df: DataFrame before cleaning.
            after_df: DataFrame after cleaning.

        Returns:
            Dictionary with cleaning statistics.
        """
        report = {
            "rows_before": len(before_df),
            "rows_after": len(after_df),
            "rows_removed": len(before_df) - len(after_df),
            "columns_before": len(before_df.columns),
            "columns_after": len(after_df.columns),
            "columns_dropped": list(
                set(before_df.columns) - set(after_df.columns)
            ),
            "columns_added": list(
                set(after_df.columns) - set(before_df.columns)
            ),
            "nulls_before": int(before_df.isnull().sum().sum()),
            "nulls_after": int(after_df.isnull().sum().sum()),
            "nulls_fixed": int(before_df.isnull().sum().sum() - after_df.isnull().sum().sum()),
            "imputed_columns": self._imputed_columns,
            "outlier_columns_capped": self._outlier_columns,
            "data_types_changed": {
                col: str(after_df[col].dtype)
                for col in after_df.columns
                if col in before_df.columns and before_df[col].dtype != after_df[col].dtype
            },
        }
        return report

    def run_pipeline(self, df: pd.DataFrame) -> pd.DataFrame:
        """Execute the full cleaning pipeline in sequence.

        Args:
            df: Raw input DataFrame.

        Returns:
            Fully cleaned DataFrame.
        """
        self.logger.info("Starting data cleaning pipeline...")
        df = self.remove_duplicates(df)
        df = self.drop_useless_columns(df)
        df = self.handle_missing_values(df)
        df = self.fix_data_types(df)
        df = self.remove_outliers(df)
        df = self.validate_ranges(df)
        self.logger.info(f"Cleaning pipeline complete. Final shape: {df.shape}")
        return df


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from src.data_loader import DataLoader

    loader = DataLoader()
    raw = loader.load_raw_data()
    cleaner = DataCleaner()
    cleaned = cleaner.run_pipeline(raw.copy())
    report = cleaner.generate_cleaning_report(raw, cleaned)
    print("\n=== Cleaning Report ===")
    for k, v in report.items():
        print(f"  {k}: {v}")
    out = Path("data/processed/cleaned_data.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(out, index=False)
    print(f"\nCleaned data saved to {out}")
