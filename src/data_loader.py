"""
Data Loader module for HR Attrition Analysis.
Handles loading, validation, and summarization of HR datasets.
"""

import logging
import sys
from pathlib import Path
from typing import Dict, Optional

import pandas as pd
import yaml

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s — %(name)s — %(levelname)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def _load_config(config_path: str = "config/config.yaml") -> dict:
    """Load YAML configuration file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


class DataLoader:
    """Loads and validates HR attrition datasets from disk.

    Args:
        config_path: Path to the YAML configuration file.
    """

    def __init__(self, config_path: str = "config/config.yaml") -> None:
        self.config = _load_config(config_path)
        self.logger = logging.getLogger(self.__class__.__name__)

    # ------------------------------------------------------------------
    # Public methods
    # ------------------------------------------------------------------

    def load_raw_data(self) -> pd.DataFrame:
        """Load the raw HR attrition CSV from disk.

        Returns:
            Raw DataFrame as loaded from CSV.

        Raises:
            FileNotFoundError: If the raw data file does not exist.
            ValueError: If the loaded file is empty.
        """
        path = Path(self.config["paths"]["raw_data"])
        self.logger.info(f"Loading raw data from: {path}")
        try:
            df = pd.read_csv(path)
        except FileNotFoundError:
            self.logger.error(f"Raw data file not found: {path}")
            raise
        if df.empty:
            raise ValueError(f"Loaded dataframe from {path} is empty.")
        self.logger.info(f"Raw data loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")
        return df

    def load_processed_data(self, kind: str = "cleaned") -> pd.DataFrame:
        """Load a processed dataset (cleaned or featured).

        Args:
            kind: Either 'cleaned' or 'featured'.

        Returns:
            Processed DataFrame.
        """
        key = "cleaned_data" if kind == "cleaned" else "featured_data"
        path = Path(self.config["paths"][key])
        self.logger.info(f"Loading {kind} data from: {path}")
        try:
            df = pd.read_csv(path)
        except FileNotFoundError:
            self.logger.error(f"Processed file not found: {path}. Run the pipeline first.")
            raise
        self.logger.info(f"Processed data loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")
        return df

    def validate_schema(self, df: pd.DataFrame) -> bool:
        """Validate that required columns exist and data quality is acceptable.

        Args:
            df: DataFrame to validate.

        Returns:
            True if validation passes, False otherwise.
        """
        required = self.config["data"]["required_columns"]
        missing = [c for c in required if c not in df.columns]
        if missing:
            self.logger.warning(f"Missing required columns: {missing}")
            return False

        empty_cols = [c for c in df.columns if df[c].isna().all()]
        if empty_cols:
            self.logger.warning(f"Completely empty columns found: {empty_cols}")
            return False

        numeric_cols = self.config["data"]["numeric_columns"]
        for col in numeric_cols:
            if col in df.columns and not pd.api.types.is_numeric_dtype(df[col]):
                self.logger.warning(f"Column '{col}' expected numeric, got {df[col].dtype}")
                return False

        self.logger.info("Schema validation passed.")
        return True

    def get_data_summary(self, df: pd.DataFrame) -> Dict:
        """Return a structured summary dictionary for the dataset.

        Args:
            df: DataFrame to summarize.

        Returns:
            Dictionary containing shape, dtypes, null counts,
            attrition rate, and department counts.
        """
        target = self.config["data"]["target_column"]
        attrition_rate: Optional[float] = None
        if target in df.columns:
            if pd.api.types.is_numeric_dtype(df[target]):
                attrition_rate = float(df[target].mean())
            else:
                attrition_rate = float((df[target] == "Yes").mean())

        dept_counts: Dict = {}
        if "Department" in df.columns:
            dept_counts = df["Department"].value_counts().to_dict()

        summary = {
            "shape": df.shape,
            "n_rows": df.shape[0],
            "n_columns": df.shape[1],
            "dtypes": df.dtypes.astype(str).to_dict(),
            "null_counts": df.isnull().sum().to_dict(),
            "null_percent": (df.isnull().mean() * 100).round(2).to_dict(),
            "attrition_rate": attrition_rate,
            "department_counts": dept_counts,
            "numeric_describe": df.describe().to_dict(),
        }
        return summary

    def log_data_info(self, df: pd.DataFrame) -> None:
        """Log key dataset information using the logging module.

        Args:
            df: DataFrame to log information about.
        """
        summary = self.get_data_summary(df)
        self.logger.info("=" * 60)
        self.logger.info("DATASET SUMMARY")
        self.logger.info("=" * 60)
        self.logger.info(f"Shape          : {summary['shape']}")
        self.logger.info(f"Total rows     : {summary['n_rows']:,}")
        self.logger.info(f"Total columns  : {summary['n_columns']}")
        if summary["attrition_rate"] is not None:
            self.logger.info(f"Attrition rate : {summary['attrition_rate']:.1%}")

        null_cols = {k: v for k, v in summary["null_counts"].items() if v > 0}
        if null_cols:
            self.logger.info(f"Columns with nulls: {null_cols}")
        else:
            self.logger.info("No null values found.")

        if summary["department_counts"]:
            self.logger.info(f"Department counts: {summary['department_counts']}")
        self.logger.info("=" * 60)


# ---------------------------------------------------------------------------
# Quick smoke test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    loader = DataLoader()
    df = loader.load_raw_data()
    loader.log_data_info(df)
    print(f"Schema valid: {loader.validate_schema(df)}")
