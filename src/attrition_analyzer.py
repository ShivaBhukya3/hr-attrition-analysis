"""
Attrition Analyzer module for HR Attrition Analysis.
Provides comprehensive attrition analysis across multiple dimensions.
"""

import logging
import sys
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s — %(name)s — %(levelname)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)


def _load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


class AttritionAnalyzer:
    """Analyzes employee attrition patterns across multiple workforce dimensions.

    Args:
        config_path: Path to YAML configuration file.
    """

    def __init__(self, config_path: str = "config/config.yaml") -> None:
        self.config = _load_config(config_path)
        self.logger = logging.getLogger(self.__class__.__name__)
        self.benchmark = self.config["company"]["industry_benchmark_attrition"]

    def _get_flag(self, df: pd.DataFrame) -> pd.Series:
        """Return the binary attrition flag series."""
        if "AttritionFlag" in df.columns:
            return df["AttritionFlag"]
        if "Attrition" in df.columns:
            return (df["Attrition"] == "Yes").astype(int)
        raise KeyError("No attrition column found in DataFrame.")

    # ------------------------------------------------------------------
    # Analysis methods
    # ------------------------------------------------------------------

    def overall_attrition_rate(self, df: pd.DataFrame) -> Dict:
        """Compute overall attrition KPIs vs industry benchmark.

        Args:
            df: Featured DataFrame.

        Returns:
            Dictionary with total employees, attritors, rate,
            benchmark, and delta vs benchmark.
        """
        flag = self._get_flag(df)
        total = len(df)
        attritors = int(flag.sum())
        rate = float(flag.mean())
        delta = rate - self.benchmark
        result = {
            "total_employees": total,
            "attritors": attritors,
            "retained": total - attritors,
            "attrition_rate_pct": round(rate * 100, 2),
            "industry_benchmark_pct": round(self.benchmark * 100, 2),
            "vs_benchmark_pct": round(delta * 100, 2),
            "status": "Above Benchmark" if delta > 0 else "Below Benchmark",
        }
        self.logger.info(
            f"Overall attrition: {rate:.1%} (benchmark: {self.benchmark:.1%})"
        )
        return result

    def attrition_by_department(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute attrition count and rate by department.

        Args:
            df: Featured DataFrame.

        Returns:
            DataFrame with Department, Total, Attritors, RetentionRate, AttritionRate_pct.
        """
        flag = self._get_flag(df)
        result = (
            df.assign(AttritionFlag=flag)
            .groupby("Department")
            .agg(
                Total=("AttritionFlag", "count"),
                Attritors=("AttritionFlag", "sum"),
            )
            .reset_index()
        )
        result["AttritionRate_pct"] = (result["Attritors"] / result["Total"] * 100).round(2)
        result["RetentionRate_pct"] = (100 - result["AttritionRate_pct"]).round(2)
        return result.sort_values("AttritionRate_pct", ascending=False).reset_index(drop=True)

    def attrition_by_jobrole(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute attrition count and rate by job role.

        Args:
            df: Featured DataFrame.

        Returns:
            DataFrame with JobRole, Total, Attritors, AttritionRate_pct.
        """
        flag = self._get_flag(df)
        result = (
            df.assign(AttritionFlag=flag)
            .groupby("JobRole")
            .agg(Total=("AttritionFlag", "count"), Attritors=("AttritionFlag", "sum"))
            .reset_index()
        )
        result["AttritionRate_pct"] = (result["Attritors"] / result["Total"] * 100).round(2)
        return result.sort_values("AttritionRate_pct", ascending=False).reset_index(drop=True)

    def attrition_by_age_group(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute attrition rate by age band.

        Bands: <25, 25-35, 35-45, 45-55, 55+

        Args:
            df: Featured DataFrame.

        Returns:
            DataFrame with AgeGroup, Total, Attritors, AttritionRate_pct.
        """
        flag = self._get_flag(df)
        age_bins = [0, 24, 34, 44, 54, 100]
        age_labels = ["<25", "25-34", "35-44", "45-54", "55+"]
        tmp = df.assign(
            AttritionFlag=flag,
            AgeGroup=pd.cut(df["Age"], bins=age_bins, labels=age_labels),
        )
        result = (
            tmp.groupby("AgeGroup", observed=True)
            .agg(Total=("AttritionFlag", "count"), Attritors=("AttritionFlag", "sum"))
            .reset_index()
        )
        result["AttritionRate_pct"] = (result["Attritors"] / result["Total"] * 100).round(2)
        return result

    def attrition_by_satisfaction(self, df: pd.DataFrame) -> pd.DataFrame:
        """Cross-tab attrition rate by job satisfaction level (1-4).

        Args:
            df: Featured DataFrame.

        Returns:
            DataFrame with JobSatisfaction, Total, Attritors, AttritionRate_pct.
        """
        flag = self._get_flag(df)
        result = (
            df.assign(AttritionFlag=flag)
            .groupby("JobSatisfaction")
            .agg(Total=("AttritionFlag", "count"), Attritors=("AttritionFlag", "sum"))
            .reset_index()
        )
        result["AttritionRate_pct"] = (result["Attritors"] / result["Total"] * 100).round(2)
        labels = {1: "Low", 2: "Medium", 3: "High", 4: "Very High"}
        result["SatisfactionLabel"] = result["JobSatisfaction"].map(labels)
        return result

    def attrition_by_overtime(self, df: pd.DataFrame) -> Dict:
        """Compare attrition rates for OverTime Yes vs No employees.

        Args:
            df: Featured DataFrame.

        Returns:
            Dictionary with overtime_yes_rate, overtime_no_rate, and multiplier.
        """
        flag = self._get_flag(df)
        tmp = df.assign(AttritionFlag=flag)

        ot_col = tmp["OverTime"]
        if pd.api.types.is_numeric_dtype(ot_col):
            yes_mask = ot_col == 1
        else:
            yes_mask = ot_col == "Yes"

        yes_rate = float(tmp.loc[yes_mask, "AttritionFlag"].mean())
        no_rate = float(tmp.loc[~yes_mask, "AttritionFlag"].mean())
        multiplier = round(yes_rate / no_rate, 2) if no_rate > 0 else float("inf")

        return {
            "overtime_yes_attrition_pct": round(yes_rate * 100, 2),
            "overtime_no_attrition_pct": round(no_rate * 100, 2),
            "multiplier": multiplier,
            "insight": (
                f"Employees working OverTime leave {multiplier}x more often "
                f"({yes_rate:.1%} vs {no_rate:.1%})"
            ),
        }

    def attrition_by_income_band(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute attrition rate by income band.

        Args:
            df: Featured DataFrame.

        Returns:
            DataFrame with IncomeBand, Total, Attritors, AttritionRate_pct.
        """
        flag = self._get_flag(df)
        if "IncomeBand" not in df.columns:
            labels = self.config["feature_engineering"]["income_bands"]
            df = df.copy()
            df["IncomeBand"] = pd.qcut(df["MonthlyIncome"], q=5, labels=labels, duplicates="drop")

        result = (
            df.assign(AttritionFlag=flag)
            .groupby("IncomeBand", observed=True)
            .agg(Total=("AttritionFlag", "count"), Attritors=("AttritionFlag", "sum"))
            .reset_index()
        )
        result["AttritionRate_pct"] = (result["Attritors"] / result["Total"] * 100).round(2)
        return result

    def attrition_by_travel(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute attrition rate by business travel frequency.

        Args:
            df: Featured DataFrame.

        Returns:
            DataFrame with BusinessTravel, Total, Attritors, AttritionRate_pct.
        """
        flag = self._get_flag(df)
        result = (
            df.assign(AttritionFlag=flag)
            .groupby("BusinessTravel", observed=True)
            .agg(Total=("AttritionFlag", "count"), Attritors=("AttritionFlag", "sum"))
            .reset_index()
        )
        result["AttritionRate_pct"] = (result["Attritors"] / result["Total"] * 100).round(2)
        result["BusinessTravel"] = result["BusinessTravel"].astype(str)
        return result.sort_values("AttritionRate_pct", ascending=False).reset_index(drop=True)

    def key_drivers_analysis(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute Pearson correlation of numeric features with AttritionFlag.

        Args:
            df: Featured DataFrame.

        Returns:
            Top 15 features sorted by absolute correlation with attrition.
        """
        flag = self._get_flag(df)
        tmp = df.select_dtypes(include=[np.number]).copy()
        tmp["AttritionFlag"] = flag
        corr = tmp.corr()["AttritionFlag"].drop("AttritionFlag", errors="ignore")
        result = (
            corr.abs()
            .sort_values(ascending=False)
            .head(15)
            .reset_index()
        )
        result.columns = ["Feature", "AbsCorrelation"]
        result["Correlation"] = corr[result["Feature"]].values.round(4)
        result["Direction"] = result["Correlation"].apply(
            lambda x: "Increases Attrition" if x > 0 else "Decreases Attrition"
        )
        return result

    def generate_attrition_profile(self, df: pd.DataFrame) -> Dict:
        """Build a profile of the typical employee who leaves.

        Args:
            df: Featured DataFrame.

        Returns:
            Dictionary describing the typical leaver profile.
        """
        flag = self._get_flag(df)
        leavers = df[flag == 1]

        ot_col = leavers["OverTime"]
        if pd.api.types.is_numeric_dtype(ot_col):
            ot_pct = float(ot_col.mean() * 100)
        else:
            ot_pct = float((ot_col == "Yes").mean() * 100)

        profile = {
            "total_leavers": len(leavers),
            "most_common_department": leavers["Department"].mode()[0],
            "most_common_role": leavers["JobRole"].mode()[0],
            "most_common_education_field": leavers["EducationField"].mode()[0],
            "avg_age": round(float(leavers["Age"].mean()), 1),
            "avg_monthly_income_inr": round(float(leavers["MonthlyIncome"].mean()), 0),
            "avg_job_satisfaction": round(float(leavers["JobSatisfaction"].mean()), 2),
            "avg_tenure_years": round(float(leavers["YearsAtCompany"].mean()), 1),
            "avg_years_since_promotion": round(float(leavers["YearsSinceLastPromotion"].mean()), 1),
            "overtime_pct": round(ot_pct, 1),
            "most_common_marital_status": leavers["MaritalStatus"].mode()[0],
            "avg_work_life_balance": round(float(leavers["WorkLifeBalance"].mean()), 2),
            "most_common_travel": leavers["BusinessTravel"].astype(str).mode()[0],
        }
        return profile


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from src.data_loader import DataLoader
    from src.data_cleaner import DataCleaner
    from src.feature_engineering import FeatureEngineer

    loader = DataLoader()
    raw = loader.load_raw_data()
    cleaner = DataCleaner()
    cleaned = cleaner.run_pipeline(raw.copy())
    fe = FeatureEngineer()
    featured = fe.run_pipeline(cleaned.copy())

    analyzer = AttritionAnalyzer()
    print("\n=== Overall Attrition ===")
    print(analyzer.overall_attrition_rate(featured))
    print("\n=== By Department ===")
    print(analyzer.attrition_by_department(featured))
    print("\n=== OverTime Impact ===")
    print(analyzer.attrition_by_overtime(featured))
    print("\n=== Key Drivers ===")
    print(analyzer.key_drivers_analysis(featured))
    print("\n=== Leaver Profile ===")
    print(analyzer.generate_attrition_profile(featured))
