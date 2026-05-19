"""
Feature Engineering module for HR Attrition Analysis.
Creates derived features: satisfaction scores, engagement scores,
risk scores, tenure bands, income bands, and ML-ready encodings.
"""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.preprocessing import LabelEncoder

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


class FeatureEngineer:
    """Creates derived features for attrition modeling and analysis.

    Args:
        config_path: Path to YAML configuration file.
    """

    def __init__(self, config_path: str = "config/config.yaml") -> None:
        self.config = _load_config(config_path)
        self.logger = logging.getLogger(self.__class__.__name__)
        self._label_encoders: dict = {}

    # ------------------------------------------------------------------
    # Derived score features
    # ------------------------------------------------------------------

    def create_satisfaction_score(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute weighted overall satisfaction score and category.

        Score = JobSatisfaction×0.40 + EnvironmentSatisfaction×0.30
                + RelationshipSatisfaction×0.30

        Args:
            df: Input DataFrame.

        Returns:
            DataFrame with OverallSatisfactionScore and SatisfactionCategory added.
        """
        w = self.config["feature_engineering"]["satisfaction_weights"]
        df["OverallSatisfactionScore"] = (
            df["JobSatisfaction"] * w["JobSatisfaction"]
            + df["EnvironmentSatisfaction"] * w["EnvironmentSatisfaction"]
            + df["RelationshipSatisfaction"] * w["RelationshipSatisfaction"]
        ).round(2)

        df["SatisfactionCategory"] = pd.cut(
            df["OverallSatisfactionScore"],
            bins=[0, 1.5, 2.5, 3.5, 4.0],
            labels=["Very Low", "Low", "Medium", "High"],
            include_lowest=True,
        )
        self.logger.info("Created OverallSatisfactionScore and SatisfactionCategory.")
        return df

    def create_engagement_score(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute employee engagement score and category.

        Engagement = (JobInvolvement + WorkLifeBalance + JobSatisfaction) / 3

        Args:
            df: Input DataFrame.

        Returns:
            DataFrame with EngagementScore and EngagementCategory added.
        """
        df["EngagementScore"] = (
            (df["JobInvolvement"] + df["WorkLifeBalance"] + df["JobSatisfaction"]) / 3
        ).round(2)

        df["EngagementCategory"] = pd.cut(
            df["EngagementScore"],
            bins=[0, 1.5, 2.5, 3.2, 4.0],
            labels=["Disengaged", "Neutral", "Engaged", "Highly Engaged"],
            include_lowest=True,
        )
        self.logger.info("Created EngagementScore and EngagementCategory.")
        return df

    def create_risk_score(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute rule-based attrition risk score (0-100) and category.

        Points:
            OverTime=Yes: +20, JobSatisfaction=1: +15, WLB=1: +15,
            YearsSinceLastPromotion>5: +10, DistanceFromHome>20: +10,
            NumCompaniesWorked>5: +10, Age<30: +10,
            BusinessTravel=Travel_Frequently: +10

        Args:
            df: Input DataFrame.

        Returns:
            DataFrame with AttritionRiskScore and RiskCategory added.
        """
        w = self.config["feature_engineering"]["risk_score_weights"]
        score = pd.Series(np.zeros(len(df)), index=df.index)

        ot_col = df["OverTime"] if pd.api.types.is_numeric_dtype(df["OverTime"]) else (df["OverTime"] == "Yes").astype(int)
        score += (ot_col == 1).astype(int) * w["overtime_yes"]
        score += (df["JobSatisfaction"] == 1).astype(int) * w["job_sat_1"]
        score += (df["WorkLifeBalance"] == 1).astype(int) * w["wlb_1"]
        score += (df["YearsSinceLastPromotion"] > 5).astype(int) * w["years_no_promo_gt_5"]
        score += (df["DistanceFromHome"] > 20).astype(int) * w["distance_gt_20"]
        score += (df["NumCompaniesWorked"] > 5).astype(int) * w["num_companies_gt_5"]
        score += (df["Age"] < 30).astype(int) * w["age_lt_30"]

        bt = df["BusinessTravel"].astype(str)
        score += (bt == "Travel_Frequently").astype(int) * w["travel_frequently"]

        df["AttritionRiskScore"] = score.clip(0, 100).astype(int)
        df["RiskCategory"] = pd.cut(
            df["AttritionRiskScore"],
            bins=[-1, 29, 60, 100],
            labels=["Low Risk", "Medium Risk", "High Risk"],
        )
        self.logger.info("Created AttritionRiskScore and RiskCategory.")
        return df

    def create_tenure_bands(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create tenure band labels based on YearsAtCompany.

        Args:
            df: Input DataFrame.

        Returns:
            DataFrame with TenureBand column added.
        """
        df["TenureBand"] = pd.cut(
            df["YearsAtCompany"],
            bins=[-1, 2, 5, 10, 20, 100],
            labels=["New (0-2)", "Early Career (3-5)", "Mid Career (6-10)",
                    "Senior (11-20)", "Veteran (20+)"],
        )
        self.logger.info("Created TenureBand.")
        return df

    def create_income_bands(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create income band labels based on MonthlyIncome quintiles.

        Args:
            df: Input DataFrame.

        Returns:
            DataFrame with IncomeBand column added.
        """
        labels = self.config["feature_engineering"]["income_bands"]
        df["IncomeBand"] = pd.qcut(
            df["MonthlyIncome"],
            q=5,
            labels=labels,
            duplicates="drop",
        )
        self.logger.info("Created IncomeBand.")
        return df

    def create_career_growth_index(self, df: pd.DataFrame) -> pd.DataFrame:
        """Compute career growth index and category.

        Growth = YearsAtCompany / (YearsSinceLastPromotion + 1)

        Args:
            df: Input DataFrame.

        Returns:
            DataFrame with CareerGrowthIndex and GrowthCategory added.
        """
        df["CareerGrowthIndex"] = (
            df["YearsAtCompany"] / (df["YearsSinceLastPromotion"] + 1)
        ).round(2)

        df["GrowthCategory"] = pd.cut(
            df["CareerGrowthIndex"],
            bins=[-0.01, 1.0, 2.0, 4.0, 999],
            labels=["Stagnant", "Moderate", "Growing", "Fast Track"],
        )
        self.logger.info("Created CareerGrowthIndex and GrowthCategory.")
        return df

    def encode_categoricals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Label-encode all object/categorical columns for ML use.

        Stores encoders in self._label_encoders for inverse transform.

        Args:
            df: Input DataFrame.

        Returns:
            DataFrame with categorical columns label-encoded.
        """
        cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
        for col in cat_cols:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str))
            self._label_encoders[col] = le
        self.logger.info(f"Label-encoded {len(cat_cols)} categorical columns: {cat_cols}")
        return df

    def get_feature_importance_ready_df(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a numeric-only DataFrame ready for ML model input.

        Drops the raw Attrition text column if present.

        Args:
            df: Input DataFrame (should already be encoded).

        Returns:
            Numeric-only DataFrame.
        """
        drop_cols = ["Attrition"]
        df_ml = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")
        df_ml = df_ml.select_dtypes(include=[np.number])
        self.logger.info(f"ML-ready DataFrame shape: {df_ml.shape}")
        return df_ml

    def run_pipeline(self, df: pd.DataFrame, encode: bool = False) -> pd.DataFrame:
        """Run all feature engineering steps in sequence.

        Args:
            df: Cleaned input DataFrame.
            encode: If True, also label-encode categoricals.

        Returns:
            Feature-engineered DataFrame.
        """
        self.logger.info("Starting feature engineering pipeline...")
        df = self.create_satisfaction_score(df)
        df = self.create_engagement_score(df)
        df = self.create_risk_score(df)
        df = self.create_tenure_bands(df)
        df = self.create_income_bands(df)
        df = self.create_career_growth_index(df)
        if encode:
            df = self.encode_categoricals(df)
        self.logger.info(f"Feature engineering complete. Final shape: {df.shape}")
        return df


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent.parent))
    from src.data_loader import DataLoader
    from src.data_cleaner import DataCleaner

    loader = DataLoader()
    raw = loader.load_raw_data()
    cleaner = DataCleaner()
    cleaned = cleaner.run_pipeline(raw.copy())

    fe = FeatureEngineer()
    featured = fe.run_pipeline(cleaned.copy())

    out = Path("data/processed/featured_data.csv")
    featured.to_csv(out, index=False)
    print(f"\nFeatured data saved to {out}")
    print(f"Shape: {featured.shape}")
    new_cols = [c for c in featured.columns if c not in cleaned.columns]
    print(f"New features created: {new_cols}")
