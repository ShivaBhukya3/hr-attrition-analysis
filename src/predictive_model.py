"""
Predictive Model module for HR Attrition Analysis.
Trains, evaluates, and deploys attrition prediction models.
"""

import logging
import sys
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import yaml
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s — %(name)s — %(levelname)s — %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)


def _load_config(config_path: str = "config/config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


class AttritionPredictor:
    """Trains and evaluates multiple classifiers to predict employee attrition.

    Args:
        config_path: Path to YAML configuration file.
    """

    def __init__(self, config_path: str = "config/config.yaml") -> None:
        self.config = _load_config(config_path)
        self.logger = logging.getLogger(self.__class__.__name__)
        self.scaler = StandardScaler()
        self.feature_names: List[str] = []
        self.best_model = None
        self.best_model_name: str = ""

    # ------------------------------------------------------------------
    # Data preparation
    # ------------------------------------------------------------------

    def prepare_data(
        self, df: pd.DataFrame
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Split data into train/test and apply SMOTE to handle class imbalance.

        Args:
            df: Feature-engineered numeric DataFrame including AttritionFlag.

        Returns:
            Tuple of (X_train_res, X_test, y_train_res, y_test) as numpy arrays.
        """
        cfg = self.config["model"]
        target = "AttritionFlag"

        # Drop non-predictive and leakage columns
        drop_cols = ["Attrition", "AttritionFlag", "AttritionRiskScore", "RiskCategory"]
        feature_cols = [
            c for c in df.select_dtypes(include=[np.number]).columns
            if c not in drop_cols
        ]
        # Also drop encoded ordinal bands that are category codes
        self.feature_names = feature_cols

        X = df[feature_cols].values
        y = df[target].values

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=cfg["test_size"],
            random_state=cfg["random_state"],
            stratify=y,
        )

        self.logger.info(
            f"Train: {len(X_train):,} | Test: {len(X_test):,} | "
            f"Attrition rate train: {y_train.mean():.1%}"
        )

        # Scale
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)

        # SMOTE for class imbalance
        smote = SMOTE(random_state=cfg["smote_random_state"])
        X_train_res, y_train_res = smote.fit_resample(X_train_scaled, y_train)
        self.logger.info(
            f"After SMOTE — Train: {len(X_train_res):,} | "
            f"Attrition rate: {y_train_res.mean():.1%}"
        )

        return X_train_res, X_test_scaled, y_train_res, y_test

    # ------------------------------------------------------------------
    # Model training
    # ------------------------------------------------------------------

    def train_models(
        self, X_train: np.ndarray, y_train: np.ndarray
    ) -> Dict:
        """Train Logistic Regression, Random Forest, XGBoost, Decision Tree.

        Args:
            X_train: Scaled, SMOTE-resampled training features.
            y_train: Training labels.

        Returns:
            Dictionary of {model_name: fitted_model}.
        """
        cfg = self.config["model"]
        models = {}

        self.logger.info("Training Logistic Regression...")
        lr_cfg = cfg["logistic_regression"]
        models["Logistic Regression"] = LogisticRegression(
            max_iter=lr_cfg["max_iter"],
            random_state=lr_cfg["random_state"],
            C=lr_cfg["C"],
        ).fit(X_train, y_train)

        self.logger.info("Training Random Forest...")
        rf_cfg = cfg["random_forest"]
        models["Random Forest"] = RandomForestClassifier(
            n_estimators=rf_cfg["n_estimators"],
            max_depth=rf_cfg["max_depth"],
            random_state=rf_cfg["random_state"],
            n_jobs=-1,
        ).fit(X_train, y_train)

        self.logger.info("Training XGBoost...")
        try:
            from xgboost import XGBClassifier
            xgb_cfg = cfg["xgboost"]
            models["XGBoost"] = XGBClassifier(
                n_estimators=xgb_cfg["n_estimators"],
                max_depth=xgb_cfg["max_depth"],
                learning_rate=xgb_cfg["learning_rate"],
                random_state=xgb_cfg["random_state"],
                use_label_encoder=False,
                eval_metric="logloss",
                verbosity=0,
            ).fit(X_train, y_train)
        except ImportError:
            self.logger.warning("XGBoost not installed — skipping.")

        self.logger.info("Training Decision Tree...")
        dt_cfg = cfg["decision_tree"]
        models["Decision Tree"] = DecisionTreeClassifier(
            max_depth=dt_cfg["max_depth"],
            random_state=dt_cfg["random_state"],
            min_samples_split=dt_cfg["min_samples_split"],
        ).fit(X_train, y_train)

        self.logger.info(f"Trained {len(models)} models.")
        return models

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate_models(
        self, models: Dict, X_test: np.ndarray, y_test: np.ndarray
    ) -> pd.DataFrame:
        """Evaluate all models and return a comparison DataFrame.

        Args:
            models: Dictionary of {name: model}.
            X_test: Scaled test features.
            y_test: True test labels.

        Returns:
            DataFrame with Accuracy, Precision, Recall, F1, AUC-ROC per model.
        """
        rows = []
        for name, model in models.items():
            y_pred = model.predict(X_test)
            y_prob = (
                model.predict_proba(X_test)[:, 1]
                if hasattr(model, "predict_proba")
                else y_pred
            )
            rows.append({
                "Model": name,
                "Accuracy": round(accuracy_score(y_test, y_pred) * 100, 2),
                "Precision": round(precision_score(y_test, y_pred, zero_division=0) * 100, 2),
                "Recall": round(recall_score(y_test, y_pred, zero_division=0) * 100, 2),
                "F1_Score": round(f1_score(y_test, y_pred, zero_division=0) * 100, 2),
                "AUC_ROC": round(roc_auc_score(y_test, y_prob) * 100, 2),
            })
        df_eval = pd.DataFrame(rows).sort_values("F1_Score", ascending=False).reset_index(drop=True)
        self.logger.info(f"\n{df_eval.to_string(index=False)}")
        return df_eval

    def get_best_model(self, evaluation_df: pd.DataFrame, models: Dict):
        """Select the model with the highest F1-Score.

        Args:
            evaluation_df: Output of evaluate_models().
            models: Dictionary of trained models.

        Returns:
            The best fitted model object.
        """
        best_name = evaluation_df.iloc[0]["Model"]
        self.best_model = models[best_name]
        self.best_model_name = best_name
        self.logger.info(f"Best model: {best_name} (F1: {evaluation_df.iloc[0]['F1_Score']}%)")
        return self.best_model

    def get_feature_importance(
        self, model, feature_names: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """Extract feature importance from tree-based or linear models.

        Args:
            model: Fitted model with feature_importances_ or coef_ attribute.
            feature_names: Column names matching model's input.

        Returns:
            DataFrame with Feature, Importance, sorted descending (top 20).
        """
        names = feature_names or self.feature_names
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
        elif hasattr(model, "coef_"):
            importances = np.abs(model.coef_[0])
        else:
            self.logger.warning("Model has no feature importance attribute.")
            return pd.DataFrame(columns=["Feature", "Importance"])

        df_imp = (
            pd.DataFrame({"Feature": names, "Importance": importances})
            .sort_values("Importance", ascending=False)
            .head(20)
            .reset_index(drop=True)
        )
        df_imp["Importance"] = df_imp["Importance"].round(4)
        return df_imp

    def save_model(self, model, path: Optional[str] = None) -> None:
        """Serialize the model to disk using joblib.

        Args:
            model: Fitted model to save.
            path: Destination file path. Defaults to config value.
        """
        save_path = Path(path or self.config["paths"]["model_output"])
        save_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, save_path)
        self.logger.info(f"Model saved to {save_path}")

    def predict_attrition_risk(
        self, employee_data: Dict, model=None
    ) -> Dict:
        """Predict attrition risk for a single employee record.

        Args:
            employee_data: Dictionary of feature name → value pairs.
            model: Model to use. Defaults to self.best_model.

        Returns:
            Dictionary with probability, risk_category, and top_risk_factors.
        """
        mdl = model or self.best_model
        if mdl is None:
            raise RuntimeError("No trained model available. Call train_models first.")

        row = pd.DataFrame([employee_data])
        # Align columns
        for col in self.feature_names:
            if col not in row.columns:
                row[col] = 0
        row = row[self.feature_names]
        row_scaled = self.scaler.transform(row.values)

        prob = float(mdl.predict_proba(row_scaled)[0, 1])
        if prob < 0.30:
            category = "Low"
            color = "green"
        elif prob < 0.60:
            category = "Medium"
            color = "orange"
        else:
            category = "High"
            color = "red"

        # Identify top risk factors by feature importance × feature value
        if hasattr(mdl, "feature_importances_"):
            importances = mdl.feature_importances_
        elif hasattr(mdl, "coef_"):
            importances = np.abs(mdl.coef_[0])
        else:
            importances = np.ones(len(self.feature_names))

        feat_scores = {
            name: float(val * imp)
            for name, val, imp in zip(self.feature_names, row_scaled[0], importances)
        }
        top_factors = sorted(feat_scores, key=feat_scores.get, reverse=True)[:3]

        return {
            "attrition_probability_pct": round(prob * 100, 1),
            "risk_category": category,
            "risk_color": color,
            "risk_score_0_100": min(int(prob * 100), 100),
            "top_risk_factors": top_factors,
        }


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
    cleaned = DataCleaner().run_pipeline(raw.copy())
    featured = FeatureEngineer().run_pipeline(cleaned.copy())

    predictor = AttritionPredictor()
    X_train, X_test, y_train, y_test = predictor.prepare_data(featured)
    models = predictor.train_models(X_train, y_train)
    eval_df = predictor.evaluate_models(models, X_test, y_test)
    print("\n=== Model Comparison ===")
    print(eval_df.to_string(index=False))

    best = predictor.get_best_model(eval_df, models)
    predictor.save_model(best)

    imp_df = predictor.get_feature_importance(best)
    print("\n=== Top Feature Importances ===")
    print(imp_df.head(10).to_string(index=False))
