from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

FEATURES: List[str] = [
    "OverallQual",
    "GrLivArea",
    "GarageCars",
    "YearBuilt",
    "TotalBsmtSF",
    "1stFlrSF",
    "BsmtFinSF1",
    "2ndFlrSF",
]
TARGET = "SalePrice"


class HousePriceModel:
    def __init__(self, data_path: Path) -> None:
        self.data_path = data_path
        self.model: Pipeline | None = None
        self.train_rows: int = 0
        self._fit()

    def _fit(self) -> None:
        if not self.data_path.exists():
            raise FileNotFoundError(f"Training file not found: {self.data_path}")

        df = pd.read_csv(self.data_path)
        df = df.dropna(subset=[TARGET]).copy()

        missing_features = [c for c in FEATURES if c not in df.columns]
        if missing_features:
            raise ValueError(f"Missing required features in train.csv: {missing_features}")

        # Keep only required model columns and coerce to numeric to avoid bad inputs.
        model_df = df[FEATURES + [TARGET]].copy()
        for col in FEATURES + [TARGET]:
            model_df[col] = pd.to_numeric(model_df[col], errors="coerce")
        model_df = model_df.dropna(subset=[TARGET])

        X = model_df[FEATURES].copy()
        y = model_df[TARGET].astype(float).copy()

        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "num",
                    Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))]),
                    FEATURES,
                )
            ]
        )

        regressor = RandomForestRegressor(
            random_state=42,
            n_estimators=500,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=2,
            max_features=0.5,
            n_jobs=-1,
        )

        self.model = Pipeline(
            steps=[("preprocessor", preprocessor), ("model", regressor)]
        )
        self.model.fit(X, y)
        self.train_rows = len(X)

    def predict_one(self, payload: Dict[str, float]) -> float:
        if self.model is None:
            raise RuntimeError("Model is not initialized")

        row = {f: float(payload[f]) for f in FEATURES}
        x_input = pd.DataFrame([row], columns=FEATURES)
        pred = float(self.model.predict(x_input)[0])
        return max(pred, 0.0)

    def model_info(self) -> Dict[str, object]:
        if self.model is None:
            return {"status": "uninitialized"}

        reg = self.model.named_steps["model"]
        importances = dict(
            sorted(
                zip(FEATURES, reg.feature_importances_),
                key=lambda t: t[1],
                reverse=True,
            )
        )
        return {
            "status": "ready",
            "features": FEATURES,
            "training_rows": self.train_rows,
            "feature_importance": importances,
        }
