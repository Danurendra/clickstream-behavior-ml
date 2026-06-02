"""
Train multiple high_engagement prediction models and save them.

This script trains a pipeline for the top 3 models from the baseline results
and saves each as a separate .joblib file.

Run:
    python scripts/07_train_high_engagement_model.py

Outputs:
    models/{model_name}_pipeline.joblib (for each model)
    reports/tables/high_engagement_model_metrics.csv (for all trained models)
"""

from __future__ import annotations

from pathlib import Path
import sys
import time

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.evaluation import evaluate_binary_classifier


DATA_PATH = Path("data/processed/session_level_dataset.csv")
BASELINE_RESULTS = Path("reports/tables/classification_baseline_results.csv")
MODELS_DIR = Path("models")
METRICS_PATH = Path("reports/tables/high_engagement_model_metrics.csv")

TARGET = "high_engagement"
LEAKAGE_DROP = ["total_clicks", "max_order"]
TOP_N_MODELS = 3  # Train and save top 3 models

MODEL_FACTORY = {
    "logistic_regression": lambda: LogisticRegression(max_iter=1000, random_state=42),
    "random_forest": lambda: RandomForestClassifier(
        n_estimators=200, random_state=42, n_jobs=-1
    ),
    "gradient_boosting": lambda: GradientBoostingClassifier(random_state=42),
}


def get_feature_groups(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    return numeric_cols, categorical_cols


def build_preprocessor(numeric_cols: list[str], categorical_cols: list[str]) -> ColumnTransformer:
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ],
        remainder="drop",
    )


def get_models_to_train() -> dict[str, object]:
    """Selects top N models from baseline results."""
    default_models = {
        "random_forest": MODEL_FACTORY["random_forest"](),
        "gradient_boosting": MODEL_FACTORY["gradient_boosting"](),
    }

    if not BASELINE_RESULTS.exists():
        print("Baseline results not found. Using default models.")
        return default_models

    results = pd.read_csv(BASELINE_RESULTS)
    subset = results[results["target"] == TARGET]
    if subset.empty:
        print(f"No baseline results for target '{TARGET}'. Using default models.")
        return default_models

    top_models_df = subset.sort_values(by="f1_score", ascending=False).head(TOP_N_MODELS)
    
    models_to_train = {}
    for model_name in top_models_df["model"]:
        if model_name in MODEL_FACTORY:
            models_to_train[model_name] = MODEL_FACTORY[model_name]()
    
    if not models_to_train:
        print("No matching models found in factory. Using default models.")
        return default_models

    return models_to_train


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Processed dataset not found. Run: python scripts/02_feature_engineering.py"
        )

    df = pd.read_csv(DATA_PATH)
    if TARGET not in df.columns:
        raise ValueError(f"Target column missing: {TARGET}")

    y = df[TARGET]
    if y.nunique() < 2:
        raise ValueError("Target has only one class. Revisit target definition.")

    drop_cols = ["session_id", TARGET] + LEAKAGE_DROP
    feature_df = df.drop(columns=[col for col in drop_cols if col in df.columns])

    numeric_cols, categorical_cols = get_feature_groups(feature_df)
    if not numeric_cols and not categorical_cols:
        raise ValueError("No usable features for training.")

    X_train, X_test, y_train, y_test = train_test_split(
        feature_df, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = build_preprocessor(numeric_cols, categorical_cols)
    models_to_train = get_models_to_train()
    
    all_metrics = []

    print(f"Found {len(models_to_train)} models to train: {list(models_to_train.keys())}")

    for model_name, model in models_to_train.items():
        print(f"\n--- Training {model_name} ---")
        pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", model)])

        start_time = time.perf_counter()
        pipeline.fit(X_train, y_train)
        train_time = time.perf_counter() - start_time

        y_pred = pipeline.predict(X_test)
        y_score = None
        if hasattr(pipeline, "predict_proba"):
            proba = pipeline.predict_proba(X_test)
            if proba.shape[1] > 1:
                y_score = proba[:, 1]
        elif hasattr(pipeline, "decision_function"):
            y_score = pipeline.decision_function(X_test)

        metrics = evaluate_binary_classifier(y_test, y_pred, y_score)
        metrics.update(
            {
                "model": model_name,
                "target": TARGET,
                "train_time_sec": round(train_time, 4),
                "train_size": len(X_train),
                "test_size": len(X_test),
            }
        )
        all_metrics.append(metrics)

        # Save the pipeline
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        model_path = MODELS_DIR / f"{model_name}_pipeline.joblib"
        joblib.dump(pipeline, model_path)
        print(f"✅ Model saved to {model_path}")

    # Save all metrics to a single file
    metrics_df = pd.DataFrame(all_metrics)
    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(METRICS_PATH, index=False)
    print(f"\n✅ All model metrics saved to {METRICS_PATH}")


if __name__ == "__main__":
    main()
