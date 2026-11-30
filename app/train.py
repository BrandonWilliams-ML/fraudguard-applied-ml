from __future__ import annotations

import json
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from xgboost import XGBClassifier

from app.config import (
    DATA_PATH,
    FEATURE_COLUMNS,
    MLFLOW_TRACKING_URI,
    MODEL_PATH,
    TARGET_COLUMN,
)


def load_and_validate_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Download Kaggle's creditcard.csv "
            "and place it at data/creditcard.csv (or set DATA_PATH)."
        )

    df = pd.read_csv(path)
    required = set(FEATURE_COLUMNS + [TARGET_COLUMN])
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    df = df[FEATURE_COLUMNS + [TARGET_COLUMN]].copy()
    if df.isna().any().any():
        raise ValueError("Dataset contains missing values; investigate before training.")
    if not set(df[TARGET_COLUMN].unique()).issubset({0, 1}):
        raise ValueError("Class must contain only binary labels 0 and 1.")
    if df[TARGET_COLUMN].nunique() != 2:
        raise ValueError("Both classes must be present.")
    if not np.isfinite(df[FEATURE_COLUMNS].to_numpy(dtype=float)).all():
        raise ValueError("Features contain non-finite values.")

    return df.sort_values("Time").reset_index(drop=True)


def chronological_split(df: pd.DataFrame):
    n = len(df)
    train_end = int(n * 0.70)
    valid_end = int(n * 0.85)
    train = df.iloc[:train_end]
    valid = df.iloc[train_end:valid_end]
    test = df.iloc[valid_end:]

    for name, part in (("train", train), ("validation", valid), ("test", test)):
        if part[TARGET_COLUMN].nunique() != 2:
            raise ValueError(
                f"The chronological {name} split does not contain both classes. "
                "Inspect the time distribution and revise the split strategy explicitly."
            )
    return train, valid, test


def choose_threshold(y_true, probabilities) -> float:
    # Evaluate a fixed grid on validation only; test labels never choose the threshold.
    thresholds = np.linspace(0.01, 0.99, 99)
    scores = [
        fbeta_score(y_true, probabilities >= threshold, beta=2, zero_division=0)
        for threshold in thresholds
    ]
    best_index = int(np.argmax(scores))
    return float(thresholds[best_index])


def evaluate(y_true, probabilities, threshold: float) -> dict:
    predictions = (probabilities >= threshold).astype(int)
    return {
        "pr_auc": float(average_precision_score(y_true, probabilities)),
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "recall": float(recall_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions, zero_division=0)),
        "f2": float(fbeta_score(y_true, predictions, beta=2, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, predictions).tolist(),
        "classification_report": classification_report(
            y_true, predictions, output_dict=True, zero_division=0
        ),
    }


def train() -> dict:
    df = load_and_validate_data(DATA_PATH)
    train_df, valid_df, test_df = chronological_split(df)

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df[TARGET_COLUMN]
    X_valid = valid_df[FEATURE_COLUMNS]
    y_valid = valid_df[TARGET_COLUMN]
    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df[TARGET_COLUMN]

    positives = int(y_train.sum())
    negatives = int(len(y_train) - positives)
    if positives == 0:
        raise ValueError("Training partition contains no fraud examples.")

    scale_pos_weight = negatives / positives
    model = XGBClassifier(
        n_estimators=500,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=2,
        reg_lambda=2.0,
        scale_pos_weight=scale_pos_weight,
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        random_state=42,
        n_jobs=-1,
    )

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment("fraudguard-credit-card-fraud")

    with mlflow.start_run():
        model.fit(X_train, y_train)

        validation_probabilities = model.predict_proba(X_valid)[:, 1]
        threshold = choose_threshold(y_valid, validation_probabilities)

        # The test partition is used only after the model and threshold are fixed.
        test_probabilities = model.predict_proba(X_test)[:, 1]
        metrics = evaluate(y_test, test_probabilities, threshold)

        mlflow.log_params({
            "model": "XGBClassifier",
            "n_estimators": 500,
            "max_depth": 4,
            "learning_rate": 0.05,
            "scale_pos_weight": scale_pos_weight,
            "split_strategy": "chronological_70_15_15",
            "threshold_selection": "validation_f2",
            "selected_threshold": threshold,
        })
        mlflow.log_metrics({
            key: value for key, value in metrics.items()
            if isinstance(value, (int, float))
        })
        mlflow.log_dict(metrics["confusion_matrix"], "confusion_matrix.json")

        artifact = {
            "model": model,
            "threshold": threshold,
            "feature_columns": FEATURE_COLUMNS,
            "metrics": metrics,
            "training_metadata": {
                "dataset_rows": len(df),
                "train_rows": len(train_df),
                "validation_rows": len(valid_df),
                "test_rows": len(test_df),
                "train_fraud_count": positives,
                "train_legitimate_count": negatives,
                "scale_pos_weight": scale_pos_weight,
                "split_strategy": "chronological_70_15_15",
            },
        }
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(artifact, MODEL_PATH)
        mlflow.log_artifact(str(MODEL_PATH))

    summary = {
        "model_path": str(MODEL_PATH),
        "threshold": threshold,
        "split_counts": {
            "train": len(train_df),
            "validation": len(valid_df),
            "test": len(test_df),
        },
        "test_metrics": metrics,
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    train()
