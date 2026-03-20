from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import argparse

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None

if __package__ is None or __package__ == "":
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.preprocessing import preprocess_and_split
from src.utils import (
    DATA_PROCESSED_DIR,
    FEATURE_COLUMNS,
    MODELS_DIR,
    OUTPUTS_DIR,
    ensure_project_dirs,
    fatigue_class_name,
    fatigue_score_from_prediction,
    save_dataframe,
    write_json,
    zone_state_from_score,
)


def _probabilities_from_model(model, features: pd.DataFrame, predictions: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(features)
        if probs.shape[1] == 3:
            return probs

        full_probs = np.zeros((len(features), 3), dtype=float)
        classes = getattr(model, "classes_", np.arange(probs.shape[1]))
        for idx, class_id in enumerate(classes):
            full_probs[:, int(class_id)] = probs[:, idx]
        return full_probs

    fallback = np.zeros((len(features), 3), dtype=float)
    for idx, pred in enumerate(predictions.astype(int)):
        fallback[idx, pred] = 1.0
    return fallback


def _evaluate_model(name: str, model, x_test: pd.DataFrame, y_test: pd.Series) -> Tuple[Dict, np.ndarray, np.ndarray]:
    y_pred = model.predict(x_test)
    y_pred = np.asarray(y_pred).astype(int)
    y_proba = _probabilities_from_model(model, x_test, y_pred)

    metrics = {
        "model": name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
        "recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
        "f1_score": f1_score(y_test, y_pred, average="weighted", zero_division=0),
        "rmse": float(np.sqrt(mean_squared_error(y_test, y_pred))),
        "mae": mean_absolute_error(y_test, y_pred),
        "r2_score": r2_score(y_test, y_pred),
    }
    return metrics, y_pred, y_proba


def train_models(
    train_csv: Path = DATA_PROCESSED_DIR / "train.csv",
    test_csv: Path = DATA_PROCESSED_DIR / "test.csv",
) -> Dict[str, Path]:
    ensure_project_dirs()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    train_csv = Path(train_csv)
    test_csv = Path(test_csv)

    if not train_csv.exists() or not test_csv.exists():
        preprocess_and_split(DATA_PROCESSED_DIR / "features.csv")

    train_df = pd.read_csv(train_csv)
    test_df = pd.read_csv(test_csv)

    x_train = train_df[FEATURE_COLUMNS]
    y_train = train_df["fatigue_label"].astype(int)
    x_test = test_df[FEATURE_COLUMNS]
    y_test = test_df["fatigue_label"].astype(int)

    models: Dict[str, object] = {
        "LogisticRegression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=600,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=350,
            random_state=42,
            class_weight="balanced",
        ),
    }

    if XGBClassifier is not None:
        models["XGBoost"] = XGBClassifier(
            objective="multi:softprob",
            num_class=3,
            n_estimators=300,
            learning_rate=0.05,
            max_depth=4,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="mlogloss",
            random_state=42,
        )

    all_metrics: List[Dict] = []
    model_outputs: Dict[str, Dict] = {}

    for model_name, model in models.items():
        model.fit(x_train, y_train)
        metrics, y_pred, y_proba = _evaluate_model(model_name, model, x_test, y_test)
        all_metrics.append(metrics)
        model_outputs[model_name] = {
            "model": model,
            "pred": y_pred,
            "proba": y_proba,
            "metrics": metrics,
        }

    metrics_df = pd.DataFrame(all_metrics).sort_values(["f1_score", "accuracy"], ascending=False)

    best_model_name = metrics_df.iloc[0]["model"]
    best_payload = model_outputs[best_model_name]
    best_model = best_payload["model"]
    best_pred = best_payload["pred"]
    best_proba = best_payload["proba"]

    score_values = [
        fatigue_score_from_prediction(pred_class, proba)
        for pred_class, proba in zip(best_pred, best_proba)
    ]

    predictions_df = pd.DataFrame(
        {
            "y_true": y_test.values,
            "y_pred": best_pred,
            "predicted_class": [fatigue_class_name(c) for c in best_pred],
            "fatigue_score": score_values,
            "zone_state": [zone_state_from_score(score) for score in score_values],
            "prob_low": best_proba[:, 0],
            "prob_medium": best_proba[:, 1],
            "prob_high": best_proba[:, 2],
        }
    )

    model_path = MODELS_DIR / "fatigue_model.pkl"
    model_bundle = {
        "model_name": best_model_name,
        "model": best_model,
        "feature_columns": FEATURE_COLUMNS,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "metrics": best_payload["metrics"],
    }
    joblib.dump(model_bundle, model_path)

    metrics_path = OUTPUTS_DIR / "model_metrics.csv"
    predictions_path = OUTPUTS_DIR / "predictions.csv"
    summary_path = OUTPUTS_DIR / "model_summary.json"

    save_dataframe(metrics_df, metrics_path)
    save_dataframe(predictions_df, predictions_path)

    write_json(
        summary_path,
        {
            "best_model": best_model_name,
            "all_models_ranked": metrics_df.to_dict(orient="records"),
            "model_path": str(model_path),
            "predictions_path": str(predictions_path),
        },
    )

    return {
        "model_path": model_path,
        "metrics_path": metrics_path,
        "predictions_path": predictions_path,
        "summary_path": summary_path,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train fatigue classification models.")
    parser.add_argument(
        "--train",
        type=str,
        default=str(DATA_PROCESSED_DIR / "train.csv"),
        help="Path to train CSV.",
    )
    parser.add_argument(
        "--test",
        type=str,
        default=str(DATA_PROCESSED_DIR / "test.csv"),
        help="Path to test CSV.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs = train_models(Path(args.train), Path(args.test))

    print("Model training complete:")
    for key, value in outputs.items():
        print(f"  - {key}: {value}")


if __name__ == "__main__":
    main()
