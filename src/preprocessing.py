from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import argparse

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

if __package__ is None or __package__ == "":
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.utils import (
    CLASS_NAME_MAP,
    DATA_PROCESSED_DIR,
    FEATURE_COLUMNS,
    MODELS_DIR,
    ensure_project_dirs,
    fatigue_class_name,
    generate_synthetic_features,
    minmax_scale,
    save_dataframe,
    write_json,
)


def _clean_numeric_columns(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned[FEATURE_COLUMNS] = cleaned[FEATURE_COLUMNS].replace([np.inf, -np.inf], np.nan)
    cleaned[FEATURE_COLUMNS] = cleaned[FEATURE_COLUMNS].interpolate(limit_direction="both")

    medians = cleaned[FEATURE_COLUMNS].median(numeric_only=True)
    cleaned[FEATURE_COLUMNS] = cleaned[FEATURE_COLUMNS].fillna(medians)
    cleaned[FEATURE_COLUMNS] = cleaned[FEATURE_COLUMNS].fillna(0.0)
    return cleaned


def create_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Create fatigue labels when not provided in source data."""
    labeled = df.copy()

    if "fatigue_label" in labeled.columns:
        labeled["fatigue_label"] = labeled["fatigue_label"].astype(int).clip(0, 2)
        labeled["fatigue_class"] = labeled["fatigue_label"].map(CLASS_NAME_MAP)
        return labeled

    blink_norm = minmax_scale(labeled["blink_rate_per_min"])
    low_openness_norm = minmax_scale(1.0 - labeled["ear"])
    closure_norm = minmax_scale(labeled["eye_closure_duration_sec"])
    instability_norm = minmax_scale(labeled["fixation_stability"])

    labeled["fatigue_index"] = (
        0.40 * blink_norm
        + 0.30 * low_openness_norm
        + 0.20 * closure_norm
        + 0.10 * instability_norm
    )

    low_q = float(labeled["fatigue_index"].quantile(0.33))
    high_q = float(labeled["fatigue_index"].quantile(0.66))

    labeled["fatigue_label"] = 1
    labeled.loc[labeled["fatigue_index"] <= low_q, "fatigue_label"] = 0
    labeled.loc[labeled["fatigue_index"] > high_q, "fatigue_label"] = 2

    labeled["fatigue_label"] = labeled["fatigue_label"].astype(int)
    labeled["fatigue_class"] = labeled["fatigue_label"].map(fatigue_class_name)
    return labeled


def preprocess_and_split(
    input_csv: Path = DATA_PROCESSED_DIR / "features.csv",
    test_size: float = 0.2,
    random_state: int = 42,
) -> Dict[str, pd.DataFrame]:
    ensure_project_dirs()

    input_csv = Path(input_csv)
    if not input_csv.exists():
        synthetic_df = generate_synthetic_features(num_samples=3600, seed=random_state)
        save_dataframe(synthetic_df, input_csv)

    df = pd.read_csv(input_csv)

    missing_columns = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ValueError(f"Missing required feature columns: {missing_columns}")

    df = _clean_numeric_columns(df)
    df = create_labels(df)

    scaler = StandardScaler()
    scaled_values = scaler.fit_transform(df[FEATURE_COLUMNS])
    scaled_df = pd.DataFrame(scaled_values, columns=[f"scaled_{c}" for c in FEATURE_COLUMNS])
    df = pd.concat([df.reset_index(drop=True), scaled_df.reset_index(drop=True)], axis=1)

    stratify_values = df["fatigue_label"] if df["fatigue_label"].nunique() > 1 else None
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_values,
    )

    model_dataset_path = DATA_PROCESSED_DIR / "model_dataset.csv"
    train_path = DATA_PROCESSED_DIR / "train.csv"
    test_path = DATA_PROCESSED_DIR / "test.csv"
    scaler_path = MODELS_DIR / "preprocessing_scaler.pkl"
    metadata_path = MODELS_DIR / "preprocessing_metadata.json"

    save_dataframe(df, model_dataset_path)
    save_dataframe(train_df, train_path)
    save_dataframe(test_df, test_path)
    joblib.dump(scaler, scaler_path)

    write_json(
        metadata_path,
        {
            "feature_columns": FEATURE_COLUMNS,
            "scaled_columns": [f"scaled_{c}" for c in FEATURE_COLUMNS],
            "label_mapping": CLASS_NAME_MAP,
            "test_size": test_size,
            "random_state": random_state,
        },
    )

    return {
        "model_dataset": df,
        "train": train_df,
        "test": test_df,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess extracted eye features.")
    parser.add_argument(
        "--input",
        type=str,
        default=str(DATA_PROCESSED_DIR / "features.csv"),
        help="Input feature CSV path.",
    )
    parser.add_argument("--test-size", type=float, default=0.2, help="Test split ratio.")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    outputs = preprocess_and_split(
        input_csv=Path(args.input),
        test_size=args.test_size,
        random_state=args.random_state,
    )

    print(f"Saved processed dataset: {DATA_PROCESSED_DIR / 'model_dataset.csv'}")
    print(f"Train rows: {len(outputs['train'])}, Test rows: {len(outputs['test'])}")


if __name__ == "__main__":
    main()
