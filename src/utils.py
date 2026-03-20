from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import json
import random

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
STATISTICS_OUTPUT_DIR = OUTPUTS_DIR / "statistics"


FEATURE_COLUMNS = [
    "ear",
    "blink_count",
    "blink_rate_per_min",
    "eye_closure_duration_sec",
    "gaze_horizontal",
    "gaze_vertical",
    "pupil_size",
    "fixation_stability",
]

CLASS_NAME_MAP = {
    0: "Low",
    1: "Medium",
    2: "High",
}


@dataclass
class InsightThresholds:
    high_blink_rate: float = 24.0
    unstable_gaze_variance: float = 60.0
    focused_ear_min: float = 0.24
    low_ear_threshold: float = 0.19


def ensure_project_dirs() -> None:
    """Create all expected project directories if they do not exist."""
    for path in [
        DATA_RAW_DIR,
        DATA_PROCESSED_DIR,
        MODELS_DIR,
        OUTPUTS_DIR,
        STATISTICS_OUTPUT_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)


def write_json(path: Path, data: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)


def minmax_scale(series: pd.Series) -> pd.Series:
    value_min = float(series.min())
    value_max = float(series.max())
    if np.isclose(value_max, value_min):
        return pd.Series(np.zeros(len(series)), index=series.index)
    return (series - value_min) / (value_max - value_min)


def fatigue_class_name(class_id: int) -> str:
    return CLASS_NAME_MAP.get(int(class_id), "Unknown")


def class_score_range(class_id: int) -> Tuple[int, int]:
    class_id = int(class_id)
    if class_id == 0:
        return 0, 30
    if class_id == 1:
        return 30, 70
    return 70, 100


def fatigue_score_from_prediction(class_id: int, proba: Optional[np.ndarray] = None) -> float:
    """Convert class or class probability into a 0-100 fatigue score."""
    low, high = class_score_range(class_id)

    if proba is None:
        return float((low + high) / 2.0)

    proba = np.asarray(proba, dtype=float)
    proba = proba / max(float(proba.sum()), 1e-8)

    expected_class = float(np.dot(proba, np.arange(len(proba))))
    probability_score = (expected_class / max(len(proba) - 1, 1)) * 100.0

    confidence = float(np.max(proba))
    range_score = low + (high - low) * confidence

    blended_score = 0.65 * probability_score + 0.35 * range_score
    return float(np.clip(blended_score, 0.0, 100.0))


def zone_state_from_score(score: float) -> str:
    if score < 35:
        return "Focus Zone"
    if score < 70:
        return "Transition Zone"
    return "Fatigue Risk Zone"


def generate_insights(
    blink_rate: float,
    fixation_stability: float,
    ear: float,
    thresholds: Optional[InsightThresholds] = None,
) -> List[str]:
    """Generate human-readable insights from recent eye behavior."""
    t = thresholds or InsightThresholds()
    insights: List[str] = []

    if blink_rate > t.high_blink_rate:
        insights.append("High blink rate detected -> possible fatigue.")
        insights.append("Fatigue increasing.")
    else:
        insights.append("Blink rate is within the expected range.")

    if fixation_stability > t.unstable_gaze_variance:
        insights.append("Gaze is unstable -> low concentration.")
    else:
        insights.append("Stable gaze -> high focus.")

    if ear >= t.focused_ear_min:
        insights.append("EAR stable -> focused state.")
    elif ear <= t.low_ear_threshold:
        insights.append("Low eye openness observed -> potential fatigue.")

    return insights


def generate_synthetic_features(
    num_samples: int = 3600,
    fps: float = 30.0,
    seed: int = 42,
) -> pd.DataFrame:
    """Create synthetic eye-tracking data when a real dataset or video is unavailable."""
    seed_everything(seed)

    class_probabilities = [0.4, 0.35, 0.25]
    class_ids = np.random.choice([0, 1, 2], size=num_samples, p=class_probabilities)

    blink_prob_map = {0: 0.0045, 1: 0.010, 2: 0.018}
    ear_base_map = {0: 0.29, 1: 0.24, 2: 0.20}
    gaze_noise_map = {0: 1.2, 1: 2.6, 2: 4.1}
    fixation_map = {0: 20.0, 1: 48.0, 2: 90.0}
    pupil_base_map = {0: 7.1, 1: 6.6, 2: 6.1}

    rows: List[Dict] = []
    blink_count = 0
    closed_frames_remaining = 0
    closed_frame_streak = 0

    gaze_x = 0.0
    gaze_y = 0.0

    for frame_id in range(num_samples):
        class_id = int(class_ids[frame_id])
        timestamp_sec = frame_id / fps

        if closed_frames_remaining == 0 and np.random.rand() < blink_prob_map[class_id]:
            blink_count += 1
            closed_frames_remaining = np.random.randint(2, 8)

        is_closed = closed_frames_remaining > 0
        if is_closed:
            closed_frames_remaining -= 1
            closed_frame_streak += 1
            ear = np.clip(np.random.normal(0.12, 0.015), 0.08, 0.18)
        else:
            closed_frame_streak = 0
            ear = np.clip(np.random.normal(ear_base_map[class_id], 0.018), 0.12, 0.36)

        blink_rate_per_min = blink_count / max(timestamp_sec / 60.0, 1e-6)
        eye_closure_duration_sec = closed_frame_streak / fps

        gaze_x = 0.75 * gaze_x + np.random.normal(0, gaze_noise_map[class_id])
        gaze_y = 0.75 * gaze_y + np.random.normal(0, gaze_noise_map[class_id] * 0.8)

        pupil_size = np.clip(np.random.normal(pupil_base_map[class_id], 0.45), 4.8, 8.5)
        fixation_stability = np.clip(
            np.random.normal(fixation_map[class_id], 10.0),
            1.0,
            220.0,
        )

        rows.append(
            {
                "timestamp_sec": timestamp_sec,
                "frame_id": frame_id,
                "ear": float(ear),
                "blink_count": int(blink_count),
                "blink_rate_per_min": float(blink_rate_per_min),
                "eye_closure_duration_sec": float(eye_closure_duration_sec),
                "gaze_horizontal": float(gaze_x),
                "gaze_vertical": float(gaze_y),
                "pupil_size": float(pupil_size),
                "fixation_stability": float(fixation_stability),
            }
        )

    return pd.DataFrame(rows)


def save_dataframe(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
