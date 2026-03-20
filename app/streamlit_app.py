from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
import streamlit as st

if __package__ is None or __package__ == "":
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.feature_extraction import extract_features
from src.modeling import train_models
from src.preprocessing import preprocess_and_split
from src.statistics import run_statistical_analysis
from src.utils import (
    DATA_PROCESSED_DIR,
    FEATURE_COLUMNS,
    MODELS_DIR,
    OUTPUTS_DIR,
    ensure_project_dirs,
    fatigue_class_name,
    fatigue_score_from_prediction,
    generate_insights,
    save_dataframe,
    zone_state_from_score,
)


MODEL_PATH = MODELS_DIR / "fatigue_model.pkl"


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Space Grotesk', sans-serif;
        }

        .stApp {
            background: radial-gradient(circle at 10% 10%, #fff8e1 0%, #f6f9ff 45%, #eef7f2 100%);
        }

        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2rem;
        }

        .metric-card {
            border: 1px solid rgba(25, 25, 25, 0.12);
            border-radius: 18px;
            padding: 0.9rem 1rem;
            background: rgba(255, 255, 255, 0.78);
            box-shadow: 0 8px 24px rgba(30, 60, 90, 0.08);
        }

        .section-title {
            margin-top: 0.6rem;
            font-weight: 700;
            font-size: 1.05rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def load_model_bundle(model_path: Path = MODEL_PATH) -> Optional[Dict]:
    if not model_path.exists():
        return None
    return joblib.load(model_path)


def prepare_model_if_needed() -> Dict:
    ensure_project_dirs()
    model_bundle = load_model_bundle()
    if model_bundle is not None:
        return model_bundle

    st.info("No trained model found. Building a demo model from synthetic data...")
    features_path = DATA_PROCESSED_DIR / "features.csv"
    extract_features(output_csv=features_path, allow_synthetic=True, max_frames=3600)
    preprocess_and_split(input_csv=features_path)
    run_statistical_analysis(DATA_PROCESSED_DIR / "model_dataset.csv")
    train_models(DATA_PROCESSED_DIR / "train.csv", DATA_PROCESSED_DIR / "test.csv")

    model_bundle = load_model_bundle()
    if model_bundle is None:
        raise RuntimeError("Model creation failed. Could not load trained model.")
    return model_bundle


def _predict_proba(model, x: pd.DataFrame, pred: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(x)
        if probs.shape[1] == 3:
            return probs
        full = np.zeros((len(x), 3), dtype=float)
        classes = getattr(model, "classes_", np.arange(probs.shape[1]))
        for idx, class_id in enumerate(classes):
            full[:, int(class_id)] = probs[:, idx]
        return full

    probs = np.zeros((len(x), 3), dtype=float)
    for i, class_id in enumerate(pred.astype(int)):
        probs[i, class_id] = 1.0
    return probs


def run_inference(features_df: pd.DataFrame, model_bundle: Dict) -> pd.DataFrame:
    model = model_bundle["model"]
    feature_columns = model_bundle.get("feature_columns", FEATURE_COLUMNS)

    usable_df = features_df.copy()
    usable_df[feature_columns] = usable_df[feature_columns].replace([np.inf, -np.inf], np.nan)
    usable_df[feature_columns] = usable_df[feature_columns].fillna(usable_df[feature_columns].median())
    usable_df[feature_columns] = usable_df[feature_columns].fillna(0.0)

    x = usable_df[feature_columns]
    pred = np.asarray(model.predict(x)).astype(int)
    proba = _predict_proba(model, x, pred)

    scores = [fatigue_score_from_prediction(c, p) for c, p in zip(pred, proba)]
    classes = [fatigue_class_name(c) for c in pred]
    zones = [zone_state_from_score(score) for score in scores]

    result = pd.DataFrame(
        {
            "timestamp_sec": usable_df.get("timestamp_sec", pd.Series(np.arange(len(usable_df)))),
            "ear": usable_df["ear"],
            "blink_rate_per_min": usable_df["blink_rate_per_min"],
            "fixation_stability": usable_df["fixation_stability"],
            "pred_label": pred,
            "fatigue_class": classes,
            "fatigue_score": scores,
            "zone_state": zones,
            "prob_low": proba[:, 0],
            "prob_medium": proba[:, 1],
            "prob_high": proba[:, 2],
        }
    )

    return result


def render_summary(pred_df: pd.DataFrame) -> None:
    latest = pred_df.iloc[-1]
    avg_score = float(pred_df["fatigue_score"].mean())
    peak_score = float(pred_df["fatigue_score"].max())
    dominant_class = pred_df["fatigue_class"].mode().iloc[0]

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Current Fatigue Score", f"{latest['fatigue_score']:.1f}")
    with col2:
        st.metric("Current Class", latest["fatigue_class"])
    with col3:
        st.metric("Average Score", f"{avg_score:.1f}")
    with col4:
        st.metric("Peak Score", f"{peak_score:.1f}")

    st.markdown(f"Dominant fatigue class during session: **{dominant_class}**")


def render_charts(features_df: pd.DataFrame, pred_df: pd.DataFrame) -> None:
    st.markdown("<div class='section-title'>Time-Series Trends</div>", unsafe_allow_html=True)

    left, right = st.columns(2)
    with left:
        st.caption("Blink rate over time")
        chart_df = features_df[["timestamp_sec", "blink_rate_per_min"]].dropna().set_index("timestamp_sec")
        st.line_chart(chart_df)

    with right:
        st.caption("EAR over time")
        ear_df = features_df[["timestamp_sec", "ear"]].dropna().set_index("timestamp_sec")
        st.line_chart(ear_df)

    st.caption("Fatigue score over time")
    score_df = pred_df[["timestamp_sec", "fatigue_score"]].set_index("timestamp_sec")
    st.area_chart(score_df)


def render_insights(features_df: pd.DataFrame, pred_df: pd.DataFrame) -> None:
    latest_feat = features_df.iloc[-1]

    insight_lines: List[str] = generate_insights(
        blink_rate=float(latest_feat["blink_rate_per_min"]),
        fixation_stability=float(latest_feat["fixation_stability"]),
        ear=float(latest_feat["ear"]),
    )

    rolling_score = float(pred_df["fatigue_score"].tail(min(180, len(pred_df))).mean())
    if rolling_score > 70:
        insight_lines.append("Sustained high fatigue score -> consider a short break.")

    st.markdown("<div class='section-title'>AI Insights</div>", unsafe_allow_html=True)
    for insight in insight_lines:
        st.write(f"- {insight}")


def save_streamlit_outputs(features_df: pd.DataFrame, pred_df: pd.DataFrame) -> None:
    ensure_project_dirs()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    feature_out = OUTPUTS_DIR / f"features_session_{timestamp}.csv"
    pred_out = OUTPUTS_DIR / f"predictions_session_{timestamp}.csv"

    save_dataframe(features_df, feature_out)
    save_dataframe(pred_df, pred_out)


def app_main() -> None:
    st.set_page_config(
        page_title="AI Eye Tracking Fatigue Detection",
        layout="wide",
    )
    inject_styles()

    st.title("AI-Based Eye Tracking System for Cognitive Fatigue Detection")
    st.caption("Research + product style dashboard inspired by real fatigue monitoring systems")

    model_bundle = prepare_model_if_needed()

    st.sidebar.header("Input Source")
    source_option = st.sidebar.radio(
        "Choose source",
        ["Upload Video", "Webcam", "Synthetic Demo"],
        index=0,
    )

    max_frames = st.sidebar.slider("Max frames to process", min_value=300, max_value=5000, value=1800, step=100)

    uploaded_file = None
    video_path: Optional[str] = None
    webcam_mode = False
    synthetic_mode = False

    if source_option == "Upload Video":
        uploaded_file = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"])
        if uploaded_file is not None:
            raw_path = DATA_PROCESSED_DIR.parent / "raw" / uploaded_file.name
            raw_path.parent.mkdir(parents=True, exist_ok=True)
            with raw_path.open("wb") as f:
                f.write(uploaded_file.read())
            st.video(str(raw_path))
            video_path = str(raw_path)

    elif source_option == "Webcam":
        st.info("Webcam mode uses OpenCV capture on your local machine.")
        webcam_mode = True

    else:
        st.info("Synthetic mode generates realistic eye movement patterns for demonstration.")
        synthetic_mode = True

    run_button = st.button("Run Fatigue Detection", type="primary")

    if not run_button:
        st.stop()

    preview_placeholder = st.empty()

    def stream_preview(frame, frame_id: int, timestamp_sec: float) -> None:
        if frame_id % 4 == 0:
            preview_placeholder.image(
                frame,
                channels="BGR",
                caption=f"Live frame {frame_id} @ {timestamp_sec:.2f}s",
            )

    features_path = DATA_PROCESSED_DIR / "features.csv"

    if video_path:
        with st.spinner("Extracting eye features from uploaded video..."):
            features_df = extract_features(
                video_path=video_path,
                output_csv=features_path,
                max_frames=max_frames,
                allow_synthetic=False,
            )
    elif webcam_mode:
        with st.spinner("Capturing webcam feed and extracting eye features..."):
            features_df = extract_features(
                webcam=True,
                output_csv=features_path,
                max_frames=max_frames,
                allow_synthetic=False,
                frame_callback=stream_preview,
            )
    elif synthetic_mode:
        with st.spinner("Generating synthetic eye movement data..."):
            features_df = extract_features(
                output_csv=features_path,
                max_frames=max_frames,
                allow_synthetic=True,
            )
    else:
        st.error("Please provide an input source before running detection.")
        st.stop()

    with st.spinner("Running fatigue inference..."):
        pred_df = run_inference(features_df, model_bundle)

    render_summary(pred_df)
    render_charts(features_df, pred_df)
    render_insights(features_df, pred_df)

    st.markdown("<div class='section-title'>Latest Predictions</div>", unsafe_allow_html=True)
    st.dataframe(pred_df.tail(20), use_container_width=True)

    save_streamlit_outputs(features_df, pred_df)
    st.success("Session outputs saved in outputs/ directory.")


if __name__ == "__main__":
    app_main()
