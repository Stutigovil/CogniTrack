from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Callable, Dict, List, Optional, Union

import argparse

import cv2
import numpy as np
import pandas as pd

try:
    import mediapipe as mp
except ImportError as exc:
    raise ImportError(
        "mediapipe is required for feature extraction. Install dependencies from requirements.txt"
    ) from exc


if __package__ is None or __package__ == "":
    import sys

    sys.path.append(str(Path(__file__).resolve().parents[1]))

from src.utils import DATA_PROCESSED_DIR, ensure_project_dirs, generate_synthetic_features, save_dataframe


LEFT_EYE_IDX = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_IDX = [362, 385, 387, 263, 373, 380]
LEFT_IRIS_IDX = [474, 475, 476, 477]
RIGHT_IRIS_IDX = [469, 470, 471, 472]

LEFT_EYE_CORNERS = (33, 133)
RIGHT_EYE_CORNERS = (362, 263)
LEFT_EYE_VERTICAL = (159, 145)
RIGHT_EYE_VERTICAL = (386, 374)


def euclidean(p1: np.ndarray, p2: np.ndarray) -> float:
    return float(np.linalg.norm(p1 - p2))


def get_landmark_point(landmarks, idx: int, frame_width: int, frame_height: int) -> np.ndarray:
    lm = landmarks[idx]
    return np.array([lm.x * frame_width, lm.y * frame_height], dtype=float)


def get_points(landmarks, indices: List[int], frame_width: int, frame_height: int) -> List[np.ndarray]:
    return [get_landmark_point(landmarks, i, frame_width, frame_height) for i in indices]


def compute_ear(eye_points: List[np.ndarray]) -> float:
    """Compute Eye Aspect Ratio (EAR) for a 6-point eye contour."""
    p1, p2, p3, p4, p5, p6 = eye_points

    numerator = euclidean(p2, p6) + euclidean(p3, p5)
    denominator = 2.0 * euclidean(p1, p4)
    if denominator < 1e-6:
        return float("nan")
    return numerator / denominator


def compute_iris_center(landmarks, iris_indices: List[int], frame_width: int, frame_height: int) -> np.ndarray:
    iris_points = get_points(landmarks, iris_indices, frame_width, frame_height)
    return np.mean(np.array(iris_points), axis=0)


def compute_pupil_size(landmarks, frame_width: int, frame_height: int) -> float:
    """Approximate pupil size using iris landmark radius."""
    pupil_diameters: List[float] = []

    for iris_indices in (LEFT_IRIS_IDX, RIGHT_IRIS_IDX):
        iris_points = np.array(get_points(landmarks, iris_indices, frame_width, frame_height), dtype=float)
        center = np.mean(iris_points, axis=0)
        radius = float(np.mean(np.linalg.norm(iris_points - center, axis=1)))
        pupil_diameters.append(2.0 * radius)

    return float(np.mean(pupil_diameters)) if pupil_diameters else float("nan")


def compute_gaze_direction(landmarks, frame_width: int, frame_height: int) -> Dict[str, float]:
    """Estimate gaze by comparing iris center position within eye bounds."""
    left_iris = compute_iris_center(landmarks, LEFT_IRIS_IDX, frame_width, frame_height)
    right_iris = compute_iris_center(landmarks, RIGHT_IRIS_IDX, frame_width, frame_height)

    left_corner_l = get_landmark_point(landmarks, LEFT_EYE_CORNERS[0], frame_width, frame_height)
    left_corner_r = get_landmark_point(landmarks, LEFT_EYE_CORNERS[1], frame_width, frame_height)
    right_corner_l = get_landmark_point(landmarks, RIGHT_EYE_CORNERS[0], frame_width, frame_height)
    right_corner_r = get_landmark_point(landmarks, RIGHT_EYE_CORNERS[1], frame_width, frame_height)

    left_upper = get_landmark_point(landmarks, LEFT_EYE_VERTICAL[0], frame_width, frame_height)
    left_lower = get_landmark_point(landmarks, LEFT_EYE_VERTICAL[1], frame_width, frame_height)
    right_upper = get_landmark_point(landmarks, RIGHT_EYE_VERTICAL[0], frame_width, frame_height)
    right_lower = get_landmark_point(landmarks, RIGHT_EYE_VERTICAL[1], frame_width, frame_height)

    def ratio(value: float, start: float, end: float) -> float:
        denom = max(end - start, 1e-6)
        return (value - start) / denom

    left_h = ratio(left_iris[0], left_corner_l[0], left_corner_r[0]) - 0.5
    right_h = ratio(right_iris[0], right_corner_l[0], right_corner_r[0]) - 0.5

    left_v = ratio(left_iris[1], left_upper[1], left_lower[1]) - 0.5
    right_v = ratio(right_iris[1], right_upper[1], right_lower[1]) - 0.5

    return {
        "gaze_horizontal": float((left_h + right_h) / 2.0),
        "gaze_vertical": float((left_v + right_v) / 2.0),
    }


def extract_features_from_video(
    video_source: Union[str, int],
    output_csv: Optional[Path] = None,
    ear_threshold: float = 0.21,
    min_blink_frames: int = 2,
    max_frames: Optional[int] = None,
    show_preview: bool = False,
    frame_callback: Optional[Callable[[np.ndarray, int, float], None]] = None,
) -> pd.DataFrame:
    """Extract eye features from a video path or webcam index."""
    ensure_project_dirs()

    cap = cv2.VideoCapture(video_source)
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video source: {video_source}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps < 1.0:
        fps = 30.0

    blink_count = 0
    closed_frame_streak = 0
    in_closed_state = False

    frame_id = 0
    records: List[Dict] = []
    eye_centers_window = deque(maxlen=int(fps * 3))

    mp_face_mesh = mp.solutions.face_mesh
    with mp_face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as face_mesh:
        while True:
            if max_frames is not None and frame_id >= max_frames:
                break

            success, frame = cap.read()
            if not success:
                break

            timestamp_sec = frame_id / fps
            frame_height, frame_width = frame.shape[:2]

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = face_mesh.process(rgb)

            if result.multi_face_landmarks:
                landmarks = result.multi_face_landmarks[0].landmark

                left_eye = get_points(landmarks, LEFT_EYE_IDX, frame_width, frame_height)
                right_eye = get_points(landmarks, RIGHT_EYE_IDX, frame_width, frame_height)

                left_ear = compute_ear(left_eye)
                right_ear = compute_ear(right_eye)
                ear = float(np.nanmean([left_ear, right_ear]))

                if ear < ear_threshold:
                    closed_frame_streak += 1
                    in_closed_state = True
                else:
                    if in_closed_state and closed_frame_streak >= min_blink_frames:
                        blink_count += 1
                    closed_frame_streak = 0
                    in_closed_state = False

                blink_rate_per_min = blink_count / max(timestamp_sec / 60.0, 1e-6)
                closure_duration_sec = closed_frame_streak / fps

                gaze = compute_gaze_direction(landmarks, frame_width, frame_height)
                pupil_size = compute_pupil_size(landmarks, frame_width, frame_height)

                mean_eye_center = np.mean(np.array(left_eye + right_eye), axis=0)
                eye_centers_window.append(mean_eye_center)

                if len(eye_centers_window) > 2:
                    fixation_stability = float(np.var(np.array(eye_centers_window), axis=0).mean())
                else:
                    fixation_stability = 0.0

                records.append(
                    {
                        "timestamp_sec": float(timestamp_sec),
                        "frame_id": int(frame_id),
                        "ear": ear,
                        "blink_count": int(blink_count),
                        "blink_rate_per_min": float(blink_rate_per_min),
                        "eye_closure_duration_sec": float(closure_duration_sec),
                        "gaze_horizontal": gaze["gaze_horizontal"],
                        "gaze_vertical": gaze["gaze_vertical"],
                        "pupil_size": float(pupil_size),
                        "fixation_stability": float(fixation_stability),
                    }
                )
            else:
                records.append(
                    {
                        "timestamp_sec": float(timestamp_sec),
                        "frame_id": int(frame_id),
                        "ear": np.nan,
                        "blink_count": int(blink_count),
                        "blink_rate_per_min": np.nan,
                        "eye_closure_duration_sec": np.nan,
                        "gaze_horizontal": np.nan,
                        "gaze_vertical": np.nan,
                        "pupil_size": np.nan,
                        "fixation_stability": np.nan,
                    }
                )

            if frame_callback is not None:
                frame_callback(frame, frame_id, timestamp_sec)

            if show_preview:
                cv2.imshow("Eye Tracking", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_id += 1

    cap.release()
    if show_preview:
        cv2.destroyAllWindows()

    if not records:
        raise RuntimeError("No frames were processed from the provided source.")

    df = pd.DataFrame(records)
    if output_csv is not None:
        save_dataframe(df, Path(output_csv))

    return df


def extract_features(
    video_path: Optional[str] = None,
    webcam: bool = False,
    output_csv: Optional[Path] = None,
    max_frames: Optional[int] = None,
    allow_synthetic: bool = True,
    frame_callback: Optional[Callable[[np.ndarray, int, float], None]] = None,
) -> pd.DataFrame:
    """High-level wrapper that can use video, webcam, or synthetic fallback."""
    try:
        if video_path:
            return extract_features_from_video(
                video_source=video_path,
                output_csv=output_csv,
                max_frames=max_frames,
                frame_callback=frame_callback,
            )

        if webcam:
            return extract_features_from_video(
                video_source=0,
                output_csv=output_csv,
                max_frames=max_frames,
                frame_callback=frame_callback,
            )

        if allow_synthetic:
            df = generate_synthetic_features(num_samples=max_frames or 3600)
            if output_csv is not None:
                save_dataframe(df, Path(output_csv))
            return df

        raise ValueError("No input source selected. Use --video, --webcam, or --allow-synthetic.")
    except Exception:
        if allow_synthetic:
            df = generate_synthetic_features(num_samples=max_frames or 3600)
            if output_csv is not None:
                save_dataframe(df, Path(output_csv))
            return df
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract eye features from video/webcam.")
    parser.add_argument("--video", type=str, default=None, help="Path to input video file.")
    parser.add_argument("--webcam", action="store_true", help="Use default webcam.")
    parser.add_argument(
        "--output",
        type=str,
        default=str(DATA_PROCESSED_DIR / "features.csv"),
        help="CSV output path for extracted features.",
    )
    parser.add_argument("--max-frames", type=int, default=None, help="Optional frame cap.")
    parser.add_argument(
        "--allow-synthetic",
        action="store_true",
        help="Generate synthetic features if real extraction is not possible.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ensure_project_dirs()

    df = extract_features(
        video_path=args.video,
        webcam=args.webcam,
        output_csv=Path(args.output),
        max_frames=args.max_frames,
        allow_synthetic=args.allow_synthetic,
    )
    print(f"Saved {len(df)} feature rows to: {args.output}")


if __name__ == "__main__":
    main()
