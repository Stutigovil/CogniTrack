# AI-Based Eye Tracking System for Cognitive Fatigue Detection

## Overview
This project simulates a real-world fatigue-monitoring system similar to NeuralPort-style eye analytics products. It captures eye movement signals from webcam/video (or synthetic fallback), extracts fatigue-relevant features, runs statistical analysis, trains ML models, and serves predictions through a Streamlit dashboard.

## Objective
The system provides:
- Fatigue Score (0-100)
- Fatigue Class (Low / Medium / High)
- Visual analytics (EAR and blink trends)
- Insight generation from eye behavior patterns

## Project Structure
```text
project/
|-- data/
|   |-- raw/
|   `-- processed/
|-- notebooks/
|-- src/
|   |-- __init__.py
|   |-- feature_extraction.py
|   |-- preprocessing.py
|   |-- modeling.py
|   |-- statistics.py
|   `-- utils.py
|-- app/
|   `-- streamlit_app.py
|-- models/
|-- outputs/
|   `-- statistics/
|-- requirements.txt
`-- README.md
```

## Features Implemented
1. Video/Webcam feature extraction using OpenCV + MediaPipe Face Mesh
2. Extracted eye features:
   - Eye Aspect Ratio (EAR)
   - Blink count
   - Blink rate (blinks/min)
   - Eye closure duration
   - Gaze direction (horizontal/vertical approximation)
   - Pupil size approximation
   - Fixation stability
3. Data preprocessing:
   - Missing value handling
   - Normalization
   - Label generation for fatigue classes (if no labels available)
   - Train/Test split (80/20)
4. Statistical analysis:
   - Correlation matrix + heatmap
   - PCA projection
   - T-test (Low vs High fatigue)
   - Feature importance ranking
5. ML modeling:
   - Logistic Regression
   - Random Forest
   - XGBoost (if installed)
   - Metrics: Accuracy, Precision, Recall, F1, RMSE, MAE, R2
6. Streamlit dashboard:
   - Upload video / webcam / synthetic mode
   - Fatigue score + class output
   - Blink and EAR trend charts
   - Insight generation rules

## Dependencies
Install all required packages:

```bash
pip install -r requirements.txt
```

## Dataset Setup (Important)
Place dataset files under `data/raw/`.

Preferred Kaggle options:
- Driver Drowsiness Dataset
- Eye Blink Detection Dataset

Alternative:
- UTA Real-Life Drowsiness Dataset

### Kaggle Download Example
```bash
pip install kaggle
kaggle datasets download -d <owner>/<dataset-name> -p data/raw
```
Then unzip files into `data/raw/`.

If a clean dataset is not available, the pipeline automatically falls back to synthetic eye-feature generation.

## Run the Pipeline Step-by-Step
From the `project/` directory:

### 1) Feature Extraction
Use video:
```bash
python src/feature_extraction.py --video data/raw/sample.mp4 --output data/processed/features.csv
```

Use webcam:
```bash
python src/feature_extraction.py --webcam --output data/processed/features.csv
```

Use synthetic fallback:
```bash
python src/feature_extraction.py --allow-synthetic --output data/processed/features.csv
```

### 2) Preprocessing
```bash
python src/preprocessing.py --input data/processed/features.csv
```

### 3) Statistical Analysis
```bash
python src/statistics.py --input data/processed/model_dataset.csv
```

### 4) Model Training
```bash
python src/modeling.py --train data/processed/train.csv --test data/processed/test.csv
```

## Run Streamlit Dashboard
```bash
streamlit run app/streamlit_app.py
```

Dashboard capabilities:
- Input source selection (upload video, webcam, synthetic)
- Live preview for webcam capture
- Fatigue score and fatigue class display
- Trend graphs
- Insight generation:
  - High blink rate -> possible fatigue
  - Unstable gaze -> low concentration
  - Stable EAR -> focused state

## Output Artifacts
Generated files include:
- `data/processed/features.csv`
- `data/processed/model_dataset.csv`
- `data/processed/train.csv`, `data/processed/test.csv`
- `models/fatigue_model.pkl`
- `outputs/model_metrics.csv`
- `outputs/predictions.csv`
- `outputs/statistics/*` (heatmaps, PCA, t-test, feature importance)
- `outputs/predictions_session_*.csv` from Streamlit runs

## Testing Checklist
1. Test with sample video file
2. Test with webcam input
3. Validate synthetic fallback mode
4. Confirm outputs are created in `models/` and `outputs/`
5. Confirm Streamlit app renders without errors

## Notes
- This project is modular and beginner-friendly.
- Functions are separated by responsibility (feature extraction, preprocessing, analysis, modeling, app).
- Hardcoded values are minimized and key thresholds are centralized in utility logic.
