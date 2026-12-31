"""
train_dynamic_model.py
----------------------
Train a simple RandomForestClassifier to distinguish dynamic signs J and Z
using 20-frame motion sequences stored in data/dynamic_sequences.csv.

Outputs:
- models/dynamic_model.pkl
- models/dynamic_labels.json
- models/dynamic_evaluation_report.txt

Does NOT modify the static model (models/sign_model.pkl).
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

from utils import (
    DYNAMIC_CSV,
    DYNAMIC_CSV_HEADERS,
    DYNAMIC_FEATURES,
    DYNAMIC_LABELS_PATH,
    DYNAMIC_MODEL_PATH,
    DYNAMIC_REPORT_PATH,
    MODELS_DIR,
    SEQUENCE_LENGTH,
)

VALID_DYNAMIC_LABELS = ("J", "Z")
NUM_TREES = 100
TEST_SIZE = 0.20
RANDOM_STATE = 42
MIN_TOTAL_SEQUENCES = 10


def check_dependencies():
    """Import required ML libraries with a beginner-friendly error message."""
    missing = []
    try:
        import numpy as np
    except ImportError:
        np = None
        missing.append("numpy")
    try:
        import pandas as pd
    except ImportError:
        pd = None
        missing.append("pandas")
    try:
        import joblib
    except ImportError:
        joblib = None
        missing.append("joblib")
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
        from sklearn.model_selection import train_test_split
    except ImportError:
        RandomForestClassifier = None
        accuracy_score = None
        classification_report = None
        confusion_matrix = None
        train_test_split = None
        missing.append("scikit-learn")

    if missing:
        raise RuntimeError(
            f"Missing required package(s): {', '.join(missing)}\n"
            "Please activate your Python 3.11 virtual environment and run:\n"
            "    pip install -r requirements.txt"
        )

    return (
        np, pd, joblib, RandomForestClassifier,
        accuracy_score, classification_report, confusion_matrix, train_test_split,
    )


def train_dynamic_model(csv_path: Path = DYNAMIC_CSV) -> None:
    """Load, validate, train, evaluate, and save the J/Z motion model."""
    (
        np, pd, joblib, RandomForestClassifier,
        accuracy_score, classification_report, confusion_matrix, train_test_split,
    ) = check_dependencies()

    if not csv_path.exists() or csv_path.stat().st_size == 0:
        raise FileNotFoundError(
            f"Dynamic dataset not found or empty: {csv_path}\n"
            "Collect J and Z sequences first by running:\n"
            "    python collect_dynamic_data.py"
        )

    df = pd.read_csv(csv_path)
    missing_cols = [col for col in DYNAMIC_CSV_HEADERS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Dynamic CSV is missing expected columns: {missing_cols[:5]}..."
        )

    df = df[DYNAMIC_CSV_HEADERS].copy()
    df["label"] = df["label"].astype(str).str.strip().str.upper()
    df = df[df["label"].isin(VALID_DYNAMIC_LABELS)].copy()

    feature_cols = DYNAMIC_CSV_HEADERS[1:]
    for col in feature_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    finite_mask = np.isfinite(df[feature_cols].to_numpy(dtype=float)).all(axis=1)
    df = df[finite_mask].reset_index(drop=True)

    counts = {lbl: int((df["label"] == lbl).sum()) for lbl in VALID_DYNAMIC_LABELS}
    present = [lbl for lbl in VALID_DYNAMIC_LABELS if counts[lbl] > 0]

    print("\n=== Dynamic Dataset Summary (J & Z) ===")
    print(f"Valid sequences: {len(df)}")
    for lbl in VALID_DYNAMIC_LABELS:
        print(f"  {lbl}: {counts[lbl]}")

    if len(present) < 2:
        raise ValueError(
            "Both 'J' and 'Z' sequences are required before training the motion model."
        )

    if len(df) < MIN_TOTAL_SEQUENCES:
        raise ValueError(
            f"Need at least {MIN_TOTAL_SEQUENCES} total sequences to train (found {len(df)})."
        )

    X = df[feature_cols]
    y = df["label"]

    min_count = min(counts.values())
    test_count = int(round(len(df) * TEST_SIZE))
    use_stratify = min_count >= 2 and test_count >= len(present)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE,
        stratify=y if use_stratify else None,
    )

    model = RandomForestClassifier(
        n_estimators=NUM_TREES,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc = accuracy_score(y_test, y_test_pred)
    cls_report = classification_report(y_test, y_test_pred, labels=present, zero_division=0)
    conf_matrix = confusion_matrix(y_test, y_test_pred, labels=present)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, DYNAMIC_MODEL_PATH)

    with DYNAMIC_LABELS_PATH.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "labels": present,
                "sequence_length": SEQUENCE_LENGTH,
                "num_features": DYNAMIC_FEATURES,
            },
            file,
            indent=2,
        )

    report = "\n".join([
        "Dynamic Sign Recognition (J & Z) - Evaluation Report",
        f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Valid sequences: {len(df)} (J: {counts['J']}, Z: {counts['Z']})",
        f"Train: {len(X_train)} | Test: {len(X_test)}",
        f"Training Accuracy: {train_acc * 100:.2f}%",
        f"Testing Accuracy : {test_acc * 100:.2f}%",
        "",
        "Classification Report (Test Set):",
        cls_report,
        f"Confusion Matrix {present}:",
        str(conf_matrix),
    ])
    DYNAMIC_REPORT_PATH.write_text(report, encoding="utf-8")

    print("\n=== Dynamic Model Results ===")
    print(f"Training Accuracy: {train_acc * 100:.2f}%")
    print(f"Testing Accuracy : {test_acc * 100:.2f}%")
    print(cls_report)
    print(f"Saved model: {DYNAMIC_MODEL_PATH}")
    print(f"Saved labels: {DYNAMIC_LABELS_PATH}")
    print(f"Saved report: {DYNAMIC_REPORT_PATH}")


if __name__ == "__main__":
    try:
        train_dynamic_model()
    except (RuntimeError, FileNotFoundError, ValueError, OSError) as error:
        print(f"\n[ERROR] {error}", file=sys.stderr)
        sys.exit(1)
