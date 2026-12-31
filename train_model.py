"""
train_model.py
--------------
Machine Learning training script for the AI-Based Sign Language Recognition System.

What this file does:
- Loads collected hand landmark data from data/landmarks.csv using Pandas.
- Checks for missing, corrupted, or incomplete rows.
- Prints dataset size, samples per letter, and which A-Z letters are missing.
- Splits data into 80% training and 20% testing sets (stratified when possible).
- Trains a RandomForestClassifier (120 decision trees).
- Evaluates real accuracy, classification report, and confusion matrix.
- Saves:
  - models/sign_model.pkl        (trained Scikit-learn model via Joblib)
  - models/labels.json           (list of alphabet labels the model knows)
  - models/evaluation_report.txt (saved text summary of evaluation results)

Note:
- If consecutive webcam frames are very similar, a random 80/20 split can look
  more accurate than real-world use. Always test with fresh hand positions and
  new recording sessions too.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

from utils import (
    CSV_HEADERS,
    DYNAMIC_LETTERS,
    LANDMARKS_CSV,
    LETTERS,
    MODELS_DIR,
    NUM_FEATURES,
)

# Output paths inside models/
MODEL_PATH = MODELS_DIR / "sign_model.pkl"
LABELS_PATH = MODELS_DIR / "labels.json"
REPORT_PATH = MODELS_DIR / "evaluation_report.txt"

# Training configuration
TEST_SIZE = 0.20          # 80% training, 20% testing
NUM_TREES = 150           # Within recommended 100-150 decision trees
RANDOM_STATE = 42         # Fixed seed for reproducible results
MIN_TOTAL_SAMPLES = 10    # Absolute minimum rows required to run training
MIN_CLASSES = 2           # At least 2 different letters are needed to classify

# Training-only data augmentation (helps RandomForest stay confident under
# small real-world hand tilts/shifts without ever modifying X_test or the CSV)
AUGMENT_COPIES = 4        # Extra jittered copies added per training sample
AUGMENT_NOISE_STD = 0.04  # Small Gaussian jitter in normalized [-1, 1] space


def check_dependencies():
    """
    Import and return required ML packages with a clear message if any are missing.
    """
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
        from sklearn.metrics import (
            accuracy_score,
            classification_report,
            confusion_matrix,
        )
        from sklearn.model_selection import train_test_split
    except ImportError:
        RandomForestClassifier = None
        accuracy_score = None
        classification_report = None
        confusion_matrix = None
        train_test_split = None
        missing.append("scikit-learn")

    if missing:
        missing_str = ", ".join(missing)
        raise RuntimeError(
            f"Missing required package(s): {missing_str}\n"
            "Please activate your Python 3.11 virtual environment and run:\n"
            "    pip install -r requirements.txt"
        )

    return (
        np,
        pd,
        joblib,
        RandomForestClassifier,
        accuracy_score,
        classification_report,
        confusion_matrix,
        train_test_split,
    )


def load_and_validate_dataset(csv_path: Path, pd, np):
    """
    Load data/landmarks.csv and remove or flag corrupted/invalid rows.

    Returns:
    - (X, y, summary_dict)
    """
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {csv_path}\n"
            "Please collect samples first by running:\n"
            "    python collect_data.py"
        )

    if csv_path.stat().st_size == 0:
        raise ValueError(
            f"Dataset file is empty: {csv_path}\n"
            "Please collect samples first by running:\n"
            "    python collect_data.py"
        )

    df = pd.read_csv(csv_path)

    # Verify required columns exist
    missing_cols = [col for col in CSV_HEADERS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Dataset is missing expected columns: {missing_cols[:5]}...\n"
            "Please recreate data/landmarks.csv using collect_data.py."
        )

    # Keep only the exact expected columns in the right order
    df = df[CSV_HEADERS].copy()
    initial_rows = len(df)

    # Clean labels: drop missing, convert to uppercase string, keep only A-Z
    df["label"] = df["label"].astype(str).str.strip().str.upper()
    valid_label_mask = df["label"].isin(LETTERS)
    invalid_label_count = int((~valid_label_mask).sum())
    df = df[valid_label_mask].copy()

    # Convert all 63 feature columns to numbers; invalid strings become NaN
    feature_cols = CSV_HEADERS[1:]
    for col in feature_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop rows with NaN or infinite values
    finite_mask = np.isfinite(df[feature_cols].to_numpy(dtype=float)).all(axis=1)
    corrupted_feature_count = int((~finite_mask).sum())
    df = df[finite_mask].copy()

    # Reset index after filtering
    df = df.reset_index(drop=True)
    valid_rows = len(df)

    # Compute counts per letter and identify missing letters
    letter_counts = {
        letter: int((df["label"] == letter).sum()) for letter in LETTERS
    }
    present_letters = [letter for letter in LETTERS if letter_counts[letter] > 0]
    missing_letters = [letter for letter in LETTERS if letter_counts[letter] == 0]

    summary = {
        "initial_rows": initial_rows,
        "valid_rows": valid_rows,
        "dropped_invalid_labels": invalid_label_count,
        "dropped_corrupted_features": corrupted_feature_count,
        "letter_counts": letter_counts,
        "present_letters": present_letters,
        "missing_letters": missing_letters,
    }

    X = df[feature_cols]
    y = df["label"]
    return X, y, summary


def print_dataset_summary(summary: dict) -> None:
    """
    Print dataset size, sample count per letter, and missing A-Z letters.
    """
    print("\n=== Dataset Summary ===")
    print(f"Total rows read      : {summary['initial_rows']}")
    print(f"Valid rows kept      : {summary['valid_rows']}")
    print(f"Dropped (bad labels) : {summary['dropped_invalid_labels']}")
    print(f"Dropped (bad values) : {summary['dropped_corrupted_features']}")
    print(f"Classes present      : {len(summary['present_letters'])} / {len(LETTERS)}")

    print("\nSamples per letter:")
    for letter in LETTERS:
        count = summary["letter_counts"][letter]
        if count > 0:
            dynamic_note = " (dynamic sign - static poses only)" if letter in DYNAMIC_LETTERS else ""
            print(f"  {letter}: {count}{dynamic_note}")

    if summary["missing_letters"]:
        print(f"\nMissing letters ({len(summary['missing_letters'])}): {', '.join(summary['missing_letters'])}")
    else:
        print("\nAll 26 alphabet letters (A-Z) are present!")


def train_model(csv_path: Path = LANDMARKS_CSV) -> None:
    """
    Load the dataset, validate it, train RandomForestClassifier, evaluate it,
    and save the model, supported labels, and evaluation report.
    """
    (
        np,
        pd,
        joblib,
        RandomForestClassifier,
        accuracy_score,
        classification_report,
        confusion_matrix,
        train_test_split,
    ) = check_dependencies()

    X, y, summary = load_and_validate_dataset(csv_path, pd, np)
    print_dataset_summary(summary)

    # Safety checks: refuse to train on insufficient data or fewer than 2 classes
    num_classes = len(summary["present_letters"])
    if num_classes < MIN_CLASSES:
        raise ValueError(
            f"Cannot train: found only {num_classes} class(es). "
            f"Collect samples for at least {MIN_CLASSES} different letters first."
        )

    if summary["valid_rows"] < MIN_TOTAL_SAMPLES:
        raise ValueError(
            f"Cannot train: only {summary['valid_rows']} valid sample(s) found. "
            f"Collect at least {MIN_TOTAL_SAMPLES} samples (100-150 per letter recommended)."
        )

    # Decide whether stratified splitting is mathematically possible
    class_counts = y.value_counts()
    min_class_count = int(class_counts.min())
    test_count = int(round(len(y) * TEST_SIZE))
    use_stratify = (min_class_count >= 2) and (test_count >= num_classes)

    if use_stratify:
        stratify_arg = y
        split_note = "stratified 80/20 split"
    else:
        stratify_arg = None
        split_note = (
            "non-stratified 80/20 split (some letters have fewer than 2 samples "
            "or test set is smaller than number of classes)"
        )
        print(f"\n[WARNING] Using {split_note}.")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=stratify_arg,
    )

    print(f"\nSplitting data: {len(X_train)} train / {len(X_test)} test ({split_note})")

    # Add gentle jitter ONLY to X_train so the RandomForest handles slight
    # real-world hand tilts/shifts with stronger, more reliable probabilities.
    # X_test and data/landmarks.csv remain completely untouched.
    rng = np.random.default_rng(RANDOM_STATE)
    feature_cols = list(X.columns)
    X_train_arr = X_train.to_numpy(dtype=float)
    y_train_arr = y_train.to_numpy()

    X_aug_parts = [X_train_arr]
    y_aug_parts = [y_train_arr]
    for _ in range(AUGMENT_COPIES):
        jitter = rng.normal(0.0, AUGMENT_NOISE_STD, X_train_arr.shape)
        X_aug_parts.append(np.clip(X_train_arr + jitter, -1.0, 1.0))
        y_aug_parts.append(y_train_arr)

    X_train_fit = pd.DataFrame(np.vstack(X_aug_parts), columns=feature_cols)
    y_train_fit = np.concatenate(y_aug_parts)

    print(
        f"Training-only jitter augmentation: {len(X_train)} -> {len(X_train_fit)} "
        f"samples (noise std={AUGMENT_NOISE_STD}, X_test untouched)"
    )
    print(f"Training RandomForestClassifier with {NUM_TREES} decision trees...")

    model = RandomForestClassifier(
        n_estimators=NUM_TREES,
        random_state=RANDOM_STATE,
        n_jobs=-1,  # Use available CPU cores for faster training
    )
    model.fit(X_train_fit, y_train_fit)

    # Evaluate on both training and test sets
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)

    train_accuracy = accuracy_score(y_train, y_train_pred)
    test_accuracy = accuracy_score(y_test, y_test_pred)

    supported_labels = sorted(summary["present_letters"])
    cls_report = classification_report(
        y_test,
        y_test_pred,
        labels=supported_labels,
        zero_division=0,
    )
    conf_matrix = confusion_matrix(
        y_test,
        y_test_pred,
        labels=supported_labels,
    )

    # Save model, supported labels, and evaluation report
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    labels_payload = {
        "labels": supported_labels,
        "missing_labels": summary["missing_letters"],
        "dynamic_labels_note": (
            "J and Z are dynamic signs; static landmark frames alone cannot "
            "capture their motion."
        ),
        "num_features": NUM_FEATURES,
    }
    with LABELS_PATH.open("w", encoding="utf-8") as file:
        json.dump(labels_payload, file, indent=2)

    report_lines = [
        "AI-Based Sign Language Recognition System - Evaluation Report",
        f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Dataset path: {csv_path}",
        f"Valid samples: {summary['valid_rows']}",
        f"Train samples: {len(X_train)} | Test samples: {len(X_test)} ({split_note})",
        f"Model: RandomForestClassifier (n_estimators={NUM_TREES}, random_state={RANDOM_STATE})",
        f"Supported letters ({len(supported_labels)}): {', '.join(supported_labels)}",
        f"Missing letters ({len(summary['missing_letters'])}): {', '.join(summary['missing_letters']) or 'None'}",
        "",
        f"Training Accuracy: {train_accuracy * 100:.2f}%",
        f"Testing Accuracy : {test_accuracy * 100:.2f}%",
        "",
        "Classification Report (Test Set):",
        cls_report,
        "Confusion Matrix (rows = actual, columns = predicted):",
        f"Label order: {supported_labels}",
        str(conf_matrix),
        "",
        "Note on Real-World Accuracy:",
        "If consecutive webcam frames in data/landmarks.csv are very similar,",
        "a random train-test split can show overly optimistic accuracy.",
        "Always test with fresh hand positions, different distances/angles,",
        "and new recording sessions before your exhibition.",
    ]
    report_text = "\n".join(report_lines)

    with REPORT_PATH.open("w", encoding="utf-8") as file:
        file.write(report_text)

    # Display real results in the terminal
    print("\n=== Evaluation Results ===")
    print(f"Training Accuracy : {train_accuracy * 100:.2f}%")
    print(f"Testing Accuracy  : {test_accuracy * 100:.2f}%")
    print("\nClassification Report (Test Set):")
    print(cls_report)
    print("Confusion Matrix (rows = actual, columns = predicted):")
    print(f"Label order: {supported_labels}")
    print(conf_matrix)

    print("\n=== Saved Files ===")
    print(f"Trained model     : {MODEL_PATH}")
    print(f"Supported labels  : {LABELS_PATH}")
    print(f"Evaluation report : {REPORT_PATH}")
    print(
        "\nReminder: If consecutive webcam frames are highly similar, this random\n"
        "split accuracy can look overly optimistic. Test live with fresh hand\n"
        "positions and new recording sessions!"
    )


if __name__ == "__main__":
    try:
        train_model()
    except (RuntimeError, FileNotFoundError, ValueError, OSError) as error:
        print(f"\n[ERROR] {error}", file=sys.stderr)
        sys.exit(1)
