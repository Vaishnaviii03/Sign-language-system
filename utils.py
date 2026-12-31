"""
utils.py
--------
Shared constants and helper functions for the AI-Based Sign Language Recognition System.
"""

from __future__ import annotations

import math
from pathlib import Path

# Project paths (relative to this file so scripts work from any folder)
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
LANDMARKS_CSV = DATA_DIR / "landmarks.csv"
DYNAMIC_CSV = DATA_DIR / "dynamic_sequences.csv"
DYNAMIC_MODEL_PATH = MODELS_DIR / "dynamic_model.pkl"
DYNAMIC_LABELS_PATH = MODELS_DIR / "dynamic_labels.json"
DYNAMIC_REPORT_PATH = MODELS_DIR / "dynamic_evaluation_report.txt"

# English alphabet letters A to Z
LETTERS = [chr(code) for code in range(ord("A"), ord("Z") + 1)]

# J and Z involve hand movement (motion), not just a single static pose.
# They need a separate motion-recognition module later.
DYNAMIC_LETTERS = {"J", "Z"}

# MediaPipe Hands provides 21 landmarks with (x, y, z) coordinates each.
NUM_LANDMARKS = 21
NUM_FEATURES = NUM_LANDMARKS * 3  # 63 coordinate values

# Exact CSV column names: label, x0, y0, z0, ..., x20, y20, z20
CSV_HEADERS = ["label"] + [
    f"{axis}{i}" for i in range(NUM_LANDMARKS) for axis in ("x", "y", "z")
]

# Dynamic sign (J and Z) sequence settings
SEQUENCE_LENGTH = 20               # Number of frames recorded per motion sequence
DYNAMIC_KEYPOINTS = (0, 8, 20)     # Wrist (0), Index tip (8), Pinky tip (20)
DYNAMIC_FEATURES = SEQUENCE_LENGTH * len(DYNAMIC_KEYPOINTS) * 2  # 20 * 3 * 2 = 120
MIN_MOTION_DISTANCE = 0.08         # Minimum movement to trigger dynamic J/Z check

DYNAMIC_CSV_HEADERS = ["label"] + [
    f"f{frame}_{axis}{kp}"
    for frame in range(SEQUENCE_LENGTH)
    for kp in DYNAMIC_KEYPOINTS
    for axis in ("x", "y")
]


def normalize_landmark_coords(raw_coords: list[float]) -> list[float]:
    """
    Normalize a flat list of 63 landmark coordinates (x0, y0, z0, ..., x20, y20, z20).

    Steps:
    1. Subtract the wrist coordinate (landmark 0) from every landmark so the
       hand's position in the camera frame does not matter.
    2. Divide by the largest absolute coordinate value so hand size / distance
       from the camera has less effect.

    Returns a new list of 63 normalized floats.
    Raises ValueError if the input does not contain exactly 63 finite numbers.
    """
    if len(raw_coords) != NUM_FEATURES:
        raise ValueError(
            f"Expected {NUM_FEATURES} landmark values, but got {len(raw_coords)}."
        )

    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in raw_coords):
        raise ValueError("Landmark coordinates contain invalid (non-finite) values.")

    wrist_x, wrist_y, wrist_z = raw_coords[0], raw_coords[1], raw_coords[2]

    relative_coords: list[float] = []
    for i in range(0, NUM_FEATURES, 3):
        relative_coords.extend(
            [
                raw_coords[i] - wrist_x,
                raw_coords[i + 1] - wrist_y,
                raw_coords[i + 2] - wrist_z,
            ]
        )

    max_value = max(abs(value) for value in relative_coords)
    if max_value == 0:
        raise ValueError("All normalized coordinates are zero; invalid hand data.")

    return [round(value / max_value, 6) for value in relative_coords]


def normalize_landmarks(hand_landmarks) -> list[float]:
    """
    Extract and normalize all 21 landmarks from a MediaPipe hand_landmarks object.
    """
    if hand_landmarks is None or len(hand_landmarks.landmark) != NUM_LANDMARKS:
        raise ValueError(
            f"Expected a hand with {NUM_LANDMARKS} landmarks."
        )

    raw_coords: list[float] = []
    for lm in hand_landmarks.landmark:
        raw_coords.extend([lm.x, lm.y, lm.z])

    return normalize_landmark_coords(raw_coords)


def extract_dynamic_frame_points(hand_landmarks) -> list[float]:
    """
    Extract (x, y) positions of the wrist (0), index tip (8), and pinky tip (20)
    from a single MediaPipe hand_landmarks object.

    Returns 6 floats: [x0, y0, x8, y8, x20, y20].
    """
    if hand_landmarks is None or len(hand_landmarks.landmark) != NUM_LANDMARKS:
        raise ValueError(f"Expected a hand with {NUM_LANDMARKS} landmarks.")

    points: list[float] = []
    for kp in DYNAMIC_KEYPOINTS:
        lm = hand_landmarks.landmark[kp]
        points.extend([lm.x, lm.y])
    return points


def normalize_dynamic_sequence(
    frame_points_list: list[list[float]],
) -> tuple[list[float], float]:
    """
    Convert a sequence of 20 frames (each with 6 values: x0, y0, x8, y8, x20, y20)
    into a position- and scale-normalized flat list of 120 motion features.

    Steps:
    1. Subtract frame 0's coordinates from every frame so the starting position
       in the webcam frame does not matter.
    2. Measure the maximum movement distance across the whole sequence.
    3. Divide by that maximum distance so small and large gestures look similar.

    Returns:
    - (normalized_features, max_motion_distance)
    """
    if len(frame_points_list) != SEQUENCE_LENGTH:
        raise ValueError(
            f"Expected {SEQUENCE_LENGTH} frames, but got {len(frame_points_list)}."
        )

    for frame_pts in frame_points_list:
        if len(frame_pts) != len(DYNAMIC_KEYPOINTS) * 2:
            raise ValueError("Each dynamic frame must contain 6 (x, y) coordinates.")

    start = frame_points_list[0]
    relative_values: list[float] = []
    for frame_pts in frame_points_list:
        for i in range(len(start)):
            relative_values.append(frame_pts[i] - start[i])

    if not all(math.isfinite(v) for v in relative_values):
        raise ValueError("Dynamic sequence contains non-finite values.")

    max_motion = max(abs(v) for v in relative_values)
    if max_motion == 0:
        return [0.0] * DYNAMIC_FEATURES, 0.0

    normalized = [round(v / max_motion, 6) for v in relative_values]
    return normalized, max_motion
