"""
collect_dynamic_data.py
-----------------------
Separate dataset collection script for DYNAMIC fingerspelling signs: J and Z.

How it works:
- Reuses MediaPipe hand detection from recognition.py.
- Records short 20-frame sequences of (wrist, index tip, pinky tip) motion.
- Normalizes each sequence relative to its starting position and gesture size.
- Saves validated 120-feature rows into data/dynamic_sequences.csv.

Keyboard controls:
- C : Start recording a 20-frame motion sequence (short countdown included).
- J : Switch target sign to J.
- Z : Switch target sign to Z.
- Q : Quit safely.

Note:
- Does NOT modify data/landmarks.csv or interfere with static A-Z data.
"""

from __future__ import annotations

import csv
import math
import sys
import time
from pathlib import Path

from recognition import (
    check_dependencies,
    detect_hand,
    draw_hand_info,
    get_hand_landmarks,
    initialize_hand_detector,
    open_webcam,
)
from utils import (
    DYNAMIC_CSV,
    DYNAMIC_CSV_HEADERS,
    DYNAMIC_FEATURES,
    MIN_MOTION_DISTANCE,
    SEQUENCE_LENGTH,
    extract_dynamic_frame_points,
    normalize_dynamic_sequence,
)

DYNAMIC_TARGET_LETTERS = ("J", "Z")
TARGET_SEQUENCES_PER_SIGN = 30    # Recommended starting dataset per dynamic sign
COUNTDOWN_SECONDS = 1.5           # Brief pause to get ready before tracing
FRAME_INTERVAL_SECONDS = 0.04     # ~25 fps -> ~0.8s per gesture sequence


def ensure_dynamic_csv(csv_path: Path = DYNAMIC_CSV) -> None:
    """Create data/dynamic_sequences.csv with headers if missing or empty."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if (not csv_path.exists()) or (csv_path.stat().st_size == 0):
        with csv_path.open("w", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow(DYNAMIC_CSV_HEADERS)


def count_dynamic_sequences(csv_path: Path = DYNAMIC_CSV) -> dict[str, int]:
    """Count how many valid sequences are already saved for J and Z."""
    counts = {letter: 0 for letter in DYNAMIC_TARGET_LETTERS}
    if not csv_path.exists():
        return counts

    expected_len = 1 + DYNAMIC_FEATURES
    with csv_path.open("r", newline="", encoding="utf-8") as file:
        reader = csv.reader(file)
        header = next(reader, None)
        if not header:
            return counts
        for row in reader:
            if len(row) == expected_len and row[0] in counts:
                counts[row[0]] += 1
    return counts


def append_dynamic_sequence(
    label: str,
    normalized_sequence: list[float],
    csv_path: Path = DYNAMIC_CSV,
) -> None:
    """Validate and append one 120-feature motion sequence to CSV."""
    label = label.strip().upper()
    if label not in DYNAMIC_TARGET_LETTERS:
        raise ValueError(f"Invalid dynamic label '{label}'. Must be J or Z.")

    if len(normalized_sequence) != DYNAMIC_FEATURES:
        raise ValueError(
            f"Expected {DYNAMIC_FEATURES} features, got {len(normalized_sequence)}."
        )

    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in normalized_sequence):
        raise ValueError("Sequence contains invalid (non-finite) values.")

    ensure_dynamic_csv(csv_path)
    with csv_path.open("a", newline="", encoding="utf-8") as file:
        csv.writer(file).writerow([label] + list(normalized_sequence))
        file.flush()


def collect_dynamic_data(camera_index: int = 0) -> None:
    """Interactive webcam loop to collect motion sequences for J and Z."""
    cv2, _ = check_dependencies()
    ensure_dynamic_csv(DYNAMIC_CSV)

    counts = count_dynamic_sequences(DYNAMIC_CSV)
    target_letter = "J"

    state = "idle"  # "idle" -> "countdown" -> "recording"
    countdown_start = 0.0
    last_frame_time = 0.0
    recorded_frames: list[list[float]] = []

    cap = None
    hands = None

    try:
        hands, mp_hands, mp_drawing = initialize_hand_detector(max_num_hands=1)
        cap = open_webcam(camera_index)
        window_name = "Dynamic Sign Collector (J & Z)"

        print("\n=== Dynamic Sign Sequence Collector (J & Z) ===")
        print(f"Saving sequences to: {DYNAMIC_CSV}")
        print("Controls: C=Record sequence | J=Select J | Z=Select Z | Q=Quit")

        while True:
            success, frame = cap.read()
            if not success:
                print("Warning: Failed to read frame from webcam. Stopping.")
                break

            frame = cv2.flip(frame, 1)
            results = detect_hand(frame, hands)
            hand_landmarks, landmark_count = get_hand_landmarks(results)

            now = time.time()
            banner_text = ""
            banner_color = (30, 30, 30)

            if state == "countdown":
                remaining = COUNTDOWN_SECONDS - (now - countdown_start)
                if remaining > 0:
                    banner_text = f"GET READY to trace '{target_letter}' in {remaining:.1f}s..."
                    banner_color = (0, 140, 220)
                else:
                    state = "recording"
                    recorded_frames = []
                    last_frame_time = 0.0
            elif state == "recording":
                if hand_landmarks is None:
                    state = "idle"
                    recorded_frames = []
                    print("Hand lost during recording. Sequence cancelled - try again.")
                elif (now - last_frame_time) >= FRAME_INTERVAL_SECONDS:
                    recorded_frames.append(extract_dynamic_frame_points(hand_landmarks))
                    last_frame_time = now

                banner_text = f"RECORDING '{target_letter}': {len(recorded_frames)}/{SEQUENCE_LENGTH} - Trace now!"
                banner_color = (0, 150, 0)

                if len(recorded_frames) >= SEQUENCE_LENGTH:
                    try:
                        normalized, max_motion = normalize_dynamic_sequence(recorded_frames)
                        if max_motion < MIN_MOTION_DISTANCE:
                            print(
                                f"Too little movement ({max_motion:.3f} < {MIN_MOTION_DISTANCE}). "
                                "Please trace the letter more clearly and try again."
                            )
                        else:
                            append_dynamic_sequence(target_letter, normalized, DYNAMIC_CSV)
                            counts[target_letter] += 1
                            print(
                                f"Saved sequence for '{target_letter}' "
                                f"(motion={max_motion:.3f}, total={counts[target_letter]}/{TARGET_SEQUENCES_PER_SIGN})"
                            )
                    except (ValueError, OSError) as err:
                        print(f"[WARNING] Sequence skipped: {err}")
                    state = "idle"
                    recorded_frames = []

            # Draw base landmarks and status
            frame = draw_hand_info(frame, hand_landmarks, mp_hands, mp_drawing, landmark_count)
            height, width = frame.shape[:2]

            # Top-right target panel
            cv2.rectangle(frame, (width - 270, 10), (width - 10, 105), (30, 30, 30), -1)
            cv2.putText(
                frame, f"Dynamic: {target_letter}", (width - 255, 44),
                cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2, cv2.LINE_AA,
            )
            cv2.putText(
                frame, f"Saved: {counts[target_letter]} / {TARGET_SEQUENCES_PER_SIGN}",
                (width - 255, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA,
            )

            if banner_text:
                cv2.rectangle(frame, (10, 112), (width - 10, 148), banner_color, -1)
                cv2.putText(
                    frame, banner_text, (18, 137),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA,
                )

            # Bottom controls bar
            cv2.rectangle(frame, (0, height - 38), (width, height), (25, 25, 25), -1)
            cv2.putText(
                frame,
                "C: Record Sequence | J: Select J | Z: Select Z | Q: Quit",
                (14, height - 13),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA,
            )

            cv2.imshow(window_name, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                break
            elif key in (ord("j"), ord("J")) and state == "idle":
                target_letter = "J"
                print(f"Selected J (Saved: {counts['J']})")
            elif key in (ord("z"), ord("Z")) and state == "idle":
                target_letter = "Z"
                print(f"Selected Z (Saved: {counts['Z']})")
            elif key in (ord("c"), ord("C")) and state == "idle":
                if hand_landmarks is None:
                    print("Show your hand clearly before pressing C.")
                else:
                    state = "countdown"
                    countdown_start = time.time()
                    print(f"Get ready to trace '{target_letter}' in {COUNTDOWN_SECONDS}s...")

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    except (RuntimeError, ValueError, OSError) as error:
        print(f"\n[ERROR] {error}", file=sys.stderr)
    finally:
        if cap is not None:
            cap.release()
        if hands is not None:
            hands.close()
        cv2.destroyAllWindows()
        print("Webcam released and windows closed.")


if __name__ == "__main__":
    collect_dynamic_data()
