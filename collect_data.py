"""
collect_data.py
---------------
Dataset collection script for English alphabet fingerspelling (A to Z).

What this file does:
- Reuses MediaPipe hand detection functions from recognition.py.
- Normalizes all 21 hand landmarks relative to the wrist and hand scale.
- Appends validated rows to data/landmarks.csv with columns:
  label, x0, y0, z0, x1, y1, z1, ..., x20, y20, z20.

Keyboard controls in the webcam window:
- C : Capture a batch of varied samples for the current letter.
- N : Switch to the next letter (A -> B -> ... -> Z -> A).
- P : Switch to the previous letter (A -> Z -> ...).
- R : Reset the current session capture counter (does NOT delete saved CSV data).
- Q : Quit safely.

Important note about J and Z:
- J and Z are DYNAMIC fingerspelling signs that require motion.
- A single static frame cannot reliably represent their movement.
- This script can still record static starting poses for completeness, but
  J and Z are clearly flagged as needing a separate motion-recognition module later.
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
    CSV_HEADERS,
    DYNAMIC_LETTERS,
    LANDMARKS_CSV,
    LETTERS,
    NUM_FEATURES,
    normalize_landmarks,
)

# Collection settings (easy to change for your exhibition demo)
TARGET_SAMPLES_PER_LETTER = 120   # Within recommended 100-150 samples per letter
BATCH_SIZE = 20                   # Samples captured each time you press C
CAPTURE_DELAY_SECONDS = 0.15      # Small pause between frames to avoid duplicates


def ensure_csv_file(csv_path: Path = LANDMARKS_CSV) -> None:
    """
    Create data/landmarks.csv with the correct header row if it does not exist
    or if the file is empty. Never deletes existing data.
    """
    csv_path.parent.mkdir(parents=True, exist_ok=True)

    needs_header = (not csv_path.exists()) or (csv_path.stat().st_size == 0)
    if needs_header:
        with csv_path.open(mode="w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(CSV_HEADERS)


def count_samples_by_letter(csv_path: Path = LANDMARKS_CSV) -> dict[str, int]:
    """
    Count how many valid rows are already saved for each letter A-Z.
    """
    counts = {letter: 0 for letter in LETTERS}
    if not csv_path.exists():
        return counts

    expected_len = 1 + NUM_FEATURES  # label + 63 features
    with csv_path.open(mode="r", newline="", encoding="utf-8") as file:
        reader = csv.reader(file)
        header = next(reader, None)
        if not header:
            return counts

        for row in reader:
            if len(row) == expected_len and row[0] in counts:
                counts[row[0]] += 1

    return counts


def append_landmark_sample(
    label: str,
    normalized_coords: list[float],
    csv_path: Path = LANDMARKS_CSV,
) -> None:
    """
    Validate and append one sample row to data/landmarks.csv.

    Prevents corrupted or incomplete rows from being written.
    """
    label = label.strip().upper()
    if label not in LETTERS:
        raise ValueError(f"Invalid label '{label}'. Must be a letter from A to Z.")

    if len(normalized_coords) != NUM_FEATURES:
        raise ValueError(
            f"Incomplete sample: expected {NUM_FEATURES} values, got {len(normalized_coords)}."
        )

    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in normalized_coords):
        raise ValueError("Invalid sample: coordinates must all be finite numbers.")

    ensure_csv_file(csv_path)

    row = [label] + list(normalized_coords)
    if len(row) != len(CSV_HEADERS):
        raise ValueError(
            f"CSV row length mismatch: expected {len(CSV_HEADERS)}, got {len(row)}."
        )

    with csv_path.open(mode="a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(row)
        file.flush()


def prompt_starting_letter() -> str:
    """
    Ask the user to enter a starting target letter from A to Z.
    """
    print("\n=== Sign Language Dataset Collector (A-Z) ===")
    print(f"Target samples per letter: {TARGET_SAMPLES_PER_LETTER} (recommended: 100-150)")
    print("Note: J and Z are dynamic (moving) signs and need motion recognition later.\n")

    while True:
        user_input = input("Enter starting target letter (A-Z): ").strip().upper()
        if user_input in LETTERS:
            if user_input in DYNAMIC_LETTERS:
                print(
                    f"Notice: '{user_input}' is a DYNAMIC sign. "
                    "Static frames only capture a pose, not the full movement."
                )
            return user_input
        print("Invalid input. Please enter a single English letter from A to Z.")


def draw_collection_overlay(
    frame,
    cv2,
    target_letter: str,
    saved_count: int,
    session_count: int,
    is_capturing: bool,
    batch_progress: int,
):
    """
    Draw collection progress, target letter, dynamic-sign warning, and controls.
    """
    height, width = frame.shape[:2]

    # Top-right info card for target letter and sample progress
    cv2.rectangle(frame, (width - 285, 10), (width - 10, 125), (30, 30, 30), -1)

    cv2.putText(
        frame,
        f"Target: {target_letter}",
        (width - 270, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (0, 255, 255),  # Yellow in BGR
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Saved: {saved_count} / {TARGET_SAMPLES_PER_LETTER}",
        (width - 270, 74),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Session count: {session_count}",
        (width - 270, 102),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (200, 220, 255),
        1,
        cv2.LINE_AA,
    )

    # Clear warning when J or Z is selected
    if target_letter in DYNAMIC_LETTERS:
        cv2.rectangle(frame, (10, 105), (width - 10, 138), (0, 100, 200), -1)
        cv2.putText(
            frame,
            f"DYNAMIC SIGN ({target_letter}): static pose only - motion module needed later",
            (18, 127),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    # Show active capture banner and tip to vary hand angle/position/distance
    if is_capturing:
        banner_y = 148 if target_letter in DYNAMIC_LETTERS else 108
        cv2.rectangle(frame, (10, banner_y), (width - 10, banner_y + 34), (0, 150, 0), -1)
        cv2.putText(
            frame,
            f"CAPTURING {batch_progress}/{BATCH_SIZE} - Move hand slightly (angle, distance, position)",
            (16, banner_y + 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    # Bottom controls bar (overwrites the tiny Q hint neatly)
    cv2.rectangle(frame, (0, height - 38), (width, height), (25, 25, 25), -1)
    cv2.putText(
        frame,
        "C: Capture Batch | N: Next | P: Prev | R: Reset Counter | Q: Quit",
        (14, height - 13),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )

    return frame


def collect_data(start_letter: str | None = None, camera_index: int = 0) -> None:
    """
    Main interactive webcam loop for collecting A-Z landmark samples.
    """
    cv2, _ = check_dependencies()
    ensure_csv_file(LANDMARKS_CSV)

    if start_letter is None:
        start_letter = prompt_starting_letter()
    else:
        start_letter = start_letter.strip().upper()
        if start_letter not in LETTERS:
            raise ValueError(f"Invalid starting letter: {start_letter}")

    letter_index = LETTERS.index(start_letter)
    counts = count_samples_by_letter(LANDMARKS_CSV)
    session_counts = {letter: 0 for letter in LETTERS}

    is_capturing = False
    batch_captured = 0
    last_capture_time = 0.0

    cap = None
    hands = None

    try:
        hands, mp_hands, mp_drawing = initialize_hand_detector(max_num_hands=1)
        cap = open_webcam(camera_index)

        print(f"\nSaving samples to: {LANDMARKS_CSV}")
        print("Controls: C=Capture batch | N=Next letter | P=Prev letter | R=Reset counter | Q=Quit")

        window_name = "Dataset Collector - Sign Language Recognition"

        while True:
            success, frame = cap.read()
            if not success:
                print("Warning: Could not read frame from webcam. Stopping.")
                break

            # Mirror frame for natural movement
            frame = cv2.flip(frame, 1)

            results = detect_hand(frame, hands)
            hand_landmarks, landmark_count = get_hand_landmarks(results)

            target_letter = LETTERS[letter_index]

            # Capture one sample at a time with a small delay to reduce duplicate frames
            if is_capturing:
                now = time.time()
                if hand_landmarks is not None and (now - last_capture_time) >= CAPTURE_DELAY_SECONDS:
                    try:
                        normalized = normalize_landmarks(hand_landmarks)
                        append_landmark_sample(target_letter, normalized, LANDMARKS_CSV)
                        counts[target_letter] += 1
                        session_counts[target_letter] += 1
                        batch_captured += 1
                        last_capture_time = now
                    except (ValueError, OSError) as err:
                        print(f"[WARNING] Skipped sample: {err}")

                    if batch_captured >= BATCH_SIZE:
                        is_capturing = False
                        batch_captured = 0
                        print(
                            f"Captured batch of {BATCH_SIZE} for '{target_letter}'. "
                            f"Total saved: {counts[target_letter]}/{TARGET_SAMPLES_PER_LETTER}"
                        )

            # Draw hand landmarks (from recognition.py) and collection UI
            frame = draw_hand_info(frame, hand_landmarks, mp_hands, mp_drawing, landmark_count)
            frame = draw_collection_overlay(
                frame=frame,
                cv2=cv2,
                target_letter=target_letter,
                saved_count=counts[target_letter],
                session_count=session_counts[target_letter],
                is_capturing=is_capturing,
                batch_progress=batch_captured,
            )

            cv2.imshow(window_name, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q")):
                print("Exiting dataset collector...")
                break
            elif key in (ord("c"), ord("C")):
                if hand_landmarks is None:
                    print("No hand detected! Show your hand clearly before pressing C.")
                elif not is_capturing:
                    is_capturing = True
                    batch_captured = 0
                    last_capture_time = 0.0
                    print(
                        f"Capturing {BATCH_SIZE} samples for '{target_letter}'... "
                        "Slightly change hand position, distance, and angle!"
                    )
            elif key in (ord("n"), ord("N")):
                is_capturing = False
                batch_captured = 0
                letter_index = (letter_index + 1) % len(LETTERS)
                next_letter = LETTERS[letter_index]
                print(f"Switched to letter: {next_letter} (Saved: {counts[next_letter]})")
                if next_letter in DYNAMIC_LETTERS:
                    print(f"  Note: '{next_letter}' is a dynamic sign (static pose only).")
            elif key in (ord("p"), ord("P")):
                is_capturing = False
                batch_captured = 0
                letter_index = (letter_index - 1) % len(LETTERS)
                prev_letter = LETTERS[letter_index]
                print(f"Switched to letter: {prev_letter} (Saved: {counts[prev_letter]})")
                if prev_letter in DYNAMIC_LETTERS:
                    print(f"  Note: '{prev_letter}' is a dynamic sign (static pose only).")
            elif key in (ord("r"), ord("R")):
                is_capturing = False
                batch_captured = 0
                session_counts[target_letter] = 0
                print(
                    f"Reset session capture counter for '{target_letter}'. "
                    "(Previously saved CSV rows are preserved.)"
                )

    except KeyboardInterrupt:
        print("\nInterrupted by user. Closing safely...")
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
    collect_data()
