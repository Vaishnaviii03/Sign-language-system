"""
recognition.py
--------------
Hand detection and real-time English alphabet sign recognition module.

What this file does:
- Opens the laptop's default webcam using OpenCV.
- Uses MediaPipe Hands to detect one hand and all 21 landmarks.
- Normalizes the 21 landmarks with utils.normalize_landmarks() (the EXACT same
  normalization used in collect_data.py).
- Loads the trained RandomForestClassifier from models/sign_model.pkl.
- Predicts the alphabet letter with real probability confidence (predict_proba).
- Smooths predictions across consecutive frames to reduce flickering.
- Shows "Uncertain Sign" when confidence is below a configurable threshold.
- Shows "No Hand Detected" when no hand is visible.
- Clearly warns when J or Z is predicted (dynamic signs need motion recognition).

All functions are reusable so they can be imported into collect_data.py and main.py.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, deque
from pathlib import Path

from utils import (
    CSV_HEADERS,
    DYNAMIC_CSV_HEADERS,
    DYNAMIC_LABELS_PATH,
    DYNAMIC_LETTERS,
    DYNAMIC_MODEL_PATH,
    MIN_MOTION_DISTANCE,
    MODELS_DIR,
    SEQUENCE_LENGTH,
    extract_dynamic_frame_points,
    normalize_dynamic_sequence,
    normalize_landmarks,
)

# Default model paths and recognition settings
MODEL_PATH = MODELS_DIR / "sign_model.pkl"
LABELS_PATH = MODELS_DIR / "labels.json"
DEFAULT_CONFIDENCE_THRESHOLD = 0.60  # 60% real confidence threshold
DEFAULT_SMOOTHING_WINDOW = 7         # Number of consecutive frames to smooth over
DEFAULT_DYNAMIC_THRESHOLD = 0.70     # Higher threshold to avoid false J/Z triggers


def check_dependencies():
    """
    Import and return OpenCV (cv2) and MediaPipe (mp).

    Raises a clear RuntimeError with installation instructions if missing.
    """
    missing_packages = []

    try:
        import cv2
    except ImportError:
        cv2 = None
        missing_packages.append("opencv-python")

    try:
        import mediapipe as mp
    except ImportError:
        mp = None
        missing_packages.append("mediapipe")

    if missing_packages:
        missing_list = ", ".join(missing_packages)
        raise RuntimeError(
            f"Missing required package(s): {missing_list}\n"
            "Please activate your Python 3.11 virtual environment and run:\n"
            "    pip install -r requirements.txt"
        )

    return cv2, mp


def load_sign_model(
    model_path: Path = MODEL_PATH,
    labels_path: Path = LABELS_PATH,
):
    """
    Load the trained Scikit-learn model from models/sign_model.pkl using Joblib.

    Returns:
    - (model, supported_labels)

    Raises clear errors if joblib is missing or the model file does not exist yet.
    """
    try:
        import joblib
    except ImportError as error:
        raise RuntimeError(
            "Missing required package: joblib\n"
            "Please activate your Python 3.11 virtual environment and run:\n"
            "    pip install -r requirements.txt"
        ) from error

    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found at: {model_path}\n"
            "Please collect data and train the model first:\n"
            "    1. python collect_data.py\n"
            "    2. python train_model.py"
        )

    try:
        model = joblib.load(model_path)
    except Exception as error:
        raise RuntimeError(
            f"Failed to load model from {model_path}.\n"
            "Try retraining the model with: python train_model.py\n"
            f"Original error: {error}"
        ) from error

    # Load saved label list if available; otherwise read labels from the model.
    supported_labels: list[str] = []
    if labels_path.exists():
        try:
            with labels_path.open("r", encoding="utf-8") as file:
                data = json.load(file)
                supported_labels = list(data.get("labels", []))
        except (OSError, json.JSONDecodeError):
            supported_labels = []

    if not supported_labels and hasattr(model, "classes_"):
        supported_labels = [str(label) for label in model.classes_]

    return model, supported_labels


def initialize_hand_detector(
    max_num_hands: int = 1,
    min_detection_confidence: float = 0.5,
    min_tracking_confidence: float = 0.5,
):
    """
    Create and return a MediaPipe Hands detector plus drawing utilities.
    """
    _, mp = check_dependencies()

    try:
        mp_hands = mp.solutions.hands
        mp_drawing = mp.solutions.drawing_utils

        hands = mp_hands.Hands(
            static_image_mode=False,  # Video mode (faster & smoother)
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        return hands, mp_hands, mp_drawing
    except Exception as error:
        raise RuntimeError(
            "Failed to initialize MediaPipe Hands.\n"
            "Make sure you are using Python 3.11 and mediapipe==0.10.21.\n"
            f"Original error: {error}"
        ) from error


def open_webcam(camera_index: int = 0):
    """
    Open the default webcam (index 0) and return the OpenCV VideoCapture object.

    Uses DirectShow (cv2.CAP_DSHOW) first on Windows 10/11 for reliable webcam
    startup, with automatic fallback to the default backend on all platforms.
    """
    cv2, _ = check_dependencies()

    cap = None
    if sys.platform == "win32" and hasattr(cv2, "CAP_DSHOW"):
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = None

    if cap is None:
        cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open webcam (camera index {camera_index}).\n"
            "Please check:\n"
            "1. No other app (Zoom, Teams, Camera, Meet, etc.) is using the camera.\n"
            "2. Your laptop webcam is connected and enabled.\n"
            "3. Allow Camera access in your OS privacy settings:\n"
            "   - Windows: Settings -> Privacy & security -> Camera\n"
            "   - macOS: System Settings -> Privacy & Security -> Camera"
        )

    success, _ = cap.read()
    if not success:
        cap.release()
        raise RuntimeError(
            "Webcam opened, but no video frame could be read.\n"
            "This usually happens when camera permission is denied.\n"
            "Please allow Camera access for Python / Terminal / VS Code in:\n"
            "   - Windows: Settings -> Privacy & security -> Camera\n"
            "   - macOS: System Settings -> Privacy & Security -> Camera"
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    return cap


def detect_hand(frame, hands):
    """
    Run MediaPipe hand detection on a single OpenCV video frame (BGR format).
    """
    cv2, _ = check_dependencies()

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb_frame.flags.writeable = False
    results = hands.process(rgb_frame)
    rgb_frame.flags.writeable = True
    return results


def get_hand_landmarks(results):
    """
    Extract the first detected hand's landmarks from MediaPipe results.

    Returns (hand_landmarks, landmark_count), or (None, 0) if no hand is visible.
    """
    if results and results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]
        landmark_count = len(hand_landmarks.landmark)
        return hand_landmarks, landmark_count

    return None, 0


def extract_landmark_list(hand_landmarks) -> list[float]:
    """
    Convert the 21 MediaPipe hand landmarks into a flat list of (x, y, z) values.
    """
    if hand_landmarks is None:
        return []

    coords: list[float] = []
    for lm in hand_landmarks.landmark:
        coords.extend([lm.x, lm.y, lm.z])
    return coords


def predict_letter(model, hand_landmarks) -> tuple[str | None, float]:
    """
    Normalize hand landmarks identically to collect_data.py and predict a letter.

    Returns:
    - (predicted_label, confidence) where confidence is a real probability
      from 0.0 to 1.0 returned by model.predict_proba().
      Returns (None, 0.0) if hand_landmarks is None.
    """
    if hand_landmarks is None:
        return None, 0.0

    # Use the exact same wrist-relative + scale normalization used in training.
    try:
        normalized = normalize_landmarks(hand_landmarks)
    except ValueError:
        return None, 0.0

    # Pass a DataFrame with matching feature names when pandas is installed
    # to avoid Scikit-learn feature-name warnings.
    try:
        import pandas as pd

        features = pd.DataFrame([normalized], columns=CSV_HEADERS[1:])
    except ImportError:
        features = [normalized]

    probabilities = model.predict_proba(features)[0]
    best_index = max(range(len(probabilities)), key=lambda i: probabilities[i])
    predicted_label = str(model.classes_[best_index])
    confidence = float(probabilities[best_index])
    return predicted_label, confidence


class PredictionSmoother:
    """
    Smooth predictions across several consecutive frames using majority voting.

    This reduces rapid letter flickering while keeping real model confidence.
    """

    def __init__(self, window_size: int = DEFAULT_SMOOTHING_WINDOW):
        self.window_size = max(1, window_size)
        self.history: deque[tuple[str, float]] = deque(maxlen=self.window_size)

    def update(self, label: str | None, confidence: float) -> tuple[str | None, float]:
        """
        Add a new frame prediction and return the smoothed (label, confidence).
        Clears history if no hand is detected.
        """
        if label is None:
            self.clear()
            return None, 0.0

        self.history.append((label, confidence))

        counts = Counter(item[0] for item in self.history)
        top_label, _ = counts.most_common(1)[0]

        # Average the REAL confidence probabilities for the winning letter
        matching_confidences = [
            conf for lbl, conf in self.history if lbl == top_label
        ]
        avg_confidence = sum(matching_confidences) / len(matching_confidences)
        return top_label, avg_confidence

    def clear(self) -> None:
        """Clear saved prediction history."""
        self.history.clear()


def load_dynamic_model(
    model_path: Path = DYNAMIC_MODEL_PATH,
    labels_path: Path = DYNAMIC_LABELS_PATH,
):
    """
    Optionally load the trained J/Z motion model from models/dynamic_model.pkl.

    Returns (model, supported_labels), or (None, []) if the dynamic model has
    not been trained yet (so static recognition continues to work uninterrupted).
    """
    if not model_path.exists():
        return None, []

    try:
        import joblib

        model = joblib.load(model_path)
    except Exception:
        return None, []

    # Reject mismatched models so live recognition never crashes on shape errors.
    if hasattr(model, "n_features_in_"):
        from utils import DYNAMIC_FEATURES

        if int(model.n_features_in_) != DYNAMIC_FEATURES:
            return None, []

    labels: list[str] = []
    if labels_path.exists():
        try:
            with labels_path.open("r", encoding="utf-8") as file:
                labels = list(json.load(file).get("labels", []))
        except (OSError, json.JSONDecodeError):
            labels = []

    if not labels and hasattr(model, "classes_"):
        labels = [str(lbl) for lbl in model.classes_]

    return model, labels


class DynamicSignRecognizer:
    """
    Rolling-buffer recognizer for dynamic J and Z signs.

    Only returns a prediction when:
    1. A trained dynamic model is loaded.
    2. 20 consecutive frames have been collected.
    3. Hand movement exceeds min_motion (protects static signs from false J/Z).
    4. Model probability meets confidence_threshold.
    Otherwise returns (None, 0.0) so the static classifier remains in control.
    """

    def __init__(
        self,
        model=None,
        sequence_length: int = SEQUENCE_LENGTH,
        confidence_threshold: float = DEFAULT_DYNAMIC_THRESHOLD,
        min_motion: float = MIN_MOTION_DISTANCE,
    ) -> None:
        self.model = model
        self.sequence_length = sequence_length
        self.confidence_threshold = confidence_threshold
        self.min_motion = min_motion
        self.buffer: deque[list[float]] = deque(maxlen=sequence_length)

    def clear(self) -> None:
        """Clear the rolling motion buffer."""
        self.buffer.clear()

    def update(self, hand_landmarks) -> tuple[str | None, float]:
        """Feed one frame of hand landmarks and return (J/Z or None, confidence)."""
        if self.model is None or hand_landmarks is None:
            if hand_landmarks is None:
                self.clear()
            return None, 0.0

        self.buffer.append(extract_dynamic_frame_points(hand_landmarks))
        if len(self.buffer) < self.sequence_length:
            return None, 0.0

        normalized, max_motion = normalize_dynamic_sequence(list(self.buffer))
        if max_motion < self.min_motion:
            return None, 0.0

        try:
            import pandas as pd

            features = pd.DataFrame([normalized], columns=DYNAMIC_CSV_HEADERS[1:])
        except ImportError:
            features = [normalized]

        probabilities = self.model.predict_proba(features)[0]
        best_index = max(range(len(probabilities)), key=lambda i: probabilities[i])
        label = str(self.model.classes_[best_index])
        confidence = float(probabilities[best_index])

        if confidence >= self.confidence_threshold:
            return label, confidence
        return None, 0.0


def draw_hand_info(frame, hand_landmarks, mp_hands, mp_drawing, landmark_count: int):
    """
    Draw hand landmarks, connections, and basic hand-detection status.
    (Kept compatible with collect_data.py.)
    """
    cv2, _ = check_dependencies()

    if hand_landmarks is not None:
        mp_drawing.draw_landmarks(
            frame,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=4),
            mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=2),
        )
        status_text = "Hand Detected"
        status_color = (0, 220, 0)
    else:
        status_text = "No Hand Detected"
        status_color = (0, 0, 255)

    cv2.rectangle(frame, (10, 10), (310, 95), (30, 30, 30), -1)
    cv2.putText(
        frame, status_text, (20, 42),
        cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2, cv2.LINE_AA,
    )
    cv2.putText(
        frame, f"Landmarks: {landmark_count} / 21", (20, 78),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA,
    )

    frame_height = frame.shape[0]
    cv2.putText(
        frame, "Press Q to quit", (15, frame_height - 15),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1, cv2.LINE_AA,
    )
    return frame


def draw_prediction_overlay(
    frame,
    hand_landmarks,
    mp_hands,
    mp_drawing,
    predicted_label: str | None,
    confidence: float,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
):
    """
    Draw hand landmarks, prominent predicted letter, real confidence %,
    status message, and dynamic-sign warning for J and Z.
    """
    cv2, _ = check_dependencies()
    height, width = frame.shape[:2]

    if hand_landmarks is not None:
        mp_drawing.draw_landmarks(
            frame,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=4),
            mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=2),
        )

    # Top dark banner for clear readability
    cv2.rectangle(frame, (10, 10), (width - 10, 115), (25, 25, 25), -1)

    if hand_landmarks is None or predicted_label is None:
        cv2.putText(
            frame, "No Hand Detected", (25, 58),
            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2, cv2.LINE_AA,
        )
        cv2.putText(
            frame, "Show one hand clearly inside the frame", (25, 95),
            cv2.FONT_HERSHEY_SIMPLEX, 0.58, (220, 220, 220), 1, cv2.LINE_AA,
        )
    elif confidence < confidence_threshold:
        cv2.putText(
            frame, f"Uncertain Sign (best: {predicted_label})", (25, 58),
            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 165, 255), 2, cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"Confidence: {confidence * 100:.1f}% (below {confidence_threshold * 100:.0f}% threshold)",
            (25, 95),
            cv2.FONT_HERSHEY_SIMPLEX, 0.58, (220, 220, 220), 1, cv2.LINE_AA,
        )
    else:
        # Prominent predicted letter box on the left
        cv2.rectangle(frame, (20, 20), (115, 105), (0, 150, 0), -1)
        cv2.putText(
            frame, predicted_label, (45, 83),
            cv2.FONT_HERSHEY_SIMPLEX, 2.2, (255, 255, 255), 4, cv2.LINE_AA,
        )
        cv2.putText(
            frame, f"Predicted: {predicted_label}", (135, 54),
            cv2.FONT_HERSHEY_SIMPLEX, 0.95, (0, 255, 0), 2, cv2.LINE_AA,
        )
        cv2.putText(
            frame, f"Confidence: {confidence * 100:.1f}%", (135, 92),
            cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA,
        )

        # Clear notice for dynamic signs J and Z
        if predicted_label in DYNAMIC_LETTERS:
            cv2.rectangle(frame, (10, 125), (width - 10, 158), (0, 100, 200), -1)
            cv2.putText(
                frame,
                f"Note: '{predicted_label}' is a DYNAMIC sign - motion recognition required",
                (20, 147),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA,
            )

    # Bottom quit hint
    cv2.rectangle(frame, (0, height - 34), (width, height), (25, 25, 25), -1)
    cv2.putText(
        frame, "Press Q to quit", (15, height - 11),
        cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 240, 240), 1, cv2.LINE_AA,
    )
    return frame


def run_webcam_test(camera_index: int = 0) -> None:
    """
    Hand-detection-only webcam test (no ML model required).
    Press 'Q' to close safely.
    """
    cv2, _ = check_dependencies()
    cap = None
    hands = None

    try:
        hands, mp_hands, mp_drawing = initialize_hand_detector(max_num_hands=1)
        cap = open_webcam(camera_index)
        window_name = "Hand Detection Test - Sign Language Recognition"

        while True:
            success, frame = cap.read()
            if not success:
                break
            frame = cv2.flip(frame, 1)
            results = detect_hand(frame, hands)
            hand_landmarks, landmark_count = get_hand_landmarks(results)
            frame = draw_hand_info(frame, hand_landmarks, mp_hands, mp_drawing, landmark_count)
            cv2.imshow(window_name, frame)
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), ord("Q")):
                break
    except KeyboardInterrupt:
        print("\nInterrupted by user.")
    except RuntimeError as error:
        print(f"\n[ERROR] {error}", file=sys.stderr)
    finally:
        if cap is not None:
            cap.release()
        if hands is not None:
            hands.close()
        cv2.destroyAllWindows()


def run_realtime_recognition(
    camera_index: int = 0,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    smoothing_window: int = DEFAULT_SMOOTHING_WINDOW,
) -> None:
    """
    Run real-time English alphabet sign recognition using models/sign_model.pkl.

    Press 'Q' (or 'q') to exit safely.
    """
    cv2, _ = check_dependencies()
    model, supported_labels = load_sign_model(MODEL_PATH, LABELS_PATH)
    smoother = PredictionSmoother(window_size=smoothing_window)
    last_spoken_letter: str | None = None

    from speech import enqueue_speech, shutdown_speech

    print(f"Loaded model from: {MODEL_PATH}")
    print(f"Supported letters ({len(supported_labels)}): {', '.join(supported_labels)}")
    print(f"Confidence threshold: {confidence_threshold * 100:.0f}%")
    print(f"Smoothing window: {smoothing_window} frames")
    print("Note: J and Z are dynamic signs and require a separate motion module.")
    print("Press 'Q' in the video window to quit.")

    cap = None
    hands = None

    try:
        hands, mp_hands, mp_drawing = initialize_hand_detector(max_num_hands=1)
        cap = open_webcam(camera_index)
        window_name = "Real-Time Sign Language Recognition"

        while True:
            success, frame = cap.read()
            if not success:
                print("Warning: Failed to read a frame from the webcam. Stopping.")
                break

            frame = cv2.flip(frame, 1)

            results = detect_hand(frame, hands)
            hand_landmarks, _ = get_hand_landmarks(results)

            raw_label, raw_confidence = predict_letter(model, hand_landmarks)
            smooth_label, smooth_confidence = smoother.update(raw_label, raw_confidence)

            # Automatic offline voice output via non-blocking FIFO speech queue:
            # - Reset when no hand is visible so showing the same letter again speaks it.
            # - Never speak low-confidence predictions.
            # - Queue every NEW confident letter (e.g. B -> A -> C -> F) without repeating.
            if hand_landmarks is None or smooth_label is None:
                last_spoken_letter = None
            elif (
                smooth_confidence >= confidence_threshold
                and smooth_label != last_spoken_letter
            ):
                last_spoken_letter = smooth_label
                enqueue_speech(smooth_label)

            annotated_frame = draw_prediction_overlay(
                frame=frame,
                hand_landmarks=hand_landmarks,
                mp_hands=mp_hands,
                mp_drawing=mp_drawing,
                predicted_label=smooth_label,
                confidence=smooth_confidence,
                confidence_threshold=confidence_threshold,
            )

            cv2.imshow(window_name, annotated_frame)

            if (cv2.waitKey(1) & 0xFF) in (ord("q"), ord("Q")):
                print("Closing webcam...")
                break

    except KeyboardInterrupt:
        print("\nInterrupted by user. Closing webcam...")
    except (RuntimeError, FileNotFoundError, ValueError) as error:
        print(f"\n[ERROR] {error}", file=sys.stderr)
    finally:
        shutdown_speech()
        if cap is not None:
            cap.release()
        if hands is not None:
            hands.close()
        cv2.destroyAllWindows()
        print("Webcam released and windows closed.")


if __name__ == "__main__":
    try:
        run_realtime_recognition()
    except (RuntimeError, FileNotFoundError, ValueError) as error:
        print(f"\n[ERROR] {error}", file=sys.stderr)
        sys.exit(1)
