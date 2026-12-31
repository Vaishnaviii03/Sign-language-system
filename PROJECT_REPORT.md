# AI-Based Sign Language Recognition System
### School Computer Science Exhibition — Project Report

> **Important Scope Clarification:** This project recognizes **English alphabet fingerspelling (A–Z)** letter by letter so users can construct words and hear them spoken aloud. It is **not** a complete grammatical sign language translation system.

---

## 1. Abstract

Communication between people who use sign language and people who do not know sign language can be difficult in daily life. This project presents a software-only, beginner-friendly **AI-Based Sign Language Recognition System** built using a normal laptop webcam, Python, OpenCV, MediaPipe, Scikit-learn, Tkinter, and `pyttsx3`. The system detects one hand, extracts 21 hand landmarks, normalizes them so hand position and size matter less, predicts the English alphabet letter using a Random Forest machine learning model, displays real prediction confidence, lets users construct words, and reads those words aloud **offline** without internet connectivity or paid APIs.

---

## 2. Introduction

Sign language uses hand shapes, finger positions, and movement to communicate. One of its simplest building blocks is **fingerspelling**, where each letter of the English alphabet (A–Z) has its own hand sign. With modern computer vision tools like MediaPipe and lightweight machine learning libraries like Scikit-learn, it is now possible to build a real-time fingerspelling recognizer on an ordinary school laptop without expensive gloves, sensors, or external hardware.

---

## 3. Problem Statement

People who do not know sign language often struggle to understand fingerspelled words. Traditional assistive hardware (such as sensor gloves) is costly and inconvenient. There is a need for a simple, affordable, offline, software-only prototype that uses only a laptop webcam to recognize English alphabet hand signs, build words, and convert those words into speech.

---

## 4. Objectives

- Detect a single human hand in real time using a standard laptop webcam.
- Extract all **21 3D hand landmarks** using MediaPipe Hands.
- Normalize hand landmarks to reduce the effect of camera position and distance.
- Train a **RandomForestClassifier** (Scikit-learn) on user-collected landmark data.
- Display the predicted letter along with its **real probability confidence (%)**.
- Provide prediction smoothing across frames to reduce flickering.
- Flag uncertain predictions (`Uncertain Sign`) when confidence falls below 60%.
- Include a separate optional motion-sequence module for dynamic letters **J** and **Z**.
- Allow users to construct words (**Add Letter**, **Backspace**, **Clear**) and speak them aloud **offline** (`pyttsx3`).
- Present everything in a clean, attractive **Tkinter** graphical user interface.

---

## 5. Existing System

- Many existing solutions rely on **special hardware** such as flex-sensor gloves or depth cameras, making them expensive for students.
- Cloud-based AI translation tools require **active internet connections** or **paid APIs**.
- Full deep-learning video systems (e.g., large CNN/LSTM models) are complex, slow on normal laptops, and difficult for beginners to train or explain.

---

## 6. Proposed System

The proposed system is a **100% software-only, offline desktop application** running on a standard laptop:

- Uses **MediaPipe Hands** to convert each webcam frame into 21 structured landmark coordinates instead of feeding raw pixels into a heavy neural network.
- Uses a **RandomForestClassifier** saved locally with Joblib (`models/sign_model.pkl`).
- Uses a separate **20-frame motion sequence model** (`models/dynamic_model.pkl`) as an optional extension for dynamic letters **J** and **Z**.
- Provides a **Tkinter GUI** with a non-blocking `after()` webcam loop.
- Uses **`pyttsx3`** on a background thread for offline text-to-speech.

---

## 7. Software Requirements

- **Operating System:** macOS (tested environment), Windows, or Linux
- **Python Version:** Python **3.11** (Tkinter is built in)
- **Python Libraries (`requirements.txt`):**
  - `opencv-python==4.10.0.84`
  - `mediapipe==0.10.21`
  - `numpy==1.26.4`
  - `pandas==2.2.3`
  - `scikit-learn==1.5.2`
  - `joblib==1.4.2`
  - `pyttsx3==2.98`
  - `protobuf>=4.25.3,<5`

---

## 8. Hardware Requirements

- A standard laptop or desktop computer
- Built-in or USB webcam (640×480 or higher)
- Laptop speakers or headphones (for offline text-to-speech)
- No special gloves, sensors, microcontrollers, or internet required during demonstration

---

## 9. Technologies Used

| Technology | Purpose in This Project |
| --- | --- |
| **Python 3.11** | Main programming language |
| **OpenCV** | Opens the webcam, flips frames, draws overlays, encodes preview images |
| **MediaPipe 0.10.21** | Detects one hand and extracts 21 3D hand landmarks |
| **NumPy** | Fast numerical checks and array handling |
| **Pandas** | Loads, cleans, and validates CSV datasets |
| **Scikit-learn** | Trains and evaluates `RandomForestClassifier` models |
| **Joblib** | Saves and loads trained `.pkl` model files |
| **Tkinter** | Builds the dark blue, white, and teal graphical user interface |
| **pyttsx3** | Converts constructed words into audible speech offline |

---

## 10. System Architecture

The application follows a modular design where each Python file has one clear job:

1. **Input Layer:** Webcam captures live frames via OpenCV (`recognition.py`).
2. **Feature Extraction & Normalization Layer:** MediaPipe detects 21 hand landmarks, and `utils.py` normalizes them relative to the wrist and hand scale.
3. **Classification Layer:**
   - *Static classifier:* `models/sign_model.pkl` predicts A–Z poses from 63 normalized landmark features and outputs real `predict_proba()` confidence.
   - *Optional dynamic classifier:* `models/dynamic_model.pkl` analyzes a 20-frame rolling buffer (120 motion features) to recognize **J** and **Z** only when meaningful movement occurs.
4. **Smoothing Layer:** `PredictionSmoother` performs majority voting over 7 consecutive frames to prevent flickering.
5. **Presentation & Output Layer:** `main.py` displays the live video, predicted letter, confidence, and word-building controls, and sends words to `speech.py` for offline audio output.

---

## 11. Data Collection Methodology

### Static Dataset (`collect_data.py` → `data/landmarks.csv`)
- Each frame with a detected hand produces **21 landmarks × 3 axes (`x, y, z`) = 63 features**.
- Landmarks are normalized by:
  1. Subtracting the wrist coordinate (`landmark 0`) from every landmark.
  2. Dividing by the maximum absolute coordinate value.
- CSV format (64 columns):
  `label, x0, y0, z0, x1, y1, z1, ..., x20, y20, z20`
- Recommended dataset size: **100–150 varied samples per letter** (batch size: `20` samples per press of `C`, with a `0.15s` delay between saved frames).
- Users are instructed to vary hand position, distance, and angle slightly while collecting.
- Corrupted, incomplete, or non-finite rows are blocked before saving.

### Dynamic Dataset for J and Z (`collect_dynamic_data.py` → `data/dynamic_sequences.csv`)
- **J** and **Z** involve motion, so a single frame cannot represent them reliably.
- The dynamic collector records **20 consecutive frames** of **3 key points** — wrist (`0`), index fingertip (`8`), and pinky fingertip (`20`) — using `(x, y)` coordinates → **120 motion features** per sequence.
- Each sequence is normalized relative to frame 0 and divided by the maximum movement distance.
- Sequences with very little movement (`< 0.08`) are rejected.

> **Current Dataset Status:** Neither `data/landmarks.csv` nor `data/dynamic_sequences.csv` has been collected yet.

---

## 12. Machine Learning Methodology

### Static Model (`train_model.py` → `models/sign_model.pkl`)
- Loads `data/landmarks.csv` using Pandas and removes invalid labels or `NaN`/infinite rows.
- Refuses to train if fewer than **2 classes** or fewer than **10 valid samples** exist.
- Splits data into **80% training / 20% testing** using **stratified sampling** when mathematically possible.
- Trains a Scikit-learn **`RandomForestClassifier`** with **120 decision trees** (`n_estimators=120`, `random_state=42`).
- Evaluates real **training accuracy**, **testing accuracy**, **classification report**, and **confusion matrix**.
- Saves `models/sign_model.pkl`, `models/labels.json`, and `models/evaluation_report.txt`.

### Dynamic Model (`train_dynamic_model.py` → `models/dynamic_model.pkl`)
- Trains a separate **`RandomForestClassifier`** with **100 decision trees** on `data/dynamic_sequences.csv` (requires both `J` and `Z` and at least 10 valid sequences).
- Saves `models/dynamic_model.pkl`, `models/dynamic_labels.json`, and `models/dynamic_evaluation_report.txt`.

### Actual Model Results

> **Status: Not yet trained.**  
> No accuracy numbers are reported here because data collection (`collect_data.py`) and training (`train_model.py`) have not been executed yet. Once training completes, copy the real values from `models/evaluation_report.txt` (and optionally `models/dynamic_evaluation_report.txt`) into this section.

**Note on evaluation:** If consecutive webcam frames in the dataset are very similar, a random 80/20 split can produce overly optimistic accuracy. The model should always be tested live with fresh hand positions and new recording sessions.

---

## 13. Working Procedure

1. Activate the Python 3.11 virtual environment (`venv`) and install `requirements.txt`.
2. Run `python collect_data.py` to collect varied hand-landmark samples for A–Z into `data/landmarks.csv`.
3. Run `python train_model.py` to train and evaluate the static model and create `models/sign_model.pkl`.
4. *(Optional)* Run `python collect_dynamic_data.py` and `python train_dynamic_model.py` to train the dynamic J/Z model.
5. Run `python main.py` to open the Tkinter GUI.
6. Click **Start Camera** to begin live detection and prediction.
7. Show a hand sign and hold it steady until a confident letter appears.
8. Click **Add Letter** to build a word (use **Backspace** or **Clear** to edit).
9. Click **Speak** to hear the constructed word read aloud offline.
10. Click **Stop Camera** or **Exit** to release the webcam safely.

---

## 14. Flowchart

```mermaid
flowchart TD
    A["Start Application (main.py)"] --> B["User Clicks 'Start Camera'"]
    B --> C{"Dependencies & sign_model.pkl Available?"}
    C -- No --> D["Show Error Message in GUI"]
    C -- Yes --> E["Open Webcam & Initialize MediaPipe Hands"]
    E --> F["Read Mirrored Frame via Tkinter after()"]
    F --> G{"Hand Detected? (21 Landmarks)"}
    G -- No --> H["Display 'No Hand Detected' & Clear Smoother"]
    G -- Yes --> I["Normalize 21 Landmarks (utils.py)"]
    I --> J["Predict Letter & Confidence (RandomForest)"]
    J --> K["Smooth Across 7 Consecutive Frames"]
    K --> L{"Optional Dynamic Model Loaded & Motion >= 0.08?"}
    L -- Yes --> M["Check J/Z Sequence Confidence (>= 70%)"]
    L -- No --> N{"Static Confidence >= 60%?"}
    M -- Yes --> O["Display Dynamic Letter (J/Z) & Confidence %"]
    M -- No --> N
    N -- No --> P["Display 'Uncertain Sign'"]
    N -- Yes --> Q["Display Predicted Letter & Confidence %"]
    O --> R["User Controls: Add Letter / Backspace / Clear"]
    Q --> R
    R --> S{"User Clicks 'Speak'?"}
    S -- Yes --> T["Speak Word Offline via pyttsx3 Thread"]
    S -- No --> U{"Stop Camera or Exit?"}
    T --> U
    U -- No --> F
    U -- Yes --> V["Release Webcam, Close MediaPipe & Exit Safely"]
```

---

## 15. Project Folder Structure

```text
Sign_Language_Recognition/
├── main.py                    # Main Tkinter GUI
├── collect_data.py            # Static A-Z dataset collector
├── train_model.py             # Static RandomForest training script
├── collect_dynamic_data.py    # Dynamic J & Z sequence collector
├── train_dynamic_model.py     # Dynamic J & Z training script
├── recognition.py             # Hand detection, prediction & smoothing module
├── speech.py                  # Offline text-to-speech module
├── utils.py                   # Shared paths, constants & normalization
├── requirements.txt           # Compatible Python 3.11 dependencies
├── README.md                  # Quick-start guide
├── PROJECT_REPORT.md          # Complete project report (this file)
├── data/                      # Collected CSV datasets (currently empty)
├── models/                    # Saved models, labels & reports (currently empty)
├── assets/                    # Optional images / A-Z chart (currently empty)
└── screenshots/               # Exhibition screenshots (currently empty)
```

---

## 16. Module Descriptions

- **`utils.py`** – Stores shared folder paths, A–Z letter labels, dynamic sign flags (`J`, `Z`), CSV headers (`64` static columns, `121` dynamic columns), and landmark/sequence normalization functions.
- **`recognition.py`** – Reusable MediaPipe hand detector, webcam opener, static `load_sign_model()`, `predict_letter()`, 7-frame `PredictionSmoother`, optional `load_dynamic_model()`, and `DynamicSignRecognizer`.
- **`collect_data.py`** – Interactive webcam tool to collect and validate normalized A–Z hand poses into `data/landmarks.csv` with keyboard controls (`C`, `N`, `P`, `R`, `Q`).
- **`train_model.py`** – Validates `data/landmarks.csv`, trains a 120-tree `RandomForestClassifier`, prints real evaluation metrics, and saves `models/sign_model.pkl`, `models/labels.json`, and `models/evaluation_report.txt`.
- **`collect_dynamic_data.py`** – Separate interactive webcam tool to capture 20-frame motion sequences for **J** and **Z** into `data/dynamic_sequences.csv`.
- **`train_dynamic_model.py`** – Trains a 100-tree `RandomForestClassifier` for **J** and **Z** and saves `models/dynamic_model.pkl`, `models/dynamic_labels.json`, and `models/dynamic_evaluation_report.txt`.
- **`speech.py`** – Offline text-to-speech wrapper around `pyttsx3` with moderate speaking rate (`150` WPM), empty-text safety, and background-thread execution.
- **`main.py`** – Dark blue, white, and teal Tkinter GUI connecting webcam preview, live predictions, word construction, and offline speech.

---

## 17. Advantages

- **Low cost & software-only:** Works with a normal laptop webcam — no special gloves or hardware needed.
- **Fully offline:** No internet connection or paid API is required during demonstration.
- **Beginner-friendly & modular:** Each step lives in its own readable Python file with clear comments.
- **Honest confidence & smoothing:** Shows real model probability and reduces flickering with majority voting.
- **Safe error handling:** Handles missing packages, missing models, camera issues, degenerate frames, and empty words gracefully.

---

## 18. Limitations

- **Fingerspelling only:** Recognizes English alphabet letters (A–Z), not full sign language grammar, facial expressions, or continuous sentences.
- **Single hand only:** Tracks one hand at a time.
- **Sensitive to lighting and background:** Very dark rooms or cluttered backgrounds can reduce MediaPipe landmark accuracy.
- **User/data dependent:** Accuracy depends heavily on collecting clean, varied samples for all letters (especially similar hand shapes like `M`, `N`, `S`, and `T`).
- **Dynamic signs (J and Z):** Require separate motion-sequence data collection and testing before they can be considered reliably supported.
- **Current verification state:** Automated syntax, import, and mock integration tests have passed, but live webcam testing, dataset collection, training, and audible speech testing are still pending.

---

## 19. Future Scope

- Collect a larger, multi-person dataset across different lighting conditions and both left/right hands.
- Add full word-level and phrase-level sign recognition instead of only letter-by-letter fingerspelling.
- Add optional auto-add (hold a steady sign for 2 seconds to add a letter automatically) and a **Space** button for building multi-word sentences.
- Explore lightweight sequence models (such as 1D CNN or LSTM) for more complex dynamic signs.
- Add an on-screen A–Z visual reference chart inside `assets/` for exhibition visitors.

---

## 20. Conclusion

The **AI-Based Sign Language Recognition System** demonstrates how Python, computer vision (OpenCV and MediaPipe), machine learning (Scikit-learn), GUI design (Tkinter), and offline text-to-speech (`pyttsx3`) can work together to build an accessible, low-cost assistive prototype. All software modules are cleanly structured, documented, and ready for dependency installation, real dataset collection, model training, and live exhibition testing.

---

## 21. References

- OpenCV Documentation: https://docs.opencv.org/
- MediaPipe Hands Documentation: https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker
- Scikit-learn `RandomForestClassifier`: https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html
- Pandas Documentation: https://pandas.pydata.org/docs/
- Joblib Documentation: https://joblib.readthedocs.io/
- Python Tkinter Documentation: https://docs.python.org/3/library/tkinter.html
- pyttsx3 Documentation: https://pyttsx3.readthedocs.io/
