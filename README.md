# AI-Based Sign Language Recognition System

A beginner-friendly, **software-only** computer science exhibition project that recognizes **English alphabet fingerspelling (A–Z)** in real time using a normal laptop webcam, Python 3.11, OpenCV, MediaPipe, Scikit-learn, Tkinter, and **offline `pyttsx3` text-to-speech** (configured for **Windows 10/11 SAPI5**).

> **Important Scope Note:** This project recognizes **English alphabet fingerspelling** (letter-by-letter hand signs) to build words. It is **not** a complete grammatical sign language translation system.

---

## Current Project Status

| Component | Status | Notes |
| --- | --- | --- |
| Project structure & `requirements.txt` | **Complete** | Cross-platform Python 3.11 versions + `pywin32` for Windows SAPI5 |
| Hand detection & webcam (`recognition.py`) | **Complete** | Uses `cv2.CAP_DSHOW` fallback on Windows 10/11, 21 MediaPipe landmarks |
| Static dataset (`data/landmarks.csv`) | **Preserved** | Contains `180` valid rows (`20` each for **A–I**); `J–Z` not yet collected |
| Static model (`models/sign_model.pkl`) | **Trained (A–I)** | RandomForest (150 trees) with training-only jitter augmentation |
| Dynamic J/Z collector & trainer | **Implemented** | Optional 20-frame motion-sequence module (`collect_dynamic_data.py`) |
| Offline speech queue (`speech.py`) | **Updated** | Single FIFO worker thread using `pyttsx3` (`sapi5` on Windows) |
| Tkinter GUI (`main.py`) | **Updated** | Dark blue/white/teal theme, non-blocking speech queue |
| Physical Windows 10/11 live test | **Not yet tested** | Developed & tested in code on macOS; verify on Windows PC before demo |

---

## Windows 10 / 11 Installation Instructions

### Step 1: Install Python 3.11
- Download **Python 3.11** (64-bit) from https://www.python.org/downloads/
- During installation, check **"Add python.exe to PATH"** and keep **tcl/tk and IDLE** enabled (for Tkinter).

### Step 2: Set Up Virtual Environment & Install Packages

#### Option A: Windows Command Prompt (`cmd`)
```cmd
cd "Sign_Language_Recognition"
py -3.11 -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

#### Option B: Windows PowerShell
```powershell
cd "Sign_Language_Recognition"
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
> **PowerShell tip:** If activation is blocked, run:
> `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`
> and try `.\venv\Scripts\Activate.ps1` again.

---

## Running the Project on Windows

Make sure `(venv)` is active in your terminal:

```cmd
:: 1. Test offline speech queue (speaks B, A, C, F)
python speech.py

:: 2. Launch the main Tkinter GUI (recommended for exhibition)
python main.py

:: 3. Optional: standalone OpenCV live recognition window (press Q to quit)
python recognition.py

:: 4. Collect more static letters (A-Z) without deleting A-I
python collect_data.py

:: 5. Retrain static model after collecting more data
python train_model.py

:: 6. Optional: collect & train dynamic J and Z motion signs
python collect_dynamic_data.py
python train_dynamic_model.py
```

---

## Windows Camera Permission Check

If the webcam does not open on Windows 10/11:
1. Open **Settings → Privacy & security → Camera**.
2. Turn **ON** **Camera access** and **Let desktop apps access your camera**.
3. Close Zoom, Teams, Meet, or the Windows Camera app before starting.

---

## Folder Structure

```text
Sign_Language_Recognition/
├── main.py                    # Tkinter GUI application
├── collect_data.py            # Static A-Z landmark dataset collector
├── train_model.py             # Static RandomForest trainer & evaluator
├── collect_dynamic_data.py    # Dynamic J & Z motion-sequence collector
├── train_dynamic_model.py     # Dynamic J & Z RandomForest trainer
├── recognition.py             # Hand detection, prediction & smoothing
├── speech.py                  # Offline FIFO speech queue (pyttsx3 / SAPI5)
├── utils.py                   # Shared pathlib paths & normalization
├── requirements.txt           # Windows 10/11 Python 3.11 dependencies
├── README.md                  # Windows setup & run guide (this file)
├── PROJECT_REPORT.md          # Complete exhibition project report
├── data/                      # Collected CSV datasets (landmarks.csv preserved)
├── models/                    # Saved models, labels & evaluation reports
├── assets/                    # Optional images or A-Z reference chart
└── screenshots/               # Exhibition screenshots
```

For the full exhibition write-up and flowchart, see [PROJECT_REPORT.md](PROJECT_REPORT.md).
