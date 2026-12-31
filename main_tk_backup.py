"""
main.py
-------
Main Graphical User Interface (GUI) for the AI-Based Sign Language Recognition System.

Built with Tkinter using a dark blue, white, and teal exhibition theme.
Reuses all hand-detection and prediction functions from recognition.py
so no machine learning or webcam logic is duplicated here.

Note:
- Real-time predictions require a trained model at models/sign_model.pkl.
- Speak button will be connected to speech.py in the next step.
- J and Z are dynamic signs; static poses alone cannot fully recognize them.
"""

from __future__ import annotations

import tkinter as tk
from tkinter import messagebox

import sys
from pathlib import Path

from recognition import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_SMOOTHING_WINDOW,
    DynamicSignRecognizer,
    LABELS_PATH,
    MODEL_PATH,
    PredictionSmoother,
    check_dependencies,
    detect_hand,
    get_hand_landmarks,
    initialize_hand_detector,
    load_dynamic_model,
    load_sign_model,
    open_webcam,
    predict_letter,
)
from speech import enqueue_speech, shutdown_speech
from utils import DYNAMIC_LETTERS

# Theme colors: Dark Blue, White, and Teal
BG_DARK = "#0B192C"        # Main window background (deep navy)
BG_PANEL = "#13294B"       # Cards / side panels
BG_PREVIEW = "#0F223D"     # Video preview container
BG_WORD_BOX = "#0A1628"    # Word display box
TEXT_WHITE = "#FFFFFF"     # Primary text
TEXT_MUTED = "#CBD5E1"     # Secondary text
TEAL = "#14B8A6"           # Primary teal accent
TEAL_ACTIVE = "#0D9488"    # Pressed teal accent
BTN_SECONDARY = "#1E3A5F"  # Secondary button background
BTN_DANGER = "#BE123C"     # Exit / Stop accent
STATUS_GREEN = "#22C55E"
STATUS_ORANGE = "#F59E0B"
STATUS_RED = "#EF4444"

# Webcam display dimensions and refresh interval
PREVIEW_WIDTH = 640
PREVIEW_HEIGHT = 480
FRAME_DELAY_MS = 20  # ~50 ticks/sec max, kept responsive via Tkinter after()


class SignLanguageApp:
    """Tkinter GUI application for real-time A-Z fingerspelling recognition."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("AI-Based Sign Language Recognition System")
        self.root.configure(bg=BG_DARK)
        self.root.geometry("1120x740")
        self.root.minsize(980, 660)

        # Camera & ML state (initialized only when Start Camera is clicked)
        self.cv2 = None
        self.cap = None
        self.hands = None
        self.mp_hands = None
        self.mp_drawing = None
        self.model = None
        self.supported_labels: list[str] = []
        self.dynamic_labels: list[str] = []
        self.smoother = PredictionSmoother(window_size=DEFAULT_SMOOTHING_WINDOW)
        self.dynamic_recognizer = DynamicSignRecognizer(model=None)

        # Camera control / webcam state
        self.camera_running = False
        self.last_spoken_letter: str | None = None
        self.auto_speak_var = tk.BooleanVar(value=True)
        self.after_job_id: str | None = None
        self.current_photo: tk.PhotoImage | None = None

        # Current stable recognition state (never faked)
        self.current_stable_letter: str | None = None
        self.current_confidence: float = 0.0
        self.constructed_word: str = ""

        # Build the visual layout
        self._build_header()
        self._build_main_content()
        self._build_footer()

        # Safely release camera if user clicks the window's close (X) button
        self.root.protocol("WM_DELETE_WINDOW", self.on_exit)

    def _build_header(self) -> None:
        """Create the top title and subtitle bar."""
        header = tk.Frame(self.root, bg=BG_PANEL, pady=14, padx=24)
        header.pack(fill="x")

        title_label = tk.Label(
            header,
            text="AI-Based Sign Language Recognition System",
            font=("Helvetica", 22, "bold"),
            fg=TEXT_WHITE,
            bg=BG_PANEL,
        )
        title_label.pack(anchor="center")

        subtitle_label = tk.Label(
            header,
            text="Real-Time English Alphabet Fingerspelling Recognition",
            font=("Helvetica", 12),
            fg=TEAL,
            bg=BG_PANEL,
        )
        subtitle_label.pack(anchor="center", pady=(3, 0))

        # Thin teal accent divider under header
        divider = tk.Frame(self.root, bg=TEAL, height=2)
        divider.pack(fill="x")

    def _build_main_content(self) -> None:
        """Create the two-column layout: Webcam (left) and Panel (right)."""
        container = tk.Frame(self.root, bg=BG_DARK, padx=20, pady=16)
        container.pack(fill="both", expand=True)

        container.columnconfigure(0, weight=3)
        container.columnconfigure(1, weight=2)
        container.rowconfigure(0, weight=1)

        # ----- LEFT COLUMN: Webcam Preview -----
        left_panel = tk.Frame(container, bg=BG_PANEL, padx=14, pady=14)
        left_panel.grid(row=0, column=0, sticky="nsew", padx=(0, 12))

        preview_header = tk.Label(
            left_panel,
            text="Live Webcam Preview",
            font=("Helvetica", 13, "bold"),
            fg=TEXT_WHITE,
            bg=BG_PANEL,
        )
        preview_header.pack(anchor="w", pady=(0, 8))

        preview_frame = tk.Frame(
            left_panel,
            bg=BG_PREVIEW,
            width=PREVIEW_WIDTH,
            height=PREVIEW_HEIGHT,
            highlightbackground=TEAL,
            highlightthickness=2,
        )
        preview_frame.pack(fill="both", expand=True)
        preview_frame.pack_propagate(False)

        self.video_label = tk.Label(
            preview_frame,
            text="Camera is Off\n\nClick 'Start Camera' to begin",
            font=("Helvetica", 14),
            fg=TEXT_MUTED,
            bg=BG_PREVIEW,
            justify="center",
        )
        self.video_label.pack(fill="both", expand=True)

        # Camera control buttons right below the video preview
        cam_btn_row = tk.Frame(left_panel, bg=BG_PANEL, pady=12)
        cam_btn_row.pack(fill="x")

        self.start_btn = tk.Button(
            cam_btn_row,
            text="Start Camera",
            command=self.start_camera,
            font=("Helvetica", 12, "bold"),
            fg=TEXT_WHITE,
            bg=TEAL,
            activebackground=TEAL_ACTIVE,
            activeforeground=TEXT_WHITE,
            relief="flat",
            padx=18,
            pady=9,
            cursor="hand2",
            highlightbackground=BG_PANEL,
        )
        self.start_btn.pack(side="left", expand=True, fill="x", padx=(0, 6))

        self.stop_btn = tk.Button(
            cam_btn_row,
            text="Stop Camera",
            command=self.stop_camera,
            font=("Helvetica", 12, "bold"),
            fg=TEXT_WHITE,
            bg=BTN_SECONDARY,
            activebackground=BTN_DANGER,
            activeforeground=TEXT_WHITE,
            relief="flat",
            padx=18,
            pady=9,
            cursor="hand2",
            state="disabled",
            highlightbackground=BG_PANEL,
        )
        self.stop_btn.pack(side="left", expand=True, fill="x", padx=(6, 0))

        # ----- RIGHT COLUMN: Prediction & Word-Building Panel -----
        right_panel = tk.Frame(container, bg=BG_PANEL, padx=18, pady=14)
        right_panel.grid(row=0, column=1, sticky="nsew")

        # Hand Detection Status Badge
        status_title = tk.Label(
            right_panel,
            text="Hand Detection Status",
            font=("Helvetica", 11, "bold"),
            fg=TEXT_MUTED,
            bg=BG_PANEL,
        )
        status_title.pack(anchor="w")

        self.hand_status_var = tk.StringVar(value="Camera Off")
        self.hand_status_label = tk.Label(
            right_panel,
            textvariable=self.hand_status_var,
            font=("Helvetica", 13, "bold"),
            fg=TEXT_MUTED,
            bg=BG_WORD_BOX,
            pady=6,
            padx=12,
        )
        self.hand_status_label.pack(fill="x", pady=(4, 12))

        # Predicted Letter Display (Large Font)
        pred_title = tk.Label(
            right_panel,
            text="Predicted Letter",
            font=("Helvetica", 11, "bold"),
            fg=TEXT_MUTED,
            bg=BG_PANEL,
        )
        pred_title.pack(anchor="w")

        letter_box = tk.Frame(
            right_panel,
            bg=BG_WORD_BOX,
            highlightbackground=TEAL,
            highlightthickness=2,
            pady=12,
        )
        letter_box.pack(fill="x", pady=(4, 8))

        self.letter_var = tk.StringVar(value="--")
        self.letter_label = tk.Label(
            letter_box,
            textvariable=self.letter_var,
            font=("Helvetica", 56, "bold"),
            fg=TEAL,
            bg=BG_WORD_BOX,
        )
        self.letter_label.pack()

        # Confidence Percentage Display
        self.confidence_var = tk.StringVar(value="Confidence: --%")
        self.confidence_label = tk.Label(
            right_panel,
            textvariable=self.confidence_var,
            font=("Helvetica", 13, "bold"),
            fg=TEXT_WHITE,
            bg=BG_PANEL,
        )
        self.confidence_label.pack(anchor="center", pady=(2, 4))

        # Auto-Speak toggle (speaks each newly recognized confident letter aloud)
        self.auto_speak_check = tk.Checkbutton(
            right_panel,
            text="Auto-Speak Letters (offline)",
            variable=self.auto_speak_var,
            font=("Helvetica", 10, "bold"),
            fg=TEAL,
            bg=BG_PANEL,
            activebackground=BG_PANEL,
            activeforeground=TEAL,
            selectcolor=BG_WORD_BOX,
            cursor="hand2",
        )
        self.auto_speak_check.pack(anchor="center", pady=(0, 4))

        # Dynamic-sign warning label (only shown for J or Z)
        self.dynamic_note_var = tk.StringVar(value="")
        self.dynamic_note_label = tk.Label(
            right_panel,
            textvariable=self.dynamic_note_var,
            font=("Helvetica", 10, "italic"),
            fg=STATUS_ORANGE,
            bg=BG_PANEL,
            wraplength=340,
            justify="center",
        )
        self.dynamic_note_label.pack(anchor="center", pady=(0, 12))

        # Constructed Word Display
        word_title = tk.Label(
            right_panel,
            text="Constructed Word",
            font=("Helvetica", 11, "bold"),
            fg=TEXT_MUTED,
            bg=BG_PANEL,
        )
        word_title.pack(anchor="w")

        self.word_var = tk.StringVar(value="")
        word_box = tk.Label(
            right_panel,
            textvariable=self.word_var,
            font=("Helvetica", 22, "bold"),
            fg=TEXT_WHITE,
            bg=BG_WORD_BOX,
            anchor="w",
            padx=12,
            pady=12,
            highlightbackground="#2B4C7E",
            highlightthickness=1,
        )
        word_box.pack(fill="x", pady=(4, 14))

        # Word-building & Action Buttons Grid
        btn_grid = tk.Frame(right_panel, bg=BG_PANEL)
        btn_grid.pack(fill="x", pady=(0, 10))
        btn_grid.columnconfigure(0, weight=1)
        btn_grid.columnconfigure(1, weight=1)

        self.add_btn = tk.Button(
            btn_grid,
            text="Add Letter",
            command=self.add_letter,
            font=("Helvetica", 12, "bold"),
            fg=TEXT_WHITE,
            bg=TEAL,
            activebackground=TEAL_ACTIVE,
            activeforeground=TEXT_WHITE,
            relief="flat",
            pady=10,
            cursor="hand2",
            highlightbackground=BG_PANEL,
        )
        self.add_btn.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 8))

        self.backspace_btn = tk.Button(
            btn_grid,
            text="Backspace",
            command=self.backspace,
            font=("Helvetica", 11, "bold"),
            fg=TEXT_WHITE,
            bg=BTN_SECONDARY,
            activebackground="#2B4C7E",
            activeforeground=TEXT_WHITE,
            relief="flat",
            pady=9,
            cursor="hand2",
            highlightbackground=BG_PANEL,
        )
        self.backspace_btn.grid(row=1, column=0, sticky="ew", padx=(0, 4), pady=(0, 8))

        self.clear_btn = tk.Button(
            btn_grid,
            text="Clear",
            command=self.clear_word,
            font=("Helvetica", 11, "bold"),
            fg=TEXT_WHITE,
            bg=BTN_SECONDARY,
            activebackground="#2B4C7E",
            activeforeground=TEXT_WHITE,
            relief="flat",
            pady=9,
            cursor="hand2",
            highlightbackground=BG_PANEL,
        )
        self.clear_btn.grid(row=1, column=1, sticky="ew", padx=(4, 0), pady=(0, 8))

        self.speak_btn = tk.Button(
            btn_grid,
            text="Speak",
            command=self.speak_word,
            font=("Helvetica", 12, "bold"),
            fg=TEXT_WHITE,
            bg=TEAL_ACTIVE,
            activebackground=TEAL,
            activeforeground=TEXT_WHITE,
            relief="flat",
            pady=10,
            cursor="hand2",
            highlightbackground=BG_PANEL,
        )
        self.speak_btn.grid(row=2, column=0, sticky="ew", padx=(0, 4))

        self.exit_btn = tk.Button(
            btn_grid,
            text="Exit",
            command=self.on_exit,
            font=("Helvetica", 12, "bold"),
            fg=TEXT_WHITE,
            bg=BTN_DANGER,
            activebackground="#9F1239",
            activeforeground=TEXT_WHITE,
            relief="flat",
            pady=10,
            cursor="hand2",
            highlightbackground=BG_PANEL,
        )
        self.exit_btn.grid(row=2, column=1, sticky="ew", padx=(4, 0))

    def _build_footer(self) -> None:
        """Create the bottom status bar."""
        footer = tk.Frame(self.root, bg=BG_PANEL, pady=8, padx=20)
        footer.pack(fill="x", side="bottom")

        self.footer_var = tk.StringVar(
            value="Status: Ready | Click 'Start Camera' to begin recognition"
        )
        footer_label = tk.Label(
            footer,
            textvariable=self.footer_var,
            font=("Helvetica", 10),
            fg=TEXT_MUTED,
            bg=BG_PANEL,
            anchor="w",
        )
        footer_label.pack(side="left", fill="x", expand=True)

        threshold_label = tk.Label(
            footer,
            text=f"Confidence Threshold: {DEFAULT_CONFIDENCE_THRESHOLD * 100:.0f}%",
            font=("Helvetica", 10),
            fg=TEAL,
            bg=BG_PANEL,
            anchor="e",
        )
        threshold_label.pack(side="right")

    def _set_footer(self, text: str) -> None:
        """Update the footer status text."""
        self.footer_var.set(f"Status: {text}")

    def start_camera(self) -> None:
        """
        Load the trained model, open the webcam, and start the after() loop.
        Prevents duplicate camera instances if already running.
        """
        if self.camera_running:
            self._set_footer("Camera is already running.")
            return

        try:
            self.cv2, _ = check_dependencies()
            self.model, self.supported_labels = load_sign_model(MODEL_PATH, LABELS_PATH)
            dynamic_model, self.dynamic_labels = load_dynamic_model()
            self.dynamic_recognizer = DynamicSignRecognizer(model=dynamic_model)
            self.hands, self.mp_hands, self.mp_drawing = initialize_hand_detector(
                max_num_hands=1
            )
            self.cap = open_webcam(camera_index=0)
        except (RuntimeError, FileNotFoundError, ValueError) as error:
            self._release_resources()
            messagebox.showerror("Unable to Start Camera", str(error))
            self._set_footer("Error starting camera or loading model.")
            return

        self.smoother.clear()
        self.dynamic_recognizer.clear()
        self.last_spoken_letter = None
        self.camera_running = True
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        dynamic_status = (
            f" + Dynamic {', '.join(self.dynamic_labels)}"
            if self.dynamic_labels
            else " (static only; dynamic J/Z model not trained yet)"
        )
        self._set_footer(
            f"Running live recognition ({len(self.supported_labels)} static letter(s)){dynamic_status}"
        )
        self._update_frame()

    def _update_frame(self) -> None:
        """
        Read one webcam frame, run MediaPipe + model prediction, update the GUI,
        and schedule the next frame using Tkinter's non-blocking after() method.
        """
        if not self.camera_running or self.cap is None:
            return

        success, frame = self.cap.read()
        if not success:
            self.stop_camera()
            messagebox.showwarning(
                "Webcam Warning",
                "Could not read a video frame from the webcam. Camera stopped.",
            )
            return

        # Mirror the frame for natural movement
        frame = self.cv2.flip(frame, 1)

        # Reuse detection and prediction functions from recognition.py
        results = detect_hand(frame, self.hands)
        hand_landmarks, _ = get_hand_landmarks(results)

        if hand_landmarks is not None:
            self.mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                self.mp_hands.HAND_CONNECTIONS,
                self.mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=4),
                self.mp_drawing.DrawingSpec(color=(255, 255, 255), thickness=2),
            )

        try:
            raw_label, raw_confidence = predict_letter(self.model, hand_landmarks)
            smooth_label, smooth_confidence = self.smoother.update(raw_label, raw_confidence)

            # Check optional dynamic J/Z recognizer; only overrides when motion is strong & confident
            dyn_label, dyn_confidence = self.dynamic_recognizer.update(hand_landmarks)
        except Exception as error:
            raw_label, raw_confidence = None, 0.0
            smooth_label, smooth_confidence = None, 0.0
            dyn_label, dyn_confidence = None, 0.0
            self._set_footer(f"Skipped invalid frame: {error}")
        is_dynamic_prediction = dyn_label is not None
        if is_dynamic_prediction:
            smooth_label, smooth_confidence = dyn_label, dyn_confidence

        # Update prediction labels using REAL model probabilities
        if hand_landmarks is None or smooth_label is None:
            self.current_stable_letter = None
            self.current_confidence = 0.0
            # Reset so showing the same letter again after removing hand speaks it again
            self.last_spoken_letter = None
            self.hand_status_var.set("No Hand Detected")
            self.hand_status_label.config(fg=STATUS_RED)
            self.letter_var.set("--")
            self.letter_label.config(fg=TEXT_MUTED)
            self.confidence_var.set("Confidence: --%")
            self.dynamic_note_var.set("")
        elif (not is_dynamic_prediction) and smooth_confidence < DEFAULT_CONFIDENCE_THRESHOLD:
            self.current_stable_letter = None
            self.current_confidence = smooth_confidence
            self.hand_status_var.set("Uncertain Sign")
            self.hand_status_label.config(fg=STATUS_ORANGE)
            self.letter_var.set("?")
            self.letter_label.config(fg=STATUS_ORANGE)
            self.confidence_var.set(f"Confidence: {smooth_confidence * 100:.1f}%")
            self.dynamic_note_var.set(
                "Low confidence - hold the sign steady in good lighting."
            )
        else:
            self.current_stable_letter = smooth_label
            self.current_confidence = smooth_confidence
            self.hand_status_var.set(
                "Dynamic Sign Detected" if is_dynamic_prediction else "Hand Detected"
            )
            self.hand_status_label.config(fg=STATUS_GREEN)
            self.letter_var.set(smooth_label)
            self.letter_label.config(fg=TEAL)
            self.confidence_var.set(f"Confidence: {smooth_confidence * 100:.1f}%")

            if is_dynamic_prediction:
                self.dynamic_note_var.set(
                    f"Dynamic motion recognized: '{smooth_label}'"
                )
            elif smooth_label in DYNAMIC_LETTERS:
                self.dynamic_note_var.set(
                    f"Note: '{smooth_label}' is a dynamic sign and requires motion recognition."
                )
            else:
                self.dynamic_note_var.set("")

            # Auto-speak ONLY when a NEW confident letter is recognized.
            # Uses the non-blocking FIFO queue so B -> A -> C -> F are ALL spoken
            # in order even while the previous letter is still being spoken.
            if self.auto_speak_var.get() and smooth_label != self.last_spoken_letter:
                self._auto_speak_letter(smooth_label)

        # Convert OpenCV BGR frame to Tkinter PhotoImage (no extra library needed)
        resized = self.cv2.resize(frame, (PREVIEW_WIDTH, PREVIEW_HEIGHT))
        ok, ppm_buffer = self.cv2.imencode(".ppm", resized)
        if ok:
            self.current_photo = tk.PhotoImage(data=ppm_buffer.tobytes())
            self.video_label.config(image=self.current_photo, text="")

        # Schedule next frame update without freezing the GUI
        self.after_job_id = self.root.after(FRAME_DELAY_MS, self._update_frame)

    def stop_camera(self) -> None:
        """Stop the webcam safely without closing the application."""
        self.camera_running = False
        if self.after_job_id is not None:
            try:
                self.root.after_cancel(self.after_job_id)
            except tk.TclError:
                pass
            self.after_job_id = None

        self._release_resources()
        self.smoother.clear()
        self.dynamic_recognizer.clear()
        self.last_spoken_letter = None

        self.current_stable_letter = None
        self.current_confidence = 0.0
        self.current_photo = None

        self.video_label.config(
            image="",
            text="Camera is Off\n\nClick 'Start Camera' to begin",
        )
        self.hand_status_var.set("Camera Off")
        self.hand_status_label.config(fg=TEXT_MUTED)
        self.letter_var.set("--")
        self.letter_label.config(fg=TEAL)
        self.confidence_var.set("Confidence: --%")
        self.dynamic_note_var.set("")

        self.start_btn.config(state="normal")
        self.stop_btn.config(state="disabled")
        self._set_footer("Camera stopped.")

    def add_letter(self) -> None:
        """Append the currently stable detected letter to the constructed word."""
        if self.current_stable_letter is None:
            self._set_footer("No confident letter detected to add.")
            return

        self.constructed_word += self.current_stable_letter
        self.word_var.set(self.constructed_word)
        self._set_footer(
            f"Added '{self.current_stable_letter}' -> Word: {self.constructed_word}"
        )

    def backspace(self) -> None:
        """Remove the last character from the constructed word."""
        if not self.constructed_word:
            self._set_footer("Word is already empty.")
            return

        removed = self.constructed_word[-1]
        self.constructed_word = self.constructed_word[:-1]
        self.word_var.set(self.constructed_word)
        self._set_footer(f"Removed '{removed}'.")

    def clear_word(self) -> None:
        """Clear the entire constructed word."""
        self.constructed_word = ""
        self.word_var.set("")
        self._set_footer("Cleared word.")

    def _auto_speak_letter(self, letter: str) -> None:
        """Queue a newly recognized confident letter for non-blocking offline speech."""
        self.last_spoken_letter = letter
        self._set_footer(f"Recognized '{letter}' (queued for speech)")

        def _finish(success: bool, message: str) -> None:
            try:
                self.root.after(0, lambda: self._on_speech_done(success, message, is_manual=False))
            except (tk.TclError, RuntimeError):
                pass

        enqueue_speech(letter, on_complete=_finish)

    def speak_word(self) -> None:
        """
        Read the constructed word aloud offline using speech.py's queue without
        freezing the Tkinter GUI.
        """
        if not self.constructed_word.strip():
            messagebox.showinfo(
                "Nothing to Speak",
                "Build a word first using 'Add Letter' before clicking Speak.",
            )
            self._set_footer("No word to speak.")
            return

        word_to_speak = self.constructed_word.strip()
        self.speak_btn.config(state="disabled", text="Speaking...")
        self._set_footer(f"Speaking '{word_to_speak}'...")

        def _finish(success: bool, message: str) -> None:
            # Update Tkinter widgets safely back on the main GUI thread.
            try:
                self.root.after(0, lambda: self._on_speech_done(success, message, is_manual=True))
            except (tk.TclError, RuntimeError):
                # Window may already be closing while speech finishes.
                pass

        enqueue_speech(word_to_speak, on_complete=_finish)

    def _on_speech_done(self, success: bool, message: str, is_manual: bool = True) -> None:
        """Re-enable the Speak button and report the result without crashing the app."""
        if is_manual and self.speak_btn.winfo_exists():
            self.speak_btn.config(state="normal", text="Speak")

        if success:
            self._set_footer(message)
        else:
            # Log to footer (and popup only for manual clicks) so auto-speech
            # errors never interrupt or close the live recognition app.
            self._set_footer("Speech unavailable - recognition continues.")
            if is_manual:
                messagebox.showerror("Speech Error", message)

    def _release_resources(self) -> None:
        """Release OpenCV webcam and MediaPipe hand detector safely."""
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass
            self.cap = None

        if self.hands is not None:
            try:
                self.hands.close()
            except Exception:
                pass
            self.hands = None

    def on_exit(self) -> None:
        """Safely release all resources, stop speech worker, and close Tkinter."""
        self.stop_camera()
        shutdown_speech()
        self.root.destroy()


def main() -> None:
    """Create the Tkinter root window and launch the application."""
    root = tk.Tk()
    SignLanguageApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
