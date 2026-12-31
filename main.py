"""
main.py
-------
SignSpeak AI - Modern CustomTkinter GUI (Midnight AI Theme).

Cross-platform desktop frontend designed for macOS and Windows 10/11.
Preserves all existing backend logic from recognition.py, speech.py, and utils.py
without modifying datasets, models, or the recognition algorithm.

Previous Tkinter GUI is backed up at: main_tk_backup.py
"""

from __future__ import annotations

import sys
import tkinter as tk
from tkinter import messagebox

import customtkinter as ctk
from PIL import Image

from recognition import (
    DEFAULT_CONFIDENCE_THRESHOLD,
    DEFAULT_SMOOTHING_WINDOW,
    LABELS_PATH,
    MODEL_PATH,
    DynamicSignRecognizer,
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
from theme import (
    ACCENT_LAVENDER,
    BG_APP,
    BG_CARD,
    BG_SURFACE,
    BORDER_SUBTLE,
    BTN_DANGER,
    BTN_DANGER_HOVER,
    BTN_NEUTRAL,
    BTN_NEUTRAL_HOVER,
    BUTTON_RADIUS,
    CARD_RADIUS,
    DANGER_ROSE,
    FONT_FAMILY,
    INNER_RADIUS,
    PRIMARY_PURPLE,
    PRIMARY_PURPLE_HOVER,
    SUCCESS_GREEN,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    WARNING_AMBER,
)
from utils import DYNAMIC_LETTERS

FRAME_DELAY_MS = 20  # Responsive non-blocking GUI update interval


class SignSpeakApp:
    """CustomTkinter frontend for the AI-Based Sign Language Recognition System."""

    def __init__(self, root: ctk.CTk) -> None:
        self.root = root
        self.root.title("SignSpeak AI — Real-Time Sign Language Translator")
        self.root.configure(fg_color=BG_APP)
        self.root.minsize(1024, 680)
        self._maximize_window()

        # Backend runtime state (no fake predictions)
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

        self.camera_running = False
        self.after_job_id: str | None = None
        self.current_ctk_image: ctk.CTkImage | None = None

        self.current_stable_letter: str | None = None
        self.current_confidence: float = 0.0
        self.last_spoken_letter: str | None = None
        self.sentence_text: str = ""
        self.auto_speak_var = tk.BooleanVar(value=True)

        # Build UI sections
        self._build_header()
        self._build_workspace()
        self._build_sentence_panel()
        self._bind_shortcuts()

        # Safe cleanup on window close
        self.root.protocol("WM_DELETE_WINDOW", self.on_exit)

    def _maximize_window(self) -> None:
        """Open maximized cleanly across Windows and macOS."""
        if sys.platform == "win32":
            self.root.state("zoomed")
            return

        # macOS / Linux reliable full-screen-area sizing
        try:
            self.root.state("zoomed")
        except tk.TclError:
            sw = self.root.winfo_screenwidth()
            sh = self.root.winfo_screenheight()
            self.root.geometry(f"{sw}x{max(sh - 60, 680)}+0+0")

    def _build_header(self) -> None:
        """Top Midnight AI branding header with online/offline status pill."""
        header = ctk.CTkFrame(
            self.root,
            fg_color=BG_CARD,
            corner_radius=0,
            border_width=0,
        )
        header.pack(fill="x")

        inner = ctk.CTkFrame(header, fg_color="transparent")
        inner.pack(fill="x", padx=28, pady=14)

        # Left: Hand icon + title & subtitle
        brand = ctk.CTkFrame(inner, fg_color="transparent")
        brand.pack(side="left")

        icon_badge = ctk.CTkLabel(
            brand,
            text="✋",
            font=(FONT_FAMILY, 26),
            fg_color=PRIMARY_PURPLE,
            text_color=TEXT_PRIMARY,
            width=48,
            height=48,
            corner_radius=12,
        )
        icon_badge.pack(side="left", padx=(0, 14))

        titles = ctk.CTkFrame(brand, fg_color="transparent")
        titles.pack(side="left")

        ctk.CTkLabel(
            titles,
            text="SignSpeak AI",
            font=(FONT_FAMILY, 22, "bold"),
            text_color=TEXT_PRIMARY,
        ).pack(anchor="w")

        ctk.CTkLabel(
            titles,
            text="Real-Time Sign Language Translator",
            font=(FONT_FAMILY, 12),
            text_color=ACCENT_LAVENDER,
        ).pack(anchor="w")

        # Right: System online/offline status indicator
        status_wrap = ctk.CTkFrame(
            inner,
            fg_color=BG_SURFACE,
            corner_radius=20,
            border_width=1,
            border_color=BORDER_SUBTLE,
        )
        status_wrap.pack(side="right", pady=6)

        model_ready = MODEL_PATH.exists()
        self.system_status_label = ctk.CTkLabel(
            status_wrap,
            text="●  Offline AI Ready" if model_ready else "●  Model Missing",
            font=(FONT_FAMILY, 12, "bold"),
            text_color=SUCCESS_GREEN if model_ready else WARNING_AMBER,
            padx=16,
            pady=7,
        )
        self.system_status_label.pack()

        # Subtle purple accent bar below header
        ctk.CTkFrame(
            self.root,
            fg_color=PRIMARY_PURPLE,
            height=2,
            corner_radius=0,
        ).pack(fill="x")

    def _build_workspace(self) -> None:
        """Main two-column grid: Left (Live Camera), Right (AI Recognition)."""
        workspace = ctk.CTkFrame(self.root, fg_color="transparent")
        workspace.pack(fill="both", expand=True, padx=22, pady=(16, 10))

        workspace.grid_columnconfigure(0, weight=13)
        workspace.grid_columnconfigure(1, weight=7)
        workspace.grid_rowconfigure(0, weight=1)

        # ----- LEFT PANEL: LIVE CAMERA -----
        left_card = ctk.CTkFrame(
            workspace,
            fg_color=BG_CARD,
            corner_radius=CARD_RADIUS,
            border_width=1,
            border_color=BORDER_SUBTLE,
        )
        left_card.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        left_card.grid_rowconfigure(1, weight=1)
        left_card.grid_columnconfigure(0, weight=1)

        cam_top = ctk.CTkFrame(left_card, fg_color="transparent")
        cam_top.grid(row=0, column=0, sticky="ew", padx=18, pady=(14, 8))

        ctk.CTkLabel(
            cam_top,
            text="Live Camera Feed",
            font=(FONT_FAMILY, 15, "bold"),
            text_color=TEXT_PRIMARY,
        ).pack(side="left")

        self.camera_badge = ctk.CTkLabel(
            cam_top,
            text="●  Camera Off",
            font=(FONT_FAMILY, 12, "bold"),
            text_color=TEXT_SECONDARY,
            fg_color=BG_SURFACE,
            corner_radius=12,
            padx=12,
            pady=4,
        )
        self.camera_badge.pack(side="right")

        # Video container preserving aspect ratio cleanly
        self.video_container = ctk.CTkFrame(
            left_card,
            fg_color=BG_SURFACE,
            corner_radius=INNER_RADIUS,
            border_width=1,
            border_color=BORDER_SUBTLE,
        )
        self.video_container.grid(row=1, column=0, sticky="nsew", padx=18, pady=4)
        self.video_container.grid_propagate(False)
        self.video_container.grid_rowconfigure(0, weight=1)
        self.video_container.grid_columnconfigure(0, weight=1)

        self.video_label = ctk.CTkLabel(
            self.video_container,
            text="Camera preview is off\n\nClick 'Start Camera' below to begin real-time detection",
            font=(FONT_FAMILY, 14),
            text_color=TEXT_SECONDARY,
            justify="center",
        )
        self.video_label.grid(row=0, column=0, sticky="nsew", padx=4, pady=4)

        # Camera action buttons
        cam_controls = ctk.CTkFrame(left_card, fg_color="transparent")
        cam_controls.grid(row=2, column=0, sticky="ew", padx=18, pady=14)
        cam_controls.grid_columnconfigure((0, 1), weight=1)

        self.start_btn = ctk.CTkButton(
            cam_controls,
            text="▶  Start Camera",
            command=self.start_camera,
            font=(FONT_FAMILY, 14, "bold"),
            fg_color=PRIMARY_PURPLE,
            hover_color=PRIMARY_PURPLE_HOVER,
            text_color=TEXT_PRIMARY,
            corner_radius=BUTTON_RADIUS,
            height=42,
        )
        self.start_btn.grid(row=0, column=0, sticky="ew", padx=(0, 6))

        self.stop_btn = ctk.CTkButton(
            cam_controls,
            text="■  Stop Camera",
            command=self.stop_camera,
            font=(FONT_FAMILY, 14, "bold"),
            fg_color=BTN_NEUTRAL,
            hover_color=BTN_DANGER_HOVER,
            text_color=TEXT_PRIMARY,
            corner_radius=BUTTON_RADIUS,
            height=42,
            state="disabled",
        )
        self.stop_btn.grid(row=0, column=1, sticky="ew", padx=(6, 0))

        # ----- RIGHT PANEL: AI RECOGNITION -----
        right_card = ctk.CTkFrame(
            workspace,
            fg_color=BG_CARD,
            corner_radius=CARD_RADIUS,
            border_width=1,
            border_color=BORDER_SUBTLE,
        )
        right_card.grid(row=0, column=1, sticky="nsew")

        ctk.CTkLabel(
            right_card,
            text="AI Recognition",
            font=(FONT_FAMILY, 15, "bold"),
            text_color=TEXT_PRIMARY,
        ).pack(anchor="w", padx=20, pady=(14, 10))

        # Detected Alphabet Card
        letter_card = ctk.CTkFrame(
            right_card,
            fg_color=BG_SURFACE,
            corner_radius=INNER_RADIUS,
            border_width=2,
            border_color=PRIMARY_PURPLE,
        )
        letter_card.pack(fill="x", padx=20, pady=(0, 14))

        ctk.CTkLabel(
            letter_card,
            text="DETECTED ALPHABET",
            font=(FONT_FAMILY, 10, "bold"),
            text_color=TEXT_SECONDARY,
        ).pack(pady=(12, 0))

        self.letter_label = ctk.CTkLabel(
            letter_card,
            text="--",
            font=(FONT_FAMILY, 84, "bold"),
            text_color=ACCENT_LAVENDER,
        )
        self.letter_label.pack(pady=(0, 4))

        self.dynamic_note_label = ctk.CTkLabel(
            letter_card,
            text="Waiting for hand sign...",
            font=(FONT_FAMILY, 11),
            text_color=TEXT_SECONDARY,
            wraplength=280,
            justify="center",
        )
        self.dynamic_note_label.pack(pady=(0, 12))

        # Confidence Section with Progress Bar
        conf_row = ctk.CTkFrame(right_card, fg_color="transparent")
        conf_row.pack(fill="x", padx=20, pady=(2, 4))

        ctk.CTkLabel(
            conf_row,
            text="Confidence",
            font=(FONT_FAMILY, 12, "bold"),
            text_color=TEXT_SECONDARY,
        ).pack(side="left")

        self.confidence_value_label = ctk.CTkLabel(
            conf_row,
            text="--%",
            font=(FONT_FAMILY, 14, "bold"),
            text_color=TEXT_PRIMARY,
        )
        self.confidence_value_label.pack(side="right")

        self.confidence_bar = ctk.CTkProgressBar(
            right_card,
            height=12,
            corner_radius=6,
            fg_color=BG_SURFACE,
            progress_color=PRIMARY_PURPLE,
        )
        self.confidence_bar.set(0.0)
        self.confidence_bar.pack(fill="x", padx=20, pady=(0, 16))

        # Status & Voice Controls Card
        info_card = ctk.CTkFrame(
            right_card,
            fg_color=BG_SURFACE,
            corner_radius=INNER_RADIUS,
            border_width=1,
            border_color=BORDER_SUBTLE,
        )
        info_card.pack(fill="x", padx=20, pady=(0, 12))

        # Hand tracking status
        track_row = ctk.CTkFrame(info_card, fg_color="transparent")
        track_row.pack(fill="x", padx=14, pady=(12, 6))
        ctk.CTkLabel(
            track_row,
            text="Hand Tracking",
            font=(FONT_FAMILY, 12),
            text_color=TEXT_SECONDARY,
        ).pack(side="left")
        self.tracking_label = ctk.CTkLabel(
            track_row,
            text="Camera Off",
            font=(FONT_FAMILY, 12, "bold"),
            text_color=TEXT_SECONDARY,
        )
        self.tracking_label.pack(side="right")

        # Divider
        ctk.CTkFrame(info_card, fg_color=BORDER_SUBTLE, height=1).pack(
            fill="x", padx=14, pady=4
        )

        # Auto-speak switch
        auto_row = ctk.CTkFrame(info_card, fg_color="transparent")
        auto_row.pack(fill="x", padx=14, pady=6)
        ctk.CTkLabel(
            auto_row,
            text="Auto-Speak Letters",
            font=(FONT_FAMILY, 12, "bold"),
            text_color=TEXT_PRIMARY,
        ).pack(side="left")

        self.auto_speak_switch = ctk.CTkSwitch(
            auto_row,
            text="",
            variable=self.auto_speak_var,
            onvalue=True,
            offvalue=False,
            progress_color=PRIMARY_PURPLE,
            button_color=TEXT_PRIMARY,
            button_hover_color=ACCENT_LAVENDER,
            fg_color=BTN_NEUTRAL,
            width=44,
        )
        self.auto_speak_switch.pack(side="right")

        # Divider
        ctk.CTkFrame(info_card, fg_color=BORDER_SUBTLE, height=1).pack(
            fill="x", padx=14, pady=4
        )

        # Voice output status
        voice_row = ctk.CTkFrame(info_card, fg_color="transparent")
        voice_row.pack(fill="x", padx=14, pady=(6, 12))
        ctk.CTkLabel(
            voice_row,
            text="Voice Output",
            font=(FONT_FAMILY, 12),
            text_color=TEXT_SECONDARY,
        ).pack(side="left")
        self.voice_status_label = ctk.CTkLabel(
            voice_row,
            text="Ready (Offline Queue)",
            font=(FONT_FAMILY, 12, "bold"),
            text_color=SUCCESS_GREEN,
        )
        self.voice_status_label.pack(side="right")

        # Model threshold note
        ctk.CTkLabel(
            right_card,
            text=f"Minimum prediction threshold: {DEFAULT_CONFIDENCE_THRESHOLD * 100:.0f}%  •  Shortcuts: Enter=Add  Space  Backspace  Q=Exit",
            font=(FONT_FAMILY, 10),
            text_color=TEXT_SECONDARY,
            wraplength=310,
            justify="center",
        ).pack(padx=16, pady=(2, 12))

    def _build_sentence_panel(self) -> None:
        """Bottom panel for word & sentence formation and speech playback."""
        bottom_card = ctk.CTkFrame(
            self.root,
            fg_color=BG_CARD,
            corner_radius=CARD_RADIUS,
            border_width=1,
            border_color=BORDER_SUBTLE,
        )
        bottom_card.pack(fill="x", padx=22, pady=(0, 18))

        header_row = ctk.CTkFrame(bottom_card, fg_color="transparent")
        header_row.pack(fill="x", padx=20, pady=(12, 6))

        ctk.CTkLabel(
            header_row,
            text="Word & Sentence Formation",
            font=(FONT_FAMILY, 14, "bold"),
            text_color=TEXT_PRIMARY,
        ).pack(side="left")

        self.footer_status = ctk.CTkLabel(
            header_row,
            text="Ready — click Start Camera to begin",
            font=(FONT_FAMILY, 11),
            text_color=TEXT_SECONDARY,
        )
        self.footer_status.pack(side="right")

        # Large recognized sentence box
        self.sentence_display = ctk.CTkLabel(
            bottom_card,
            text="Your recognized word or sentence will appear here...",
            font=(FONT_FAMILY, 22, "bold"),
            text_color=TEXT_SECONDARY,
            fg_color=BG_SURFACE,
            corner_radius=INNER_RADIUS,
            anchor="w",
            padx=18,
            height=54,
        )
        self.sentence_display.pack(fill="x", padx=20, pady=(0, 12))

        # Action button row
        btn_row = ctk.CTkFrame(bottom_card, fg_color="transparent")
        btn_row.pack(fill="x", padx=20, pady=(0, 14))
        for col in range(6):
            btn_row.grid_columnconfigure(col, weight=2 if col == 4 else 1)

        ctk.CTkButton(
            btn_row,
            text="+ Add Letter",
            command=self.add_letter,
            font=(FONT_FAMILY, 13, "bold"),
            fg_color=PRIMARY_PURPLE,
            hover_color=PRIMARY_PURPLE_HOVER,
            corner_radius=BUTTON_RADIUS,
            height=40,
        ).grid(row=0, column=0, sticky="ew", padx=(0, 6))

        ctk.CTkButton(
            btn_row,
            text="Space",
            command=self.add_space,
            font=(FONT_FAMILY, 13, "bold"),
            fg_color=BTN_NEUTRAL,
            hover_color=BTN_NEUTRAL_HOVER,
            corner_radius=BUTTON_RADIUS,
            height=40,
        ).grid(row=0, column=1, sticky="ew", padx=6)

        ctk.CTkButton(
            btn_row,
            text="⌫ Backspace",
            command=self.backspace,
            font=(FONT_FAMILY, 13, "bold"),
            fg_color=BTN_NEUTRAL,
            hover_color=BTN_NEUTRAL_HOVER,
            corner_radius=BUTTON_RADIUS,
            height=40,
        ).grid(row=0, column=2, sticky="ew", padx=6)

        ctk.CTkButton(
            btn_row,
            text="Clear",
            command=self.clear_sentence,
            font=(FONT_FAMILY, 13, "bold"),
            fg_color=BTN_NEUTRAL,
            hover_color=BTN_NEUTRAL_HOVER,
            corner_radius=BUTTON_RADIUS,
            height=40,
        ).grid(row=0, column=3, sticky="ew", padx=6)

        self.speak_btn = ctk.CTkButton(
            btn_row,
            text="🔊  Speak Complete Sentence",
            command=self.speak_sentence,
            font=(FONT_FAMILY, 13, "bold"),
            fg_color=PRIMARY_PURPLE,
            hover_color=PRIMARY_PURPLE_HOVER,
            corner_radius=BUTTON_RADIUS,
            height=40,
        )
        self.speak_btn.grid(row=0, column=4, sticky="ew", padx=6)

        ctk.CTkButton(
            btn_row,
            text="Exit",
            command=self.on_exit,
            font=(FONT_FAMILY, 13, "bold"),
            fg_color=BTN_DANGER,
            hover_color=BTN_DANGER_HOVER,
            corner_radius=BUTTON_RADIUS,
            height=40,
        ).grid(row=0, column=5, sticky="ew", padx=(6, 0))

    def _bind_shortcuts(self) -> None:
        """Bind practical keyboard shortcuts for fast exhibition demos."""
        self.root.bind("<Return>", lambda _e: self.add_letter())
        self.root.bind("<space>", lambda _e: self.add_space())
        self.root.bind("<BackSpace>", lambda _e: self.backspace())
        self.root.bind("<Escape>", lambda _e: self.clear_sentence())
        self.root.bind("q", lambda _e: self.on_exit())
        self.root.bind("Q", lambda _e: self.on_exit())

    def _refresh_sentence_display(self) -> None:
        if self.sentence_text:
            self.sentence_display.configure(
                text=self.sentence_text,
                text_color=TEXT_PRIMARY,
            )
        else:
            self.sentence_display.configure(
                text="Your recognized word or sentence will appear here...",
                text_color=TEXT_SECONDARY,
            )

    def start_camera(self) -> None:
        """Load trained models, open webcam, and start the responsive after() loop."""
        if self.camera_running:
            self.footer_status.configure(text="Camera is already running.")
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
            self.footer_status.configure(text="Error starting camera or loading model.")
            return

        self.smoother.clear()
        self.dynamic_recognizer.clear()
        self.last_spoken_letter = None
        self.camera_running = True

        self.start_btn.configure(state="disabled")
        self.stop_btn.configure(state="normal")
        self.system_status_label.configure(
            text="●  Camera Live",
            text_color=SUCCESS_GREEN,
        )
        dyn_info = (
            f" + Dynamic {', '.join(self.dynamic_labels)}"
            if self.dynamic_labels
            else ""
        )
        self.footer_status.configure(
            text=f"Live recognition active ({len(self.supported_labels)} static letters{dyn_info})"
        )
        self._update_frame()

    def _update_frame(self) -> None:
        """Read one frame, run MediaPipe + model, preserve aspect ratio, and schedule next."""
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

        frame = self.cv2.flip(frame, 1)
        results = detect_hand(frame, self.hands)
        hand_landmarks, landmark_count = get_hand_landmarks(results)

        if hand_landmarks is not None:
            self.mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                self.mp_hands.HAND_CONNECTIONS,
                self.mp_drawing.DrawingSpec(color=(167, 139, 250), thickness=2, circle_radius=4),
                self.mp_drawing.DrawingSpec(color=(134, 239, 172), thickness=2),
            )

        try:
            raw_label, raw_confidence = predict_letter(self.model, hand_landmarks)
            smooth_label, smooth_confidence = self.smoother.update(raw_label, raw_confidence)
            dyn_label, dyn_confidence = self.dynamic_recognizer.update(hand_landmarks)
        except Exception as error:
            smooth_label, smooth_confidence = None, 0.0
            dyn_label, dyn_confidence = None, 0.0
            self.footer_status.configure(text=f"Skipped invalid frame: {error}")

        is_dynamic = dyn_label is not None
        if is_dynamic:
            smooth_label, smooth_confidence = dyn_label, dyn_confidence

        # Update recognition card with REAL confidence & progress bar
        if hand_landmarks is None or smooth_label is None:
            self.current_stable_letter = None
            self.current_confidence = 0.0
            self.last_spoken_letter = None
            self.camera_badge.configure(text="●  No Hand Detected", text_color=DANGER_ROSE)
            self.tracking_label.configure(text="Searching...", text_color=TEXT_SECONDARY)
            self.letter_label.configure(text="--", text_color=TEXT_SECONDARY)
            self.confidence_value_label.configure(text="--%", text_color=TEXT_SECONDARY)
            self.confidence_bar.set(0.0)
            self.confidence_bar.configure(progress_color=PRIMARY_PURPLE)
            self.dynamic_note_label.configure(
                text="Show one hand clearly inside the camera frame.",
                text_color=TEXT_SECONDARY,
            )
        elif (not is_dynamic) and smooth_confidence < DEFAULT_CONFIDENCE_THRESHOLD:
            self.current_stable_letter = None
            self.current_confidence = smooth_confidence
            self.camera_badge.configure(text="●  Hand Detected", text_color=WARNING_AMBER)
            self.tracking_label.configure(
                text=f"Active ({landmark_count}/21 pts)",
                text_color=WARNING_AMBER,
            )
            self.letter_label.configure(text="?", text_color=WARNING_AMBER)
            self.confidence_value_label.configure(
                text=f"{smooth_confidence * 100:.1f}%",
                text_color=WARNING_AMBER,
            )
            self.confidence_bar.set(min(max(smooth_confidence, 0.0), 1.0))
            self.confidence_bar.configure(progress_color=WARNING_AMBER)
            self.dynamic_note_label.configure(
                text=f"Low confidence (best guess: {smooth_label})",
                text_color=WARNING_AMBER,
            )
        else:
            self.current_stable_letter = smooth_label
            self.current_confidence = smooth_confidence
            self.camera_badge.configure(
                text="●  Dynamic Sign" if is_dynamic else "●  Hand Detected",
                text_color=SUCCESS_GREEN,
            )
            self.tracking_label.configure(
                text=f"Active ({landmark_count}/21 pts)",
                text_color=SUCCESS_GREEN,
            )
            self.letter_label.configure(text=smooth_label, text_color=ACCENT_LAVENDER)
            self.confidence_value_label.configure(
                text=f"{smooth_confidence * 100:.1f}%",
                text_color=SUCCESS_GREEN if smooth_confidence >= 0.80 else TEXT_PRIMARY,
            )
            self.confidence_bar.set(min(max(smooth_confidence, 0.0), 1.0))
            self.confidence_bar.configure(
                progress_color=SUCCESS_GREEN if smooth_confidence >= 0.80 else PRIMARY_PURPLE
            )

            if is_dynamic:
                self.dynamic_note_label.configure(
                    text=f"Dynamic motion recognized: '{smooth_label}'",
                    text_color=SUCCESS_GREEN,
                )
            elif smooth_label in DYNAMIC_LETTERS:
                self.dynamic_note_label.configure(
                    text=f"Note: '{smooth_label}' is a dynamic sign (motion module optional).",
                    text_color=WARNING_AMBER,
                )
            else:
                self.dynamic_note_label.configure(
                    text="Stable confident prediction",
                    text_color=SUCCESS_GREEN,
                )

            # Queue automatic offline speech only when a NEW confident letter appears
            if self.auto_speak_var.get() and smooth_label != self.last_spoken_letter:
                self._auto_speak_letter(smooth_label)

        # Render live video while strictly preserving original camera aspect ratio
        rgb = self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2RGB)
        img_h, img_w = rgb.shape[:2]
        box_w = max(self.video_container.winfo_width() - 12, 320)
        box_h = max(self.video_container.winfo_height() - 12, 240)
        scale = min(box_w / img_w, box_h / img_h)
        disp_w = max(int(img_w * scale), 1)
        disp_h = max(int(img_h * scale), 1)

        pil_image = Image.fromarray(rgb)
        self.current_ctk_image = ctk.CTkImage(
            light_image=pil_image,
            dark_image=pil_image,
            size=(disp_w, disp_h),
        )
        self.video_label.configure(image=self.current_ctk_image, text="")

        self.after_job_id = self.root.after(FRAME_DELAY_MS, self._update_frame)

    def _auto_speak_letter(self, letter: str) -> None:
        self.last_spoken_letter = letter
        self.voice_status_label.configure(
            text=f"Speaking '{letter}'...",
            text_color=ACCENT_LAVENDER,
        )

        def _done(ok: bool, msg: str) -> None:
            try:
                self.root.after(0, lambda: self._on_speech_done(ok, msg, is_manual=False))
            except (tk.TclError, RuntimeError):
                pass

        enqueue_speech(letter, on_complete=_done)

    def speak_sentence(self) -> None:
        cleaned = self.sentence_text.strip()
        if not cleaned:
            messagebox.showinfo(
                "Nothing to Speak",
                "Build a word or sentence first using 'Add Letter' or 'Space'.",
            )
            return

        self.speak_btn.configure(state="disabled", text="Speaking...")
        self.voice_status_label.configure(
            text="Speaking sentence...",
            text_color=ACCENT_LAVENDER,
        )

        def _done(ok: bool, msg: str) -> None:
            try:
                self.root.after(0, lambda: self._on_speech_done(ok, msg, is_manual=True))
            except (tk.TclError, RuntimeError):
                pass

        enqueue_speech(cleaned, on_complete=_done)

    def _on_speech_done(self, ok: bool, msg: str, is_manual: bool = False) -> None:
        if is_manual and self.speak_btn.winfo_exists():
            self.speak_btn.configure(state="normal", text="🔊  Speak Complete Sentence")

        if ok:
            self.voice_status_label.configure(text=msg, text_color=SUCCESS_GREEN)
        else:
            self.voice_status_label.configure(
                text="Speech unavailable",
                text_color=WARNING_AMBER,
            )
            if is_manual:
                messagebox.showerror("Speech Error", msg)

    def add_letter(self) -> None:
        if self.current_stable_letter is None:
            self.footer_status.configure(text="No confident letter detected to add.")
            return
        self.sentence_text += self.current_stable_letter
        self._refresh_sentence_display()
        self.footer_status.configure(text=f"Added '{self.current_stable_letter}'")

    def add_space(self) -> None:
        if self.sentence_text and not self.sentence_text.endswith(" "):
            self.sentence_text += " "
            self._refresh_sentence_display()
            self.footer_status.configure(text="Added space.")

    def backspace(self) -> None:
        if not self.sentence_text:
            return
        self.sentence_text = self.sentence_text[:-1]
        self._refresh_sentence_display()
        self.footer_status.configure(text="Removed last character.")

    def clear_sentence(self) -> None:
        self.sentence_text = ""
        self._refresh_sentence_display()
        self.footer_status.configure(text="Cleared sentence.")

    def stop_camera(self) -> None:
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
        self.current_stable_letter = None
        self.current_confidence = 0.0
        self.last_spoken_letter = None
        self.current_ctk_image = None

        self.video_label.configure(
            image="",
            text="Camera preview is off\n\nClick 'Start Camera' below to begin real-time detection",
        )
        self.camera_badge.configure(text="●  Camera Off", text_color=TEXT_SECONDARY)
        self.tracking_label.configure(text="Camera Off", text_color=TEXT_SECONDARY)
        self.letter_label.configure(text="--", text_color=ACCENT_LAVENDER)
        self.confidence_value_label.configure(text="--%", text_color=TEXT_PRIMARY)
        self.confidence_bar.set(0.0)
        self.dynamic_note_label.configure(
            text="Waiting for hand sign...",
            text_color=TEXT_SECONDARY,
        )
        self.system_status_label.configure(
            text="●  Offline AI Ready" if MODEL_PATH.exists() else "●  Model Missing",
            text_color=SUCCESS_GREEN if MODEL_PATH.exists() else WARNING_AMBER,
        )
        self.start_btn.configure(state="normal")
        self.stop_btn.configure(state="disabled")
        self.footer_status.configure(text="Camera stopped.")

    def _release_resources(self) -> None:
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
        self.stop_camera()
        shutdown_speech()
        self.root.destroy()


def main() -> None:
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("dark-blue")
    root = ctk.CTk()
    SignSpeakApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
