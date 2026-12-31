"""
theme.py
--------
Midnight AI design theme and cross-platform typography for SignSpeak AI.

Keeping colors, radii, spacing, and fonts here separates frontend styling
from webcam/recognition logic.
"""

from __future__ import annotations

import sys

# Midnight AI Color Palette
BG_APP = "#0B1020"              # Deep black/navy main background
BG_CARD = "#151D30"             # Card container background
BG_SURFACE = "#0F1629"          # Recessed inner surface (video box, text box)
BORDER_SUBTLE = "#24304A"       # Soft card/input outline

PRIMARY_PURPLE = "#6947ED"      # Primary action purple
PRIMARY_PURPLE_HOVER = "#5836DB"
ACCENT_LAVENDER = "#A78BFA"     # Highlight letter & subtle accents
TEXT_PRIMARY = "#F8FAFC"        # Crisp white-slate text
TEXT_SECONDARY = "#94A3B8"      # Muted slate labels

SUCCESS_GREEN = "#86EFAC"       # Detected / Online / High confidence
WARNING_AMBER = "#FCD34D"       # Uncertain / Low confidence
DANGER_ROSE = "#FDA4AF"         # No hand / Error text

BTN_NEUTRAL = "#1E293B"         # Secondary button background
BTN_NEUTRAL_HOVER = "#2B3A55"
BTN_DANGER = "#881337"          # Stop / Exit button
BTN_DANGER_HOVER = "#9F1239"

# Shape & spacing tokens
CARD_RADIUS = 16
INNER_RADIUS = 12
BUTTON_RADIUS = 10


def get_font_family() -> str:
    """Return a clean, installed UI font family across Windows, macOS, and Linux."""
    if sys.platform == "win32":
        return "Segoe UI"
    if sys.platform == "darwin":
        return "Helvetica"
    return "DejaVu Sans"


FONT_FAMILY = get_font_family()
