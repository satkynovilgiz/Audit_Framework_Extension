"""
plotting.py
============

Shared matplotlib style so every figure across both papers looks
consistent, uses a colorblind-safe palette (Okabe & Ito, 2008), and uses a
serif font family matching the papers' Times New Roman body text.
"""

from __future__ import annotations

import matplotlib.pyplot as plt

# Okabe-Ito colorblind-safe qualitative palette.
COLOR_BLUE = "#0072B2"
COLOR_ORANGE = "#E69F00"
COLOR_BLACK = "#000000"
COLOR_GREEN = "#009E73"
COLOR_VERMILION = "#D55E00"

# Colorblind-safe, perceptually uniform sequential/diverging colormaps.
CMAP_SEQUENTIAL = "viridis"
CMAP_SEQUENTIAL_ALT = "cividis"


def apply_paper_style() -> None:
    """Apply the shared rcParams used to generate every figure in the papers."""
    plt.rcParams.update(
        {
            "font.size": 11,
            "font.family": "serif",
            "font.serif": ["Times New Roman", "DejaVu Serif"],
            "mathtext.fontset": "cm",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 100,
            "savefig.dpi": 200,
        }
    )
