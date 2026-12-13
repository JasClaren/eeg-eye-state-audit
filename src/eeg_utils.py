"""Shared helpers for the notebooks: paths, loading, sensor-glitch cleaning, filters and plot style."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import signal

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "eeg-headset.csv"
TABLES = ROOT / "outputs" / "tables"
FIGURES = ROOT / "outputs" / "figures"

FS = 128  # sampling rate (Hz)
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}

# Colours used in every figure: orange = shuffled split, blue = honest split / eyes closed, grey = eyes open
ORANGE, BLUE, GRAY, INK, MUTE = "#f47230", "#257de0", "#8a8580", "#191919", "#666666"


def load(path=DATA):
    """Read the CSV; column 'P' is electrode P7 of the 10-20 montage, so rename it."""
    df = pd.read_csv(path)
    df = df.rename(columns={"P": "P7"})
    ch = [c for c in df.columns if c != "eye_state"]
    return df, ch


def clean(df, ch, z_thr=8.0, min_share=0.5):
    """Replace sensor-glitch rows by linear interpolation; return a copy and the glitch-row mask.

    A glitch row is one where at least `min_share` of the channels are extreme (robust |z| > z_thr)
    at the same instant. Single-channel extremes (blinks at frontal sites, muscle bursts) are
    physiology, not corruption, and are kept."""
    x = df[ch].copy()
    med = x.median()
    mad = (x - med).abs().median() * 1.4826
    ext = ((x - med) / mad).abs() > z_thr
    glitch = ext.mean(axis=1) >= min_share
    x = x.mask(glitch, axis=0).interpolate(limit_direction="both")
    out = df.copy()
    out[ch] = x
    return out, glitch


def bandpass(x, lo=1.0, hi=40.0, fs=FS, order=4):
    """Zero-phase Butterworth band-pass (uses past and future samples; for analysis only)."""
    b, a = signal.butter(order, [lo, hi], btype="band", fs=fs)
    return signal.filtfilt(b, a, x, axis=0)


def causal_bandpass(x, lo=1.0, hi=40.0, fs=FS, order=4):
    """Causal Butterworth band-pass: uses past samples only, as a real-time system would."""
    sos = signal.butter(order, [lo, hi], btype="band", fs=fs, output="sos")
    return signal.sosfilt(sos, x, axis=0)


def segments(labels):
    """0-based id of the contiguous run (block of identical labels) each sample belongs to."""
    lab = pd.Series(labels)
    return (lab != lab.shift()).cumsum().values - 1


def set_style():
    """Plot style shared by all figures, and make sure the output folders exist."""
    TABLES.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": MUTE,
                         "xtick.color": MUTE, "ytick.color": MUTE, "axes.grid": True, "grid.color": "#e7e7e7",
                         "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.dpi": 100, "savefig.dpi": 150})


def save_fig(fig, name):
    """Save a figure as outputs/figures/<name>.png (150 dpi) and show it in the notebook."""
    fig.tight_layout()
    fig.savefig(FIGURES / f"{name}.png")
    plt.show()
