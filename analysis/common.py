"""Shared loading / cleaning / feature helpers for the EEG eye-state analysis."""
import numpy as np
import pandas as pd
from scipy import signal

FS = 128
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}


def load(path):
    df = pd.read_csv(path)
    df = df.rename(columns={"P": "P7"})  # 'P' is the P7 electrode of the 10-20 montage
    ch = [c for c in df.columns if c != "eye_state"]
    return df, ch


def clean(df, ch, z_thr=8.0, min_share=0.5):
    """Replace sensor-glitch rows by linear interpolation; return copy + row mask.
    A glitch row is one where at least `min_share` of channels are extreme (robust |z| > z_thr)
    at the same instant. Single-channel extremes (blinks at frontal sites, muscle bursts)
    are physiology, not corruption, and are kept."""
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
    b, a = signal.butter(order, [lo, hi], btype="band", fs=fs)
    return signal.filtfilt(b, a, x, axis=0)


def causal_bandpass(x, lo=1.0, hi=40.0, fs=FS, order=4):
    """Causal (real-time-capable) filter: uses past samples only."""
    sos = signal.butter(order, [lo, hi], btype="band", fs=fs, output="sos")
    return signal.sosfilt(sos, x, axis=0)


def segments(labels):
    lab = pd.Series(labels)
    return (lab != lab.shift()).cumsum().values - 1  # 0-based segment id
