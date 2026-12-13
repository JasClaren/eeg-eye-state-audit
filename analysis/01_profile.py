"""Step 1: structure and data quality of the EEG eye-state recording.

Usage: python analysis/01_profile.py data/eeg-headset.csv [outputs/tables]
Saves: eda_overview.csv, eda_channel_summary.csv, eda_label_runs.csv, eda_glitch_rows.csv, eda_autocorr.csv
"""
import os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load, clean, segments, FS

OUT = sys.argv[2] if len(sys.argv) > 2 else "outputs/tables"
os.makedirs(OUT, exist_ok=True)
df_raw, ch = load(sys.argv[1])
df, glitch = clean(df_raw, ch)
y = df.eye_state.values

# --- per-channel summary: raw distribution, robust spread, extremes
x = df_raw[ch]
med = x.median(); mad = (x - med).abs().median() * 1.4826
ext = ((x - med) / mad).abs() > 8
summ = pd.DataFrame({
    "mean_raw": x.mean(), "sd_raw": x.std(), "min_raw": x.min(), "p01_raw": x.quantile(0.01),
    "median": med, "p99_raw": x.quantile(0.99), "max_raw": x.max(), "robust_sd": mad,
    "extreme_samples_|z|>8": ext.sum(), "extreme_in_glitch_rows": ext[glitch].sum(),
    "sd_after_glitch_fix": df[ch].std(),
    "lag1_autocorr": [df[c].autocorr(1) for c in ch],
})
summ.index.name = "channel"
summ.round(3).to_csv(f"{OUT}/eda_channel_summary.csv")
print(summ.round(1).to_string())

# --- glitch rows (most channels extreme at the same instant)
g = df_raw.loc[glitch, ch].copy()
g.insert(0, "time_s", (g.index / FS).round(3)); g.insert(1, "eye_state", df_raw.eye_state[glitch])
g.to_csv(f"{OUT}/eda_glitch_rows.csv", index_label="row")
print("\nglitch rows:\n", g.round(1).to_string())

# --- label runs (contiguous blocks)
seg = segments(y)
runs = pd.DataFrame({"seg": seg, "y": y}).groupby("seg").agg(eye_state=("y", "first"), samples=("y", "size"))
runs["state_name"] = runs.eye_state.map({1: "open", 2: "closed"})
runs["start_s"] = pd.Series(np.arange(len(y)) / FS).groupby(seg).first().round(3).values
runs["duration_s"] = (runs.samples / FS).round(3)
runs["blink_like"] = (runs.eye_state == 2) & (runs.duration_s < 0.6)
runs.to_csv(f"{OUT}/eda_label_runs.csv", index_label="run")
print("\nlabel runs:\n", runs.to_string())
print("\nrun duration by state:\n", runs.groupby("state_name").duration_s.describe().round(2))

# --- autocorrelation decay (mean over channels, glitch rows fixed)
Xc = (df[ch].values - df[ch].values.mean(0)) / df[ch].values.std(0)
lags = [1, 2, 4, 8, 16, 32, 64, 128, 256, 384, 640, 1280]
ac = pd.DataFrame({"lag_samples": lags, "lag_s": np.round(np.array(lags) / FS, 4),
                   "mean_autocorr": [np.mean([np.corrcoef(Xc[:-L, j], Xc[L:, j])[0, 1] for j in range(len(ch))]) for L in lags]})
ac.round(4).to_csv(f"{OUT}/eda_autocorr.csv", index=False)
print("\nautocorrelation:\n", ac.round(3).to_string(index=False))

# --- overview
counts = df.eye_state.value_counts()
local = ext.any(axis=1) & ~glitch
ov = pd.Series({
    "rows": len(df), "channels": len(ch), "sampling_rate_hz": FS, "duration_s": round(len(df) / FS, 2),
    "missing_values": int(df_raw.isna().sum().sum()), "duplicate_rows": int(df_raw.duplicated().sum()),
    "open_samples (label 1)": int(counts.get(1, 0)), "closed_samples (label 2)": int(counts.get(2, 0)),
    "closed_share": round(float((y == 2).mean()), 4), "label_runs": int(len(runs)),
    "blink_like_closed_runs (<0.6 s)": int(runs.blink_like.sum()), "glitch_rows_interpolated": int(glitch.sum()),
    "rows_with_local_extremes_kept": int(local.sum()), "max_raw_value": float(x.values.max()),
    "mean_lag1_autocorr": round(float(ac.mean_autocorr.iloc[0]), 4),
}, dtype=object)
ov.to_csv(f"{OUT}/eda_overview.csv", header=["value"], index_label="item")
print("\noverview:\n", ov.to_string())
