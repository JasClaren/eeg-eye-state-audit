"""Step 3: is the label explained by slow drift (DC / <1 Hz)? Is the label time-shifted vs EEG?

Usage: python analysis/03_drift_and_lag.py data/eeg-headset.csv [outputs/tables]
Saves: eda_run_level_means.csv, eda_level_stats.csv, eda_lag_correlation.csv, eda_transition_windows.csv
"""
import os, sys
import numpy as np
import pandas as pd
from scipy import signal
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load, clean, bandpass, segments, FS

OUT = sys.argv[2] if len(sys.argv) > 2 else "outputs/tables"
os.makedirs(OUT, exist_ok=True)
df, ch = load(sys.argv[1])
df, badrow = clean(df, ch)
y = df.eye_state.values
seg = segments(y)
raw = df[ch].values

# 1) segment means of raw (DC-level) values, centred per channel
cen = raw - np.median(raw, axis=0)
segmean = pd.DataFrame(cen).groupby(seg).mean()
segmean.columns = ch
segmean["state"] = pd.Series(y).groupby(seg).first()
segmean["dur"] = pd.Series(y).groupby(seg).size() / FS
print("segment mean (centred raw uV)\n", segmean.round(1).to_string())
d = {}
for c in ch:
    a = cen[y == 2, ch.index(c)]; b = cen[y == 1, ch.index(c)]
    d[c] = (a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)
print("\nCohen's d of raw level (state2-state1) per sample:", {k: round(v, 2) for k, v in sorted(d.items(), key=lambda t: -abs(t[1]))})

# 2) slow component (<0.5 Hz) vs label correlation
b_, a_ = signal.butter(2, 0.5, btype="low", fs=FS)
slow = signal.filtfilt(b_, a_, cen, axis=0)
lab = (y == 2).astype(float)
print("\npoint-biserial r between slow(<0.5Hz) channel level and label:")
print({c: round(np.corrcoef(slow[:, i], lab)[0, 1], 2) for i, c in enumerate(ch)})

# linear trend over time: how much of each channel is just time?
t = np.arange(len(y)) / FS
print("\ncorr(label, time) =", round(np.corrcoef(lab, t)[0, 1], 3))
print("corr(channel level, time):", {c: round(np.corrcoef(slow[:, i], t)[0, 1], 2) for i, c in enumerate(ch)})

# 3) lag analysis: alpha envelope (O1,O2,P7,P8) and frontal slow EOG vs label, lags -3..+3 s
Xb = bandpass(raw, 8, 13)
env = np.abs(signal.hilbert(Xb, axis=0))
smooth = lambda v: pd.Series(v).rolling(FS, center=True, min_periods=1).mean().values
occ = smooth(np.log(env[:, [ch.index(c) for c in ("O1", "O2", "P7", "P8")]].mean(axis=1)))
front = slow[:, [ch.index(c) for c in ("AF3", "AF4", "F7", "F8")]].mean(axis=1)

def lagcorr(sig, lab, lags):
    out = []
    for L in lags:  # positive L: label lags the signal (signal leads)
        if L >= 0:
            out.append(np.corrcoef(sig[: len(sig) - L], lab[L:])[0, 1])
        else:
            out.append(np.corrcoef(sig[-L:], lab[: len(lab) + L])[0, 1])
    return np.array(out)

lags = np.arange(-3 * FS, 3 * FS + 1, 8)
for name, s in [("occipital alpha env", occ), ("frontal slow level", front)]:
    r = lagcorr(s, lab, lags)
    i = np.argmax(np.abs(r))
    print(f"\n{name}: r at lag0 = {r[lags == 0][0]:.3f}; max |r| = {r[i]:.3f} at lag {lags[i]/FS:+.2f}s")

# per-channel slow-level lag peaks
for c in ch:
    r = lagcorr(slow[:, ch.index(c)], lab, lags)
    i = np.argmax(np.abs(r))
    print(f"{c:4s} slow level: r0={r[lags==0][0]:+.2f}  peak {r[i]:+.2f} at {lags[i]/FS:+.2f}s")

# 4) transition-locked averages: what happens in each channel around 1->2 and 2->1 transitions
trans = np.where(np.diff(y) != 0)[0] + 1
pre, post = 2 * FS, 2 * FS
fast = bandpass(raw, 0.5, 20)
for kind, val in (("open->closed? (1->2)", 2), ("2->1", 1)):
    ids = [i for i in trans if y[i] == val and i - pre >= 0 and i + post < len(y)]
    ep = np.stack([fast[i - pre:i + post] for i in ids])  # (n, time, ch)
    m = ep.mean(axis=0)
    tt = (np.arange(-pre, post)) / FS
    print(f"\n{kind}: n={len(ids)} transitions; mean frontal (AF3,AF4,F7,F8) deflection by time window:")
    for w0, w1 in [(-2, -1), (-1, -0.5), (-0.5, 0), (0, 0.5), (0.5, 1), (1, 2)]:
        mk = (tt >= w0) & (tt < w1)
        print(f"  [{w0:+.1f},{w1:+.1f})s  " + "  ".join(f"{c}:{m[mk, ch.index(c)].mean():+6.1f}" for c in ("AF3", "AF4", "F7", "F8", "O1", "O2")))

# ---- save tables (label 1 = open, 2 = closed)
segmean.round(3).to_csv(f"{OUT}/eda_run_level_means.csv", index_label="run")
pd.DataFrame({"cohens_d_level_closed_minus_open": pd.Series(d),
              "r_slow_level_vs_closed": [np.corrcoef(slow[:, i], lab)[0, 1] for i in range(len(ch))],
              "r_slow_level_vs_time": [np.corrcoef(slow[:, i], t)[0, 1] for i in range(len(ch))]},
             index=ch).round(4).to_csv(f"{OUT}/eda_level_stats.csv", index_label="channel")
lagrows = []
for name, s in [("occipital alpha envelope (O1,O2,P7,P8)", occ), ("frontal slow level (AF3,AF4,F7,F8)", front)] + \
               [(f"{c} slow level", slow[:, ch.index(c)]) for c in ch]:
    r = lagcorr(s, lab, lags); i = int(np.argmax(np.abs(r)))
    lagrows.append(dict(signal=name, r_in_sync=round(float(r[lags == 0][0]), 4), peak_r=round(float(r[i]), 4),
                        peak_lag_s=round(lags[i] / FS, 4)))
pd.DataFrame(lagrows).to_csv(f"{OUT}/eda_lag_correlation.csv", index=False)  # positive lag: label trails signal
trows = []
for kind, val in (("open->closed", 2), ("closed->open", 1)):
    ids = [i for i in trans if y[i] == val and i - pre >= 0 and i + post < len(y)]
    m = np.stack([fast[i - pre:i + post] for i in ids]).mean(axis=0); tt = np.arange(-pre, post) / FS
    for w0, w1 in [(-2, -1), (-1, -0.5), (-0.5, 0), (0, 0.5), (0.5, 1), (1, 2)]:
        mk = (tt >= w0) & (tt < w1)
        trows.append(dict(direction=kind, n_transitions=len(ids), window=f"[{w0:+.1f},{w1:+.1f}) s",
                          **{c: round(float(m[mk, ch.index(c)].mean()), 3) for c in ch}))
pd.DataFrame(trows).to_csv(f"{OUT}/eda_transition_windows.csv", index=False)
print("saved tables to", OUT)
