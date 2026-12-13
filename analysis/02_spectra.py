"""Step 2: which label is 'eyes closed'? Spectral comparison per state + per-channel effect sizes."""
import sys
import numpy as np
import pandas as pd
from scipy import signal
sys.path.insert(0, sys.argv[2])
from common import load, clean, bandpass, segments, FS, BANDS

df, ch = load(sys.argv[1])
df, badrow = clean(df, ch)
X = bandpass(df[ch].values)
y = df.eye_state.values
seg = segments(y)

# Welch PSD per state (concatenating samples of each state is fine for a coarse look,
# but do it per segment >= 2 s and average to avoid edge effects)
f = None
psd = {1: [], 2: []}
for s in np.unique(seg):
    idx = np.where(seg == s)[0]
    if len(idx) < 2 * FS:
        continue
    f, p = signal.welch(X[idx], fs=FS, nperseg=2 * FS, axis=0)
    psd[y[idx[0]]].append(p)
for k in psd:
    psd[k] = np.mean(psd[k], axis=0)  # (freq, ch)
    print("state", k, "segments used", "ok")

ratio = pd.DataFrame(psd[2] / psd[1], index=np.round(f, 1), columns=ch)
print("\nPSD ratio state2/state1, selected freqs")
print(ratio.loc[[2.0, 5.0, 8.0, 9.0, 10.0, 11.0, 12.0, 15.0, 20.0, 30.0]].round(2).to_string())

def bandpow(p, lo, hi):
    m = (f >= lo) & (f < hi)
    return p[m].mean(axis=0)

rows = []
for b, (lo, hi) in BANDS.items():
    r = bandpow(psd[2], lo, hi) / bandpow(psd[1], lo, hi)
    rows.append(pd.Series(r, index=ch, name=b))
print("\nband power ratio state2/state1\n", pd.DataFrame(rows).round(2).to_string())

# 1-s windows (non-overlapping, single label) -> per-channel log alpha power; Cohen's d between states
win = FS
feats, labs, segs = [], [], []
for start in range(0, len(X) - win + 1, win // 2):
    idx = slice(start, start + win)
    if len(set(y[idx])) > 1:
        continue
    f2, p = signal.welch(X[idx], fs=FS, nperseg=win, axis=0)
    m = (f2 >= 8) & (f2 < 13)
    feats.append(np.log(p[m].mean(axis=0)))
    labs.append(y[start]); segs.append(seg[start])
F = pd.DataFrame(feats, columns=ch); L = np.array(labs)
d = (F[L == 2].mean() - F[L == 1].mean()) / np.sqrt((F[L == 2].var() + F[L == 1].var()) / 2)
print("\nCohen's d of log alpha power (state2 - state1), 1-s windows:\n", d.sort_values(ascending=False).round(2).to_string())

# peak alpha frequency on occipital channels for each state
for k in (1, 2):
    occ = psd[k][:, [ch.index("O1"), ch.index("O2")]].mean(axis=1)
    m = (f >= 7) & (f <= 14)
    print("state", k, "occipital peak freq in 7-14 Hz:", f[m][np.argmax(occ[m])], "Hz")

# frontal blink deflection: short state-2 segments vs long ones
fr = [ch.index(c) for c in ("AF3", "AF4", "F7", "F8")]
lowX = bandpass(df[ch].values, 0.5, 8)
for s in np.unique(seg):
    idx = np.where(seg == s)[0]
    pk = np.abs(lowX[idx][:, fr]).max()
    print(f"seg {s:2d} state {y[idx[0]]} dur {len(idx)/FS:5.2f}s  frontal 0.5-8Hz peak |amp| {pk:7.1f}")
