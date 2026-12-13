"""Step 5: robustness of the 'honest accuracy ~ chance' finding + label-misalignment test + per-transition timing.

Usage: python analysis/05_robustness.py data/eeg-headset.csv [outputs/tables]
Saves: misalignment_test.csv, robustness_auc.csv, transition_timing.csv
"""
import os, sys
import numpy as np
import pandas as pd
from scipy import signal
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load, clean, bandpass, causal_bandpass, FS, BANDS

OUT = sys.argv[2] if len(sys.argv) > 2 else "outputs/tables"
os.makedirs(OUT, exist_ok=True)
df, ch = load(sys.argv[1])
df, _ = clean(df, ch)
y = (df.eye_state.values == 2).astype(int)
N = len(y)
raw = df[ch].values


def splits(n, scheme, k=10, gap=0, seed=0):
    rng = np.random.default_rng(seed)
    if scheme == "random":
        perm = rng.permutation(n)
        for i in range(k):
            te = np.sort(perm[i::k]); tr = np.setdiff1d(np.arange(n), te)
            yield tr, te
    else:
        edges = np.linspace(0, n, k + 1).astype(int)
        for i in range(k):
            te = np.arange(edges[i], edges[i + 1])
            tr = np.r_[0:max(0, edges[i] - gap), min(n, edges[i + 1] + gap):n]
            yield tr, te


def cv(X, yy, fn, scheme, k=10, gap=0, proba=False):
    pred = np.zeros(len(yy));
    for tr, te in splits(len(yy), scheme, k, gap):
        m = fn(); m.fit(X[tr], yy[tr])
        pred[te] = m.predict_proba(X[te])[:, 1] if proba else m.predict(X[te])
    if proba:
        return roc_auc_score(yy, pred)
    return accuracy_score(yy, pred.astype(int))

knn1 = lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(1))
rf = lambda: RandomForestClassifier(300, n_jobs=-1, random_state=0, min_samples_leaf=3)

# 1) Label-misalignment test: circularly shift labels by S seconds (destroys the true EEG-label link,
#    keeps block structure). If random-CV accuracy stays high, random CV is not measuring EEG->eye-state skill.
rows = []
for S in [0, 5, 15, 30, 58.5]:
    ys = np.roll(y, int(S * FS))
    a_rand = cv(raw, ys, knn1, "random")
    a_blk = cv(raw, ys, knn1, "blocked", gap=FS)
    rows.append(dict(label_shift_s=S, random_cv_acc=a_rand, blocked_cv_acc=a_blk))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(f"{OUT}/misalignment_test.csv", index=False)

# 2) Best-effort honest models: drift-normalised (causal) features, several window lengths, k folds
def window_feats(win_s, hop_s=0.25, base_s=10.0):
    win, hop, base = int(win_s * FS), int(hop_s * FS), int(base_s * FS)
    Xf = causal_bandpass(raw, 1, 40)
    lvl = raw - np.median(raw, axis=0)
    # causal running baseline of level: mean of previous base_s seconds
    cs = np.cumsum(np.vstack([np.zeros((1, raw.shape[1])), lvl]), axis=0)
    F, Y = [], []
    for e in range(max(win, base), N + 1, hop):
        s = e - win
        f, p = signal.welch(Xf[s:e], fs=FS, nperseg=min(win, 2 * FS), axis=0)
        bp = [np.log(p[(f >= lo) & (f < hi)].mean(axis=0)) for lo, hi in BANDS.values()]
        cur = lvl[s:e].mean(axis=0)
        past = (cs[e] - cs[e - base]) / base
        F.append(np.concatenate(bp + [cur - past]))
        Y.append(y[e - 1])
    return np.array(F), np.array(Y), hop_s

rob = []
for win_s in (0.5, 1.0, 2.0, 4.0):
    F, Y, hop_s = window_feats(win_s)
    gapw = int(np.ceil(win_s / hop_s))
    for k in (5, 10, 20):
        for name, fn in (("RF", rf), ("LogReg", lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000)))):
            auc_r = cv(F, Y, fn, "random", k, 0, proba=True)
            auc_b = cv(F, Y, fn, "blocked", k, gapw, proba=True)
            rob.append(dict(window_s=win_s, folds=k, model=name, auc_random=auc_r, auc_blocked=auc_b))
            print(rob[-1], flush=True)
pd.DataFrame(rob).to_csv(f"{OUT}/robustness_auc.csv", index=False)

# 3) Per-transition timing of the frontal eye-movement deflection relative to the labelled transition
hp = bandpass(raw, 0.5, 8)
fr = [ch.index(c) for c in ("AF3", "AF4", "F7", "F8")]
front = np.abs(hp[:, fr]).mean(axis=1)
trans = np.where(np.diff(y) != 0)[0] + 1
tim = []
for i in trans:
    lo, hi = max(0, i - 2 * FS), min(N, i + 2 * FS)
    j = lo + np.argmax(front[lo:hi])
    tim.append(dict(transition_s=i / FS, direction="open->closed" if y[i] == 1 else "closed->open",
                    peak_offset_s=(j - i) / FS, peak_amp=front[j]))
tim = pd.DataFrame(tim)
tim.to_csv(f"{OUT}/transition_timing.csv", index=False)
print(tim.round(2).to_string())
print("median offset (s):", tim.peak_offset_s.median(), " share of peaks before label:", (tim.peak_offset_s < 0).mean())

# Null distribution for that statistic: random time points instead of transitions
rng = np.random.default_rng(1)
null_med = []
for _ in range(2000):
    pts = rng.integers(2 * FS, N - 2 * FS, len(trans))
    offs = [((lo := p - 2 * FS) + np.argmax(front[lo:p + 2 * FS]) - p) / FS for p in pts]
    null_med.append(np.median(offs))
print("null median offset mean/sd:", np.mean(null_med).round(3), np.std(null_med).round(3),
      " p(two-sided) ~", np.mean(np.abs(null_med) >= abs(tim.peak_offset_s.median())).round(3))
# Is the frontal activity larger near transitions than at random times?
near = np.mean([front[max(0, i - FS // 2): i + FS // 2].mean() for i in trans])
rand = np.mean([front[p - FS // 2: p + FS // 2].mean() for p in rng.integers(FS, N - FS, 5000)])
print("mean frontal |0.5-8Hz| within +-0.5s of transitions:", round(near, 2), " vs random times:", round(rand, 2))
