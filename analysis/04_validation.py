"""Step 4: how much of the 'famous' accuracy is leakage?
Compare random K-fold vs blocked (purged) K-fold vs forward (train-past/test-future),
for raw-sample models, a timestamp-only 'canary' model, and windowed EEG features.

Usage: python analysis/04_validation.py data/eeg-headset.csv [outputs/tables]
Saves: validation_results.csv, label_lag_scan.csv, window_feature_importance.csv
"""
import os, sys, json
import numpy as np
import pandas as pd
from scipy import signal
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, balanced_accuracy_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load, clean, bandpass, FS, BANDS

OUT = sys.argv[2] if len(sys.argv) > 2 else "outputs/tables"
os.makedirs(OUT, exist_ok=True)
df, ch = load(sys.argv[1])
df, _ = clean(df, ch)
y_all = (df.eye_state.values == 2).astype(int)
N = len(y_all)
t_all = np.arange(N) / FS


def splits(n, scheme, k=10, gap=0, seed=0):
    if scheme == "random":
        yield from KFold(k, shuffle=True, random_state=seed).split(np.arange(n))
    elif scheme == "blocked":
        edges = np.linspace(0, n, k + 1).astype(int)
        for i in range(k):
            te = np.arange(edges[i], edges[i + 1])
            tr = np.r_[0:max(0, edges[i] - gap), min(n, edges[i + 1] + gap):n]
            yield tr, te
    elif scheme == "forward":  # expanding window: train on past only, test on the next block
        edges = np.linspace(0, n, k + 1).astype(int)
        for i in range(3, k):  # need some history first
            tr = np.arange(0, max(0, edges[i] - gap))
            te = np.arange(edges[i], edges[i + 1])
            yield tr, te


def evaluate(X, y, model_fn, scheme, gap):
    pred = np.full(len(y), -1)
    for tr, te in splits(len(y), scheme, gap=gap):
        m = model_fn()
        m.fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
    mask = pred >= 0
    return accuracy_score(y[mask], pred[mask]), balanced_accuracy_score(y[mask], pred[mask])


models = {
    "kNN (k=1)": lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(1)),
    "kNN (k=5)": lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
    "Random forest": lambda: RandomForestClassifier(200, n_jobs=-1, random_state=0),
    "Logistic regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
}

results = []
# --- A. per-sample raw values (the common approach) + the timestamp-only canary
X_raw = df[ch].values
X_time = t_all.reshape(-1, 1)
for scheme, gap in [("random", 0), ("blocked", 0), ("blocked", FS), ("forward", FS)]:
    for name, fn in models.items():
        acc, bacc = evaluate(X_raw, y_all, fn, scheme, gap)
        results.append(dict(features="raw 14-ch sample", model=name, scheme=scheme, gap_s=gap / FS, acc=acc, bacc=bacc))
        print(results[-1], flush=True)
    acc, bacc = evaluate(X_time, y_all, models["kNN (k=5)"], scheme, gap)
    results.append(dict(features="timestamp only (canary)", model="kNN (k=5)", scheme=scheme, gap_s=gap / FS, acc=acc, bacc=bacc))
    print(results[-1], flush=True)

# --- B. windowed features (1 s windows, 0.25 s hop): band powers + slow level per channel
win, hop = FS, FS // 4
Xf = bandpass(df[ch].values, 1, 40)
slow_lp = signal.filtfilt(*signal.butter(2, 0.5, btype="low", fs=FS), df[ch].values - df[ch].median().values, axis=0)
rows, ylab, tw = [], [], []
for s in range(0, N - win + 1, hop):
    e = s + win
    f, p = signal.welch(Xf[s:e], fs=FS, nperseg=win, axis=0)
    feats = [np.log(p[(f >= lo) & (f < hi)].mean(axis=0)) for lo, hi in BANDS.values()]
    feats.append(slow_lp[s:e].mean(axis=0))
    rows.append(np.concatenate(feats))
    ylab.append(y_all[e - 1])  # label at window end (causal)
    tw.append(e / FS)
XW = np.array(rows); yW = np.array(ylab)
names_w = [f"{b}_{c}" for b in BANDS for c in ch] + [f"slow_{c}" for c in ch]
gapW = int(1.0 / (hop / FS))  # 1 s purge expressed in windows (windows overlap 0.75 s)
wmodels = {
    "Random forest": lambda: RandomForestClassifier(300, n_jobs=-1, random_state=0, min_samples_leaf=3),
    "Gradient boosting": lambda: HistGradientBoostingClassifier(random_state=0),
    "Logistic regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.1)),
}
subsets = {
    "all 70 window features": slice(None),
    "band power only (no slow level)": slice(0, 56),
    "alpha power only": slice(28, 42),
}
for scheme, gap in [("random", 0), ("blocked", gapW), ("forward", gapW)]:
    for sname, sl in subsets.items():
        for name, fn in wmodels.items():
            acc, bacc = evaluate(XW[:, sl], yW, fn, scheme, gap)
            results.append(dict(features="1-s windows: " + sname, model=name, scheme=scheme, gap_s=1.0 if gap else 0.0, acc=acc, bacc=bacc))
            print(results[-1], flush=True)

pd.DataFrame(results).to_csv(f"{OUT}/validation_results.csv", index=False)

# majority baselines per scheme
for scheme in ("random", "blocked", "forward"):
    pred = np.full(N, -1)
    for tr, te in splits(N, scheme, gap=FS):
        pred[te] = int(y_all[tr].mean() >= 0.5)
    m = pred >= 0
    print("majority baseline", scheme, round(accuracy_score(y_all[m], pred[m]), 3), "bacc", round(balanced_accuracy_score(y_all[m], pred[m]), 3))

# --- C. label-lag scan: shift labels relative to EEG windows, blocked CV with RF on all window features
lag_rows = []
for lag_s in np.arange(-2.0, 2.01, 0.25):
    L = int(round(lag_s * FS))
    idx_end = (np.array(tw) * FS).astype(int) - 1 + L  # label taken L samples after window end
    ok = (idx_end >= 0) & (idx_end < N)
    ys = y_all[idx_end[ok]]
    acc, bacc = evaluate(XW[ok], ys, wmodels["Random forest"], "blocked", gapW)
    lag_rows.append(dict(label_shift_s=lag_s, acc=acc, bacc=bacc))
    print("lag", lag_s, round(acc, 3), round(bacc, 3), flush=True)
pd.DataFrame(lag_rows).to_csv(f"{OUT}/label_lag_scan.csv", index=False)

# feature importance (RF trained on everything) for the window features
rf = wmodels["Random forest"](); rf.fit(XW, yW)
imp = pd.Series(rf.feature_importances_, index=names_w).sort_values(ascending=False)
imp.to_csv(f"{OUT}/window_feature_importance.csv")
print(imp.head(15).round(4).to_string())
