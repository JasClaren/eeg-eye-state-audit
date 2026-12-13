"""Cross-validation schemes and window features used in notebook 03 (validation and leakage)."""
import numpy as np
from scipy import signal
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import KFold

from eeg_utils import BANDS, FS, bandpass, causal_bandpass


def splits(n, scheme, k=10, gap=0, seed=0):
    """Train/test index pairs for n time-ordered samples.

    random  : shuffled K-fold (the usual protocol in published work on this file)
    blocked : each test fold is one contiguous block; `gap` samples on each side are purged from training
    forward : train on the past only, test on the next block (expanding window, last 7 of 10 blocks)"""
    if scheme == "random":
        yield from KFold(k, shuffle=True, random_state=seed).split(np.arange(n))
    elif scheme == "blocked":
        edges = np.linspace(0, n, k + 1).astype(int)
        for i in range(k):
            te = np.arange(edges[i], edges[i + 1])
            tr = np.r_[0:max(0, edges[i] - gap), min(n, edges[i + 1] + gap):n]
            yield tr, te
    elif scheme == "forward":
        edges = np.linspace(0, n, k + 1).astype(int)
        for i in range(3, k):  # some history is needed before the first test block
            tr = np.arange(0, max(0, edges[i] - gap))
            te = np.arange(edges[i], edges[i + 1])
            yield tr, te


def evaluate(X, y, model_fn, scheme, gap=0):
    """Accuracy and balanced accuracy pooled over all test folds of a 10-fold scheme."""
    pred = np.full(len(y), -1)
    for tr, te in splits(len(y), scheme, gap=gap):
        m = model_fn()
        m.fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
    mask = pred >= 0
    return accuracy_score(y[mask], pred[mask]), balanced_accuracy_score(y[mask], pred[mask])


def interleaved_splits(n, scheme, k=10, gap=0, seed=0):
    """Variant used for the misalignment test and robustness grid: 'random' deals one random
    permutation into k folds; anything else is the blocked scheme with a purge gap."""
    rng = np.random.default_rng(seed)
    if scheme == "random":
        perm = rng.permutation(n)
        for i in range(k):
            te = np.sort(perm[i::k])
            tr = np.setdiff1d(np.arange(n), te)
            yield tr, te
    else:
        edges = np.linspace(0, n, k + 1).astype(int)
        for i in range(k):
            te = np.arange(edges[i], edges[i + 1])
            tr = np.r_[0:max(0, edges[i] - gap), min(n, edges[i + 1] + gap):n]
            yield tr, te


def cv_score(X, y, model_fn, scheme, k=10, gap=0, proba=False):
    """Accuracy (or ROC-AUC when proba=True) pooled over the folds of `interleaved_splits`."""
    pred = np.zeros(len(y))
    for tr, te in interleaved_splits(len(y), scheme, k, gap):
        m = model_fn()
        m.fit(X[tr], y[tr])
        pred[te] = m.predict_proba(X[te])[:, 1] if proba else m.predict(X[te])
    if proba:
        return roc_auc_score(y, pred)
    return accuracy_score(y, pred.astype(int))


def window_features(raw, y, ch, win=FS, hop=FS // 4):
    """1-s windows every 0.25 s: log band power per channel (4 bands x 14) + mean slow (<0.5 Hz) level
    per channel = 70 features. The label is taken at the window's last sample (causal)."""
    n = len(y)
    Xf = bandpass(raw, 1, 40)
    slow_lp = signal.filtfilt(*signal.butter(2, 0.5, btype="low", fs=FS), raw - np.median(raw, axis=0), axis=0)
    rows, ylab, t_end = [], [], []
    for s in range(0, n - win + 1, hop):
        e = s + win
        f, p = signal.welch(Xf[s:e], fs=FS, nperseg=win, axis=0)
        feats = [np.log(p[(f >= lo) & (f < hi)].mean(axis=0)) for lo, hi in BANDS.values()]
        feats.append(slow_lp[s:e].mean(axis=0))
        rows.append(np.concatenate(feats))
        ylab.append(y[e - 1])
        t_end.append(e / FS)
    names = [f"{b}_{c}" for b in BANDS for c in ch] + [f"slow_{c}" for c in ch]
    return np.array(rows), np.array(ylab), np.array(t_end), names


def drift_corrected_features(raw, y, win_s, hop_s=0.25, base_s=10.0):
    """Real-time-capable window features: causal 1-40 Hz band power per band and channel, plus the
    window's mean level minus the mean of the previous `base_s` seconds (removes slow drift)."""
    n = len(y)
    win, hop, base = int(win_s * FS), int(hop_s * FS), int(base_s * FS)
    Xf = causal_bandpass(raw, 1, 40)
    lvl = raw - np.median(raw, axis=0)
    cs = np.cumsum(np.vstack([np.zeros((1, raw.shape[1])), lvl]), axis=0)
    F, Y = [], []
    for e in range(max(win, base), n + 1, hop):
        s = e - win
        f, p = signal.welch(Xf[s:e], fs=FS, nperseg=min(win, 2 * FS), axis=0)
        bp = [np.log(p[(f >= lo) & (f < hi)].mean(axis=0)) for lo, hi in BANDS.values()]
        cur = lvl[s:e].mean(axis=0)
        past = (cs[e] - cs[e - base]) / base
        F.append(np.concatenate(bp + [cur - past]))
        Y.append(y[e - 1])
    return np.array(F), np.array(Y)
