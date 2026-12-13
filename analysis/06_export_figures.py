"""Step 6: export chart data (JSON for the web report) and static PNG figures (for slides / Word).

Usage: python analysis/06_export_figures.py data/eeg-headset.csv [outputs]
Saves: figures/fig1-fig6 PNGs and page_data.json (reads the tables written by steps 04-05)
"""
import os, sys, json
import numpy as np
import pandas as pd
from scipy import signal
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load, clean, bandpass, segments, FS

OUT = sys.argv[2] if len(sys.argv) > 2 else "outputs"
os.makedirs(f"{OUT}/figures", exist_ok=True)
T = f"{OUT}/tables"
df0, ch = load(sys.argv[1])
raw0 = df0[ch].values.copy()
df, badrow = clean(df0, ch)
y = (df.eye_state.values == 2).astype(int)  # 1 = eyes closed (original UCI coding 1=closed)
N = len(y); raw = df[ch].values; t = np.arange(N) / FS
seg = segments(y)

ORANGE, BLUE, GRAY, INK = "#f47230", "#257de0", "#8a8580", "#191919"
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": "#666",
                     "xtick.color": "#666", "ytick.color": "#666", "axes.grid": True, "grid.color": "#e7e7e7",
                     "grid.linewidth": 0.8, "figure.dpi": 150})
data = {}

# ---- 1. headline: accuracy by validation scheme
v = pd.read_csv(f"{T}/validation_results.csv")
rawv = v[v.features.isin(["raw 14-ch sample", "timestamp only (canary)"])]
def get(model, feat, scheme, gap):
    r = rawv[(rawv.model == model) & (rawv.features == feat) & (rawv.scheme == scheme) & (rawv.gap_s == gap)]
    return float(r.acc.iloc[0])
rows = [("1-nearest-neighbour", "kNN (k=1)", "raw 14-ch sample"),
        ("5-nearest-neighbour", "kNN (k=5)", "raw 14-ch sample"),
        ("Random forest", "Random forest", "raw 14-ch sample"),
        ("Logistic regression", "Logistic regression", "raw 14-ch sample"),
        ("Timestamp only, no EEG at all", "kNN (k=5)", "timestamp only (canary)")]
data["headline"] = [dict(name=n, random=get(m, f, "random", 0), blocked=get(m, f, "blocked", 1.0),
                         forward=get(m, f, "forward", 1.0)) for n, m, f in rows]
data["majority"] = float(max(y.mean(), 1 - y.mean()))

fig, ax = plt.subplots(figsize=(8, 3.6))
yy = np.arange(len(rows))[::-1]
ax.barh(yy + 0.18, [d["random"] * 100 for d in data["headline"]], 0.34, color=ORANGE, label="Random 10-fold (shuffled samples)")
ax.barh(yy - 0.18, [d["blocked"] * 100 for d in data["headline"]], 0.34, color=BLUE, label="Blocked 10-fold, 1 s purge gap")
ax.axvline(data["majority"] * 100, color="#666", ls=(0, (6, 4)), lw=1.2)
ax.text(data["majority"] * 100 + 1, len(rows) - 0.45, f"always guess 'open': {data['majority']:.0%}", color="#666", fontsize=8)
for i, d in zip(yy, data["headline"]):
    ax.text(d["random"] * 100 + 1, i + 0.18, f"{d['random']:.1%}", va="center", fontsize=8, color=INK)
    ax.text(d["blocked"] * 100 + 1, i - 0.18, f"{d['blocked']:.1%}", va="center", fontsize=8, color=INK)
ax.set_yticks(yy, [r[0] for r in rows]); ax.set_xlim(0, 110); ax.set_xlabel("Accuracy (%)")
ax.grid(axis="y", visible=False)
ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=2, frameon=False, fontsize=8)
ax.set_title("Same data, same models: the score depends on how you split it", loc="left", fontsize=11, color=INK, pad=14)
fig.tight_layout(); fig.savefig(f"{OUT}/figures/fig1_validation_gap.png"); plt.close(fig)

# ---- 2. misalignment test
mis = pd.read_csv(f"{T}/misalignment_test.csv")
data["misalignment"] = mis.to_dict("records")
fig, ax = plt.subplots(figsize=(7, 3))
xx = np.arange(len(mis))
ax.bar(xx - 0.18, mis.random_cv_acc * 100, 0.34, color=ORANGE, label="Random 10-fold")
ax.bar(xx + 0.18, mis.blocked_cv_acc * 100, 0.34, color=BLUE, label="Blocked, 1 s gap")
ax.set_xticks(xx, ["in sync" if s == 0 else f"shifted {s:g} s" for s in mis.label_shift_s])
ax.axhline(50, color="#666", ls=(0, (6, 4)), lw=1.2); ax.set_ylabel("Accuracy, 1-NN (%)"); ax.set_ylim(0, 105)
ax.grid(axis="x", visible=False); ax.legend(frameon=False, fontsize=8, loc="upper right", bbox_to_anchor=(1, 0.92))
ax.set_title("Labels moved out of sync with the EEG still score 96% under random splits", loc="left", fontsize=11, color=INK)
fig.tight_layout(); fig.savefig(f"{OUT}/figures/fig2_misalignment.png"); plt.close(fig)

# ---- 3. timeline: label blocks, frontal slow activity, occipital alpha envelope
step = FS // 8  # 8 points per second
b, a = signal.butter(2, 4, btype="low", fs=FS)
cen = raw - np.median(raw, axis=0)
frontal = signal.filtfilt(b, a, cen[:, [ch.index("AF3"), ch.index("AF4")]].mean(axis=1))
alpha = np.abs(signal.hilbert(bandpass(raw, 8, 13)[:, [ch.index("O1"), ch.index("O2")]], axis=0)).mean(axis=1)
alpha_s = pd.Series(alpha).rolling(FS, center=True, min_periods=1).mean().values
runs = pd.DataFrame(dict(seg=seg, y=y, t=t)).groupby("seg").agg(state=("y", "first"), start=("t", "first"), end=("t", "last"))
data["timeline"] = dict(t=np.round(t[::step], 3).tolist(), frontal=np.round(frontal[::step], 1).tolist(),
                        alpha=np.round(alpha_s[::step], 2).tolist(),
                        closed=[[round(r.start, 3), round(r.end + 1 / FS, 3)] for r in runs.itertuples() if r.state == 1],
                        corrupt=sorted(set(np.round(np.where(badrow)[0] / FS, 1).tolist())))
fig, axs = plt.subplots(2, 1, figsize=(10, 4.2), sharex=True)
for ax in axs:
    for s0, s1 in data["timeline"]["closed"]:
        ax.axvspan(s0, s1, color="#191919", alpha=0.08, lw=0)
axs[0].plot(t, frontal, color=BLUE, lw=1); axs[0].set_ylabel("Frontal AF3/AF4\nslow activity (µV)")
axs[0].set_title("117 s of one person: shaded = eyes closed. Frontal eye-movement activity spikes at transitions; occipital alpha does not track the label",
                 loc="left", fontsize=10, color=INK)
axs[1].plot(t, alpha_s, color=BLUE, lw=1); axs[1].set_ylabel("Occipital O1/O2\nalpha envelope (µV)"); axs[1].set_xlabel("Time (s)")
fig.tight_layout(); fig.savefig(f"{OUT}/figures/fig3_timeline.png"); plt.close(fig)

# ---- 4. occipital spectrum by state (Welch per segment >= 2 s)
Xf = bandpass(raw, 1, 40)
acc = {0: [], 1: []}
for s in np.unique(seg):
    idx = np.where(seg == s)[0]
    if len(idx) >= 2 * FS:
        f, p = signal.welch(Xf[idx][:, [ch.index("O1"), ch.index("O2")]], fs=FS, nperseg=2 * FS, axis=0)
        acc[y[idx[0]]].append(p.mean(axis=1))
m = (f >= 1) & (f <= 40)
psd_open, psd_closed = np.mean(acc[0], axis=0)[m], np.mean(acc[1], axis=0)[m]
data["psd"] = dict(f=f[m].round(2).tolist(), open=np.round(10 * np.log10(psd_open), 2).tolist(),
                   closed=np.round(10 * np.log10(psd_closed), 2).tolist())
am = (f[m] >= 8) & (f[m] < 13)
data["alpha_ratio_occipital"] = float(psd_closed[am].mean() / psd_open[am].mean())
fig, ax = plt.subplots(figsize=(6.5, 3.2))
ax.axvspan(8, 13, color="#191919", alpha=0.06, lw=0); ax.text(8.2, max(data["psd"]["open"]) - 1, "alpha band\n8-13 Hz", fontsize=8, color="#666")
ax.plot(f[m], data["psd"]["open"], color=GRAY, lw=2, label="Eyes open")
ax.plot(f[m], data["psd"]["closed"], color=BLUE, lw=2, label="Eyes closed")
ax.set_xlabel("Frequency (Hz)"); ax.set_ylabel("Power (dB)"); ax.legend(frameon=False, fontsize=8)
ax.set_title(f"No closed-eye alpha rise at O1/O2: closed/open alpha power = {data['alpha_ratio_occipital']:.2f}", loc="left", fontsize=10, color=INK)
fig.tight_layout(); fig.savefig(f"{OUT}/figures/fig4_occipital_spectrum.png"); plt.close(fig)

# ---- 5. autocorrelation decay
lags = np.unique(np.round(np.geomspace(1, 1280, 40)).astype(int))
Xc = (raw - raw.mean(0)) / raw.std(0)
ac = [float(np.mean([np.corrcoef(Xc[:-L, j], Xc[L:, j])[0, 1] for j in range(len(ch))])) for L in lags]
data["autocorr"] = dict(lag_s=(lags / FS).round(4).tolist(), r=np.round(ac, 3).tolist())
fig, ax = plt.subplots(figsize=(6, 3))
ax.semilogx(lags / FS, ac, color=BLUE, lw=2); ax.axhline(0.5, color="#666", ls=(0, (6, 4)), lw=1.2)
ax.set_xlabel("Gap between two samples (s, log scale)"); ax.set_ylabel("Correlation")
ax.set_title("Neighbouring samples are near-copies: r = 0.96 at 1/128 s", loc="left", fontsize=10, color=INK)
fig.tight_layout(); fig.savefig(f"{OUT}/figures/fig5_autocorrelation.png"); plt.close(fig)

# ---- 6. transition-locked frontal activity
hp = bandpass(raw, 0.5, 8)
front_abs = np.abs(hp[:, [ch.index(c) for c in ("AF3", "AF4", "F7", "F8")]]).mean(axis=1)
trans = np.where(np.diff(y) != 0)[0] + 1
W = 2 * FS
ep = np.stack([front_abs[i - W:i + W] for i in trans if i - W >= 0 and i + W <= N])
mean_ep = pd.Series(ep.mean(axis=0)).rolling(9, center=True, min_periods=1).mean().values
rng = np.random.default_rng(0)
base = float(np.mean([front_abs[p - W:p + W].mean() for p in rng.integers(W, N - W, 3000)]))
tt = np.arange(-W, W) / FS
data["transition"] = dict(t=np.round(tt[::4], 3).tolist(), amp=np.round(mean_ep[::4], 2).tolist(), baseline=round(base, 2),
                          n=int(len(ep)))
tim = pd.read_csv(f"{T}/transition_timing.csv")
data["transition_offsets"] = tim.peak_offset_s.round(3).tolist()
fig, ax = plt.subplots(figsize=(6, 3))
ax.plot(tt, mean_ep, color=BLUE, lw=2); ax.axhline(base, color="#666", ls=(0, (6, 4)), lw=1.2)
ax.text(-1.95, base + 0.8, f"random moments: {base:.1f} µV", fontsize=8, color="#666")
ax.axvline(0, color="#c2c2c2", lw=1); ax.set_xlabel("Time from labelled transition (s)"); ax.set_ylabel("Frontal |0.5-8 Hz| (µV)")
ax.set_title(f"Eye-movement bursts cluster just before the label changes (n={len(ep)})", loc="left", fontsize=10, color=INK)
fig.tight_layout(); fig.savefig(f"{OUT}/figures/fig6_transition_locked.png"); plt.close(fig)

# ---- 7. robustness summary
r = pd.read_csv(f"{T}/robustness_auc.csv")
data["robustness"] = r.round(3).to_dict("records")

# ---- misc facts used in the text
segtab = pd.DataFrame(dict(seg=seg, y=y)).groupby("seg").agg(state=("y", "first"), n=("y", "size"))
data["facts"] = dict(rows=int(N), seconds=N / FS, n_runs=int(len(segtab)),
                     blink_like=int(((segtab.state == 1) & (segtab.n / FS < 0.6)).sum()),
                     corrupt_rows=int(badrow.sum()), max_raw=float(raw0.max()), closed_share=float(y.mean()),
                     lag1=float(ac[0]))
json.dump(data, open(f"{OUT}/page_data.json", "w"), separators=(",", ":"))
print(json.dumps(data["facts"]), "alpha ratio", round(data["alpha_ratio_occipital"], 3), "baseline", base,
      "peak transition amp", mean_ep.max().round(2), "at", tt[np.argmax(mean_ep)])
print("json size", len(json.dumps(data, separators=(",", ":"))))
