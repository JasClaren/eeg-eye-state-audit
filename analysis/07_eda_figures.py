"""Step 7: descriptive EDA figures for the Data Description / EDA sections of the paper.

Usage: python analysis/07_eda_figures.py data/eeg-headset.csv [outputs]
Saves: figures/fig7_data_quality.png, fig8_label_structure.png, fig9_channel_distributions.png,
       fig10_channel_correlation.png, and tables/eda_channel_correlation.csv
"""
import os, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load, clean, segments, FS

OUT = sys.argv[2] if len(sys.argv) > 2 else "outputs"
os.makedirs(f"{OUT}/figures", exist_ok=True); os.makedirs(f"{OUT}/tables", exist_ok=True)
df_raw, ch = load(sys.argv[1])
df, glitch = clean(df_raw, ch)
y = df.eye_state.values
t = np.arange(len(y)) / FS

BLUE, GRAY, INK, MUTE, ORANGE = "#257de0", "#8a8580", "#191919", "#666666", "#f47230"
plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#c2c2c2", "axes.labelcolor": MUTE,
                     "xtick.color": MUTE, "ytick.color": MUTE, "axes.grid": True, "grid.color": "#e7e7e7",
                     "grid.linewidth": 0.8, "figure.dpi": 150})

# ---- fig 7: data quality - largest robust z-score across channels, per sample
x = df_raw[ch]
med = x.median(); mad = (x - med).abs().median() * 1.4826
z = ((x - med) / mad).abs()
zmax = z.max(axis=1).values
fig, ax = plt.subplots(figsize=(10, 3.4))
ax.semilogy(t, zmax, color=GRAY, lw=0.7)
ax.scatter(t[glitch.values], zmax[glitch.values], s=40, color=ORANGE, zorder=3, edgecolor="white", linewidth=1.5)
for ti, zi, v in zip(t[glitch.values], zmax[glitch.values], x[glitch].abs().max(axis=1).values):
    ax.annotate(f"{v:,.0f} µV", (ti, zi), xytext=(6, 4), textcoords="offset points", fontsize=8, color=INK)
ax.axhline(8, color=MUTE, ls=(0, (6, 4)), lw=1.2)
ax.text(t[-1], 8 * 1.15, "8 robust SD", ha="right", fontsize=8, color=MUTE)
ax.set_xlabel("Time (s)"); ax.set_ylabel("Largest |robust z| across\nthe 14 channels (log)")
ax.set_title(f"Data quality: {int(glitch.sum())} sensor glitches (all channels at once, orange) stand far above "
             f"{int((z > 8).any(axis=1).sum() - glitch.sum())} single-channel extremes (blinks, muscle), which are kept",
             loc="left", fontsize=10, color=INK)
fig.tight_layout(); fig.savefig(f"{OUT}/figures/fig7_data_quality.png"); plt.close(fig)

# ---- fig 8: label structure - class balance and the 24 runs
seg = segments(y)
runs = pd.DataFrame({"seg": seg, "y": y}).groupby("seg").agg(state=("y", "first"), n=("y", "size"))
runs["dur"] = runs.n / FS
fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.3), gridspec_kw={"width_ratios": [1, 3]})
cnt = [(y == 1).sum(), (y == 2).sum()]
a1.bar([0, 1], cnt, color=[GRAY, BLUE], width=0.55)
for i, c in enumerate(cnt):
    a1.text(i, c + 150, f"{c:,}\n({c / len(y):.1%})", ha="center", va="bottom", fontsize=8, color=INK)
a1.set_xticks([0, 1], ["Open (1)", "Closed (2)"]); a1.set_ylabel("Samples"); a1.set_ylim(0, max(cnt) * 1.3)
a1.grid(axis="x", visible=False); a1.set_title("Class balance", loc="left", fontsize=10, color=INK)
cols = [GRAY if s == 1 else BLUE for s in runs.state]
a2.bar(np.arange(len(runs)), runs.dur, color=cols, width=0.8)
a2.axhline(0.6, color=MUTE, ls=(0, (6, 4)), lw=1.2); a2.text(len(runs) - 0.5, 0.9, "0.6 s (blink length)", ha="right", fontsize=8, color=MUTE)
a2.set_xticks(np.arange(len(runs)), [str(i + 1) for i in range(len(runs))], fontsize=7)
a2.set_xlabel("Label run, in time order (grey = open, blue = closed)"); a2.set_ylabel("Duration (s)")
a2.grid(axis="x", visible=False)
a2.set_title(f"{len(runs)} contiguous runs from {runs.dur.min():.2f} to {runs.dur.max():.1f} s; "
             f"{int(((runs.state == 2) & (runs.dur < 0.6)).sum())} closed runs are blink-length", loc="left", fontsize=10, color=INK)
fig.tight_layout(); fig.savefig(f"{OUT}/figures/fig8_label_structure.png"); plt.close(fig)

# ---- fig 9: per-channel distributions by eye state (centred at channel median, glitches fixed)
cen = df[ch] - df[ch].median()
fig, ax = plt.subplots(figsize=(10, 3.8))
pos = np.arange(len(ch)) * 3
b1 = ax.boxplot([cen[c][y == 1] for c in ch], positions=pos - 0.55, widths=0.9, showfliers=False, patch_artist=True)
b2 = ax.boxplot([cen[c][y == 2] for c in ch], positions=pos + 0.55, widths=0.9, showfliers=False, patch_artist=True)
for b, colr in ((b1, GRAY), (b2, BLUE)):
    for k in ("boxes",):
        for p in b[k]:
            p.set_facecolor(colr); p.set_edgecolor(colr)
    for k in ("whiskers", "caps"):
        for p in b[k]:
            p.set_color(colr)
    for p in b["medians"]:
        p.set_color("white"); p.set_linewidth(1.5)
dval = [(cen[c][y == 2].mean() - cen[c][y == 1].mean()) / np.sqrt((cen[c][y == 2].var() + cen[c][y == 1].var()) / 2) for c in ch]
wtop = max(max(c.get_ydata()) for b in (b1, b2) for c in b["caps"])
wbot = min(min(c.get_ydata()) for b in (b1, b2) for c in b["caps"])
for p_, dv in zip(pos, dval):
    ax.text(p_, wtop + 6, f"d = {dv:+.2f}", ha="center", fontsize=7.5, color=MUTE)
ax.set_ylim(wbot - 6, wtop + 18)
ax.set_xticks(pos, ch); ax.set_ylabel("µV from channel median"); ax.grid(axis="x", visible=False)
ax.legend([b1["boxes"][0], b2["boxes"][0]], ["Eyes open", "Eyes closed"], frameon=False, fontsize=8,
          loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2)
ax.set_title(f"Per-sample values overlap heavily between states: |Cohen's d| <= {max(abs(v) for v in dval):.2f} on every channel",
             loc="left", fontsize=10, color=INK)
fig.tight_layout(); fig.savefig(f"{OUT}/figures/fig9_channel_distributions.png"); plt.close(fig)

# ---- fig 10: channel correlation heatmap (raw levels, glitches fixed)
corr = df[ch].corr()
corr.round(4).to_csv(f"{OUT}/tables/eda_channel_correlation.csv", index_label="channel")
ramp = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
cmap = LinearSegmentedColormap.from_list("blue", ramp)
fig, ax = plt.subplots(figsize=(6.6, 5.6))
im = ax.imshow(corr.values, cmap=cmap, vmin=0, vmax=1)
ax.set_xticks(range(len(ch)), ch, rotation=90); ax.set_yticks(range(len(ch)), ch); ax.grid(False)
for i in range(len(ch)):
    for j in range(len(ch)):
        v = corr.values[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5, color="white" if v > 0.55 else INK)
cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.outline.set_visible(False); cb.set_label("Pearson r", color=MUTE)
iu = np.triu_indices(len(ch), 1)
ax.set_title(f"Channel correlation: all positive ({corr.values[iu].min():.2f} to {corr.values[iu].max():.2f}),\n"
             "strongest between neighbouring electrodes", loc="left", fontsize=10, color=INK)
fig.tight_layout(); fig.savefig(f"{OUT}/figures/fig10_channel_correlation.png"); plt.close(fig)
print("saved fig7-fig10 to", f"{OUT}/figures")
