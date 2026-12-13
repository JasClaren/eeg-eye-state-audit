"""Fill the report template with numbers computed from the analysis outputs (no hand-copied figures)."""
import sys, json, re, html, datetime
import numpy as np
import pandas as pd
from scipy import signal

ROOT = sys.argv[1]
sys.path.insert(0, f"{ROOT}/analysis")
from common import load, clean, bandpass, segments, FS

T = f"{ROOT}/outputs/tables"
data = json.load(open(f"{ROOT}/outputs/page_data.json"))
v = pd.read_csv(f"{T}/validation_results.csv")
mis = pd.read_csv(f"{T}/misalignment_test.csv")
rob = pd.read_csv(f"{T}/robustness_auc.csv")
tim = pd.read_csv(f"{T}/transition_timing.csv")
audits = {k: json.load(open(p)) for k, p in [
    ("eeg", f"{ROOT}/outputs/honestsplit_report_eeg.json"),
    ("real", f"{ROOT}/honestsplit/demo/report_real_signal.json"),
    ("iid", f"{ROOT}/honestsplit/demo/report_iid_rows.json")]}

pc = lambda x: f"{x * 100:.1f}%"
def rng_pct(a, b):
    lo, hi = sorted([a, b]); return f"{lo * 100:.0f} to {hi * 100:.0f}%"

raw = v[v.features == "raw 14-ch sample"]
eeg_models = ["kNN (k=1)", "kNN (k=5)", "Random forest", "Logistic regression"]
blk = raw[(raw.scheme == "blocked") & (raw.gap_s == 1.0) & raw.model.isin(eeg_models)].acc
fwd = raw[(raw.scheme == "forward") & raw.model.isin(eeg_models)].acc
getacc = lambda m, s, g: float(raw[(raw.model == m) & (raw.scheme == s) & (raw.gap_s == g)].acc.iloc[0])
f = data["facts"]

# values recomputed from the signal (same method as 02_spectra.py / 03_drift_and_lag.py)
df, ch = load(f"{ROOT}/data/eeg-headset.csv"); df, _ = clean(df, ch)
y = (df.eye_state.values == 2).astype(int); seg = segments(y); X = bandpass(df[ch].values, 1, 40)
ps = {0: [], 1: []}
for s in np.unique(seg):
    idx = np.where(seg == s)[0]
    if len(idx) >= 2 * FS:
        fr, p = signal.welch(X[idx], fs=FS, nperseg=2 * FS, axis=0); ps[y[idx[0]]].append(p)
m = (fr >= 8) & (fr < 13)
alpha_ratio_ch = np.mean(ps[1], axis=0)[m].mean(0) / np.mean(ps[0], axis=0)[m].mean(0)
cen = df[ch].values - np.median(df[ch].values, axis=0)
slow = signal.filtfilt(*signal.butter(2, 0.5, btype="low", fs=FS), cen, axis=0)
front = slow[:, [ch.index(c) for c in ("AF3", "AF4", "F7", "F8")]].mean(axis=1)
lab = y.astype(float)
lags = np.arange(-3 * FS, 3 * FS + 1, 8)
rs = np.array([np.corrcoef(front[:len(front) - L], lab[L:])[0, 1] if L >= 0 else np.corrcoef(front[-L:], lab[:len(lab) + L])[0, 1] for L in lags])
ib = int(np.argmax(np.abs(rs)))

A = data["autocorr"]; lag_s = np.array(A["lag_s"]); r = np.array(A["r"])
ac_at = lambda s: float(np.interp(np.log10(s), np.log10(lag_s), r))
tr = data["transition"]; amp = np.array(tr["amp"]); tt = np.array(tr["t"])

best = rob.loc[rob.auc_blocked.idxmax()]
model_name = {"RF": "random forest", "LogReg": "logistic regression"}[best.model]

def arow(name, a, meaning):
    sc = a["scores"]; best_r = max(sc["random"].values())
    return (f"<tr><td>{html.escape(name)}</td><td class='num'>{pc(best_r)}</td><td class='num'>{pc(a['honest_best'])}</td>"
            f"<td><span class='grade g-{a['grade']}'>{a['grade']}</span></td><td>{html.escape(meaning)}</td></tr>")
audit_rows = "".join([
    arow("This EEG file", audits["eeg"], "The reported score is an illusion: honest splits find no signal"),
    arow("Synthetic: real signal plus drift", audits["real"],
         f"Real signal, overstated by {(max(audits['real']['scores']['random'].values()) - audits['real']['honest_best']) * 100:.0f} points"),
    arow("Synthetic: independent rows", audits["iid"], "Shuffling is harmless here; the score can be trusted"),
])

vals = dict(
    secs=f"{f['seconds']:.0f}", rows=f"{f['rows']:,}",
    canary_rand=pc(float(v[(v.features == "timestamp only (canary)") & (v.scheme == "random")].acc.iloc[0])),
    pub_range="92 to 93%", knn1_rand=pc(getacc("kNN (k=1)", "random", 0.0)), knn1_blk=pc(getacc("kNN (k=1)", "blocked", 1.0)),
    rf_rand=pc(getacc("Random forest", "random", 0.0)), majority=pc(data["majority"]),
    mis_rand_range=rng_pct(mis[mis.label_shift_s > 0].random_cv_acc.min(), mis[mis.label_shift_s > 0].random_cv_acc.max()),
    mis_shift_range=f"{mis.label_shift_s[mis.label_shift_s > 0].min():g} to {mis.label_shift_s.max():g} s",
    alpha_ratio=f"{data['alpha_ratio_occipital']:.2f}", alpha_min=f"{alpha_ratio_ch.min():.2f}", alpha_max=f"{alpha_ratio_ch.max():.2f}",
    open_pct=pc(1 - f["closed_share"]), closed_pct=pc(f["closed_share"]), runs=str(f["n_runs"]), blink_runs=str(f["blink_like"]),
    glitch_rows=str(f["corrupt_rows"]), max_raw=f"{f['max_raw']:,.0f}", local_extreme=str(audits["eeg"]["integrity"]["local_extreme_rows"]),
    lag1=f"{f['lag1']:.2f}", ac_1s=f"{ac_at(1.0):.2f}", ac_5s=f"{ac_at(5.0):.2f}",
    blk_range=rng_pct(blk.min(), blk.max()), fwd_range=rng_pct(fwd.min(), fwd.max()),
    trans_peak=f"{amp.max():.0f}", trans_ratio=f"{amp.max() / tr['baseline']:.1f}", trans_peak_t=f"{abs(tt[amp.argmax()]):.2f}",
    trans_epochs=str(tr["n"]), before_n=str(int((tim.peak_offset_s < 0).sum())), trans_n=str(len(tim)),
    front_r0=f"{rs[lags == 0][0]:.2f}", front_rlag=f"{rs[ib]:.2f}", front_lag=f"{lags[ib] / FS:.1f}",
    rob_rand_range=f"{rob.auc_random.min():.2f} to {rob.auc_random.max():.2f}", rob_blk_median=f"{rob.auc_blocked.median():.2f}",
    rob_blk_best=f"{best.auc_blocked:.2f}", rob_blk_best_cfg=f"{model_name} on {best.window_s:g}-second windows with {best.folds} folds",
    audit_rows=audit_rows, audit_secs=f"{audits['eeg']['runtime_s']:.0f}", run_date=datetime.date.today().strftime("%d %B %Y"),
)
tpl = open(f"{ROOT}/report_src/template.html", encoding="utf-8").read()
missing = set(re.findall(r"\{\{(\w+)\}\}", tpl)) - set(vals)
assert not missing, missing
out = re.sub(r"\{\{(\w+)\}\}", lambda mm: vals[mm.group(1)], tpl)
out = out.replace("/*DATA*/null", json.dumps(data, separators=(",", ":")))
import os; os.makedirs(f"{ROOT}/outputs/report", exist_ok=True)
open(f"{ROOT}/outputs/report/index.html", "w", encoding="utf-8").write(out)
for k, val in vals.items():
    if k != "audit_rows":
        print(f"{k:18s} {val}")
print("front lag peak (label later than signal, s):", lags[ib] / FS)
