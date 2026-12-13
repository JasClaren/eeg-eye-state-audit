#!/usr/bin/env python
"""
HonestSplit - a validation audit for time-ordered sensor / biosignal datasets (prototype v0.1).

It answers one question before anyone trusts a reported accuracy:
    "Does this validation scheme measure the signal, or just the clock?"

Checks
  1. Data integrity     - missing values, duplicates, corrupt samples (robust z), flat channels
  2. Temporal structure - autocorrelation decay, number/length of label runs
  3. Timestamp canary   - a model that sees ONLY the sample index; if it scores high under
                          your split, the split leaks
  4. Misalignment test  - labels shifted by half the recording (EEG-label link destroyed);
                          if accuracy stays high, the split is not measuring the signal
  5. Honest re-score    - random K-fold vs blocked K-fold with a purge gap vs forward chaining
                          (and GroupKFold if a subject/session column is given)
  6. Verdict            - grade A-F with plain-language reasons; exit code 2 on a leak (CI gate)

Usage
  python honestsplit.py DATA.csv --label eye_state --fs 128 [--group subject] [--features a,b,c]
                        [--folds 10] [--gap 1.0] [--out report] [--max-rows 20000]
Outputs report.md, report.html, report.json next to --out.
Requires: numpy, pandas, scikit-learn.
"""
import argparse, json, html, sys, time
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score

# ---------------------------------------------------------------- splitting schemes

def split_random(n, k, seed=0, **_):
    yield from KFold(k, shuffle=True, random_state=seed).split(np.arange(n))


def split_blocked(n, k, gap=0, **_):
    edges = np.linspace(0, n, k + 1).astype(int)
    for i in range(k):
        te = np.arange(edges[i], edges[i + 1])
        tr = np.r_[0:max(0, edges[i] - gap), min(n, edges[i + 1] + gap):n]
        yield tr, te


def split_forward(n, k, gap=0, **_):
    edges = np.linspace(0, n, k + 1).astype(int)
    for i in range(max(1, k // 3), k):
        yield np.arange(0, max(0, edges[i] - gap)), np.arange(edges[i], edges[i + 1])


def split_group(n, k, groups=None, **_):
    yield from GroupKFold(min(k, len(np.unique(groups)))).split(np.arange(n), groups=groups)


SCHEMES = {"random": split_random, "blocked": split_blocked, "forward": split_forward, "group": split_group}


def score(X, y, model_fn, scheme, k, gap=0, groups=None):
    pred = np.full(len(y), -1)
    for tr, te in SCHEMES[scheme](len(y), k, gap=gap, groups=groups):
        if len(np.unique(y[tr])) < 2:
            pred[te] = y[tr][0]
            continue
        m = model_fn(); m.fit(X[tr], y[tr]); pred[te] = m.predict(X[te])
    mask = pred >= 0
    return float(balanced_accuracy_score(y[mask], pred[mask]))


MODELS = {
    "1-nearest-neighbour": lambda: make_pipeline(StandardScaler(), KNeighborsClassifier(1)),
    "random forest": lambda: RandomForestClassifier(150, n_jobs=-1, random_state=0, min_samples_leaf=2),
}

# ---------------------------------------------------------------- checks

def check_integrity(df, feats, z_thr=8.0):
    """Glitch rows: most channels extreme at the same instant (sensor/transmission fault) -> interpolated.
    Local extremes: one or a few channels extreme (blinks, muscle) -> reported, kept."""
    x = df[feats]
    med = x.median(); mad = (x - med).abs().median() * 1.4826
    z = ((x - med) / mad.replace(0, np.nan)).abs()
    ext = z > z_thr
    glitch = (ext.mean(axis=1) >= 0.5) if len(feats) > 1 else ext.iloc[:, 0]
    local = ext.any(axis=1) & ~glitch
    flat = [c for c in feats if x[c].nunique() <= 1]
    return dict(rows=len(df), missing=int(x.isna().sum().sum()), duplicate_rows=int(df.duplicated().sum()),
                corrupt_rows=int(glitch.sum()), corrupt_at_rows=[int(i) for i in np.where(glitch)[0][:20]],
                local_extreme_rows=int(local.sum()),
                local_extreme_by_channel={c: int(v) for c, v in ext[local].sum().items() if v},
                worst_abs_z=float(np.nanmax(z.values)), flat_channels=flat), glitch.values


def check_structure(X, y, fs):
    Xc = (X - X.mean(0)) / (X.std(0) + 1e-12)
    def acf(lag):
        return float(np.mean([np.corrcoef(Xc[:-lag, j], Xc[lag:, j])[0, 1] for j in range(X.shape[1])]))
    lags = sorted(set([1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024]) & set(range(1, len(y) // 4)))
    ac = {int(l): acf(l) for l in lags}
    half = next((l for l in lags if ac[l] < 0.5), None)
    runs = (pd.Series(y) != pd.Series(y).shift()).cumsum()
    rl = pd.Series(y).groupby(runs).size() / fs
    return dict(lag1_autocorr=ac[1], autocorr=ac, decorrelation_s=(half / fs if half else None),
                label_runs=int(runs.max()), median_run_s=float(rl.median()), min_run_s=float(rl.min()),
                max_run_s=float(rl.max()), duration_s=len(y) / fs)


def grade(res):
    """Three separate questions, then one letter.
    1. Is random K-fold structurally unsafe here?  (timestamp canary, misalignment test)
    2. How much would random K-fold inflate the score?  (best random - best honest)
    3. Is there a generalisable signal at all?  (best honest vs chance)"""
    reasons = []
    rnd, hon, can = res["scores"]["random"], res["honest_best"], res["canary_random"]
    chance, best_rnd = 0.5, max(rnd.values())
    inflation = best_rnd - hon
    unsafe = can - chance > 0.2 or res["misaligned_random"] - chance > 0.2
    if can - chance > 0.2:
        reasons.append(f"A model that sees only the timestamp reaches {can:.1%} balanced accuracy under random K-fold: "
                       "random K-fold on this data rewards remembering *when* a sample was recorded.")
    if res["misaligned_random"] - chance > 0.2:
        reasons.append(f"With labels deliberately shifted out of sync with the signal, random K-fold still reports "
                       f"{res['misaligned_random']:.1%}, so a random-K-fold score here is not evidence of a signal-label link.")
    if inflation > 0.05:
        reasons.append(f"The best random-K-fold score ({best_rnd:.1%}) drops to {hon:.1%} under honest splits "
                       f"(random K-fold overstates by {inflation*100:.0f} points).")
    else:
        reasons.append(f"Honest splits ({hon:.1%}) agree with random K-fold ({best_rnd:.1%}) within 5 points.")
    if hon < 0.6:
        reasons.append(f"Under honest splits the best model reaches {hon:.1%} (chance is 50%): "
                       "no generalisable signal was found with these features.")
    elif hon < 0.75:
        reasons.append(f"Under honest splits the best model reaches {hon:.1%}: a weak signal.")
    else:
        reasons.append(f"Under honest splits the best model reaches {hon:.1%}: the signal generalises across time.")
    if res["integrity"]["corrupt_rows"]:
        reasons.append(f"{res['integrity']['corrupt_rows']} rows are sensor glitches (most channels extreme at once, worst |z| = "
                       f"{res['integrity']['worst_abs_z']:,.0f}); they were interpolated before modelling.")
    if res["structure"]["label_runs"] < 30:
        reasons.append(f"Only {res['structure']['label_runs']} contiguous label runs: the effective number of "
                       "independent examples is tiny, whatever the row count says.")
    if hon < 0.6 and best_rnd >= 0.75:
        letter = "F"   # the reported number is an illusion
    elif inflation > 0.15:
        letter = "D"   # real signal, badly overstated
    elif hon < 0.75:
        letter = "C"   # weak or no signal, at least not overstated
    elif inflation > 0.05:
        letter = "B"
    else:
        letter = "A"
    if unsafe and letter in "AB":
        reasons.append("Random K-fold happened to agree here, but it is structurally unsafe on this data: "
                       "keep reporting the blocked score.")
    leak = inflation > 0.15
    return letter, leak, reasons

# ---------------------------------------------------------------- report

def to_markdown(r):
    s = r["structure"]; i = r["integrity"]
    lines = [f"# HonestSplit audit: `{r['file']}`", "",
             f"**Grade {r['grade']}**: {'LEAK DETECTED: do not trust random-split scores' if r['leak'] else 'no leak detected by these checks'}", "",
             "## Why", *[f"- {x}" for x in r["reasons"]], "",
             "## Scores (balanced accuracy; chance = 50%)", "",
             "| Model | Random K-fold | Blocked + purge gap | Forward chaining" + (" | Group K-fold" if "group" in r["scores"] else "") + " |",
             "|---|---|---|---" + ("|---" if "group" in r["scores"] else "") + "|"]
    for m in r["scores"]["random"]:
        row = f"| {m} | {r['scores']['random'][m]:.1%} | {r['scores']['blocked'][m]:.1%} | {r['scores']['forward'][m]:.1%}"
        if "group" in r["scores"]:
            row += f" | {r['scores']['group'][m]:.1%}"
        lines.append(row + " |")
    lines += [f"| *timestamp-only canary* | {r['canary_random']:.1%} | {r['canary_blocked']:.1%} | n/a" + (" | n/a" if "group" in r["scores"] else "") + " |",
              f"| *1-NN with misaligned labels* | {r['misaligned_random']:.1%} | {r['misaligned_blocked']:.1%} | n/a" + (" | n/a" if "group" in r["scores"] else "") + " |", "",
              "## Data", f"- {i['rows']:,} rows, {len(r['features'])} features, {s['duration_s']:.1f} s at {r['fs']} Hz",
              f"- Missing values: {i['missing']}; duplicate rows: {i['duplicate_rows']}; flat channels: {', '.join(i['flat_channels']) or 'none'}",
              f"- Glitch rows (most channels extreme at once, interpolated): {i['corrupt_rows']}"
              + (f" at row {', '.join(map(str, i['corrupt_at_rows']))}" if i['corrupt_rows'] else ""),
              f"- Local extremes kept as physiology (blinks, muscle): {i['local_extreme_rows']} rows"
              + (f" ({', '.join(f'{k}: {v}' for k, v in i['local_extreme_by_channel'].items())})" if i['local_extreme_rows'] else ""),
              f"- Lag-1 autocorrelation: {s['lag1_autocorr']:.3f}; signal decorrelates (mean r < 0.5) after ~{s['decorrelation_s']} s",
              f"- Label runs: {s['label_runs']} (median {s['median_run_s']:.2f} s, shortest {s['min_run_s']:.2f} s, longest {s['max_run_s']:.2f} s)", "",
              "## What to do", "- Report blocked (purged) or group-wise cross-validation as the headline number, never random K-fold on time-ordered samples.",
              f"- Use a purge gap at least as long as the decorrelation time (~{s['decorrelation_s']} s here) between train and test.",
              "- Collect more independent sessions/subjects; evaluate on people the model has never seen.",
              "- Re-run this audit in CI: exit code 2 means a leak was detected.", "",
              f"_HonestSplit prototype v0.1, run {r['run_at']} in {r['runtime_s']:.0f} s._"]
    return "\n".join(lines)


def to_html(md_text):
    body = []
    for ln in md_text.splitlines():
        e = html.escape(ln)
        e = e.replace("**", "\u0000")
        parts = e.split("\u0000"); e = "".join(f"<b>{p}</b>" if k % 2 else p for k, p in enumerate(parts))
        e = "".join(f"<code>{p}</code>" if k % 2 else p for k, p in enumerate(e.split("`")))
        if ln.startswith("# "): body.append(f"<h1>{e[2:]}</h1>")
        elif ln.startswith("## "): body.append(f"<h2>{e[3:]}</h2>")
        elif ln.startswith("- "): body.append(f"<li>{e[2:]}</li>")
        elif ln.startswith("|---"): continue
        elif ln.startswith("|"):
            cells = [c.strip() for c in ln.strip("|").split("|")]
            body.append("<tr>" + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
        elif ln.strip(): body.append(f"<p>{e}</p>")
    out, intable, inlist = [], False, False
    for b in body:
        if b.startswith("<tr>") and not intable: out.append("<table>"); intable = True
        if not b.startswith("<tr>") and intable: out.append("</table>"); intable = False
        if b.startswith("<li>") and not inlist: out.append("<ul>"); inlist = True
        if not b.startswith("<li>") and inlist: out.append("</ul>"); inlist = False
        out.append(b)
    if intable: out.append("</table>")
    if inlist: out.append("</ul>")
    css = ("body{font:16px/1.55 system-ui,sans-serif;max-width:860px;margin:2rem auto;padding:0 1rem;color:#191919}"
           "table{border-collapse:collapse;margin:1rem 0}td{border-bottom:1px solid #ddd;padding:6px 12px}"
           "tr:first-child td{font-weight:600}h1{font-size:28px}h2{margin-top:2rem}")
    return f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>HonestSplit audit</title><style>{css}</style></head><body>{''.join(out)}</body></html>"

# ---------------------------------------------------------------- main

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv"); ap.add_argument("--label", required=True); ap.add_argument("--fs", type=float, default=1.0,
                    help="sampling rate in Hz (rows per second); 1 if rows are not evenly sampled")
    ap.add_argument("--features", help="comma-separated feature columns (default: all numeric except label/group)")
    ap.add_argument("--group", help="subject/session column for group-wise validation")
    ap.add_argument("--folds", type=int, default=10); ap.add_argument("--gap", type=float, default=1.0, help="purge gap in seconds")
    ap.add_argument("--out", default="honestsplit_report"); ap.add_argument("--max-rows", type=int, default=20000)
    a = ap.parse_args(argv)
    t0 = time.time()
    df = pd.read_csv(a.csv)
    if len(df) > a.max_rows:  # keep time order; subsample evenly
        step = int(np.ceil(len(df) / a.max_rows)); df = df.iloc[::step].reset_index(drop=True); a.fs /= step
    feats = a.features.split(",") if a.features else [c for c in df.select_dtypes("number").columns if c not in (a.label, a.group)]
    y = pd.factorize(df[a.label])[0]
    if len(np.unique(y)) != 2:
        sys.exit("prototype supports binary labels only")
    integ, bad = check_integrity(df, feats)
    X = df[feats].mask(np.repeat(bad[:, None], len(feats), 1)).interpolate(limit_direction="both").values
    struct = check_structure(X, y, a.fs)
    gap = int(round(a.gap * a.fs)); k = a.folds
    groups = df[a.group].values if a.group else None
    schemes = ["random", "blocked", "forward"] + (["group"] if a.group else [])
    scores = {s: {m: score(X, y, fn, s, k, gap, groups) for m, fn in MODELS.items()} for s in schemes}
    tcol = np.arange(len(y)).reshape(-1, 1).astype(float)
    canary = lambda: KNeighborsClassifier(5)
    y_shift = np.roll(y, len(y) // 2)
    res = dict(file=a.csv, fs=a.fs, features=feats, integrity=integ, structure=struct, scores=scores,
               canary_random=score(tcol, y, canary, "random", k), canary_blocked=score(tcol, y, canary, "blocked", k, gap),
               misaligned_random=score(X, y_shift, MODELS["1-nearest-neighbour"], "random", k),
               misaligned_blocked=score(X, y_shift, MODELS["1-nearest-neighbour"], "blocked", k, gap),
               honest_best=max(v for s in schemes if s != "random" for v in scores[s].values()))
    res["grade"], res["leak"], res["reasons"] = grade(res)
    res["run_at"] = time.strftime("%Y-%m-%d %H:%M"); res["runtime_s"] = time.time() - t0
    md = to_markdown(res)
    open(a.out + ".md", "w", encoding="utf-8").write(md)
    open(a.out + ".html", "w", encoding="utf-8").write(to_html(md))
    open(a.out + ".json", "w", encoding="utf-8").write(json.dumps(res, indent=2, default=float))
    print(md)
    return 2 if res["leak"] else 0


if __name__ == "__main__":
    sys.exit(main())
