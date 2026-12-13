# EEG Eye-State Detection and Validation Leakage — Capita Selecta of Data Science Final Project

Author :
1. Jason Clarence Young
2. Bunga Berliant Aulia Juhri
3. Muhammad Addien Zidane Azizi

Course: *Capita Selecta of Data Science*, Department of Mathematics, ITS, 2026.
Dataset: [UCI — EEG Eye State](https://archive.ics.uci.edu/dataset/264/eeg+eye+state) (one continuous Emotiv EEG session, 14 channels, 14,980 samples at 128 Hz = 117 s, eyes open/closed labelled from video). CC BY 4.0.
Full report with interactive charts: [`outputs/report/index.html`](outputs/report/index.html) (download it and open it in a browser).

## Summary

The EEG Eye State file is a common benchmark. Recent papers report 92–93% accuracy on it, and our nearest-neighbour replica reaches 97.3%. We show that those scores come from **temporal leakage**. Shuffled K-fold puts near-identical neighbouring samples into both the training and the test set.

- **Chance under honest splits:** when the recording is split by time, every model falls to chance.
- **The timestamp beats the EEG:** a model that sees only the timestamp scores **99.8%** under the shuffled split.
- **No eyes-closed signal:** the physiological marker of closed eyes (occipital alpha) is absent from this recording.

From this we propose **HonestSplit**, a validation audit tool and service for sensor and biosignal machine learning. A working prototype is included.

## Project structure

```
eeg-eye-state-audit/
├── data/
│   └── eeg-headset.csv           # UCI EEG Eye State (label 1 = open, 2 = closed; column P = electrode P7)
├── analysis/
│   ├── common.py                 # loading, sensor-glitch cleaning, filters, frequency bands
│   ├── 01_profile.py             # structure, data quality, label runs, autocorrelation
│   ├── 02_spectra.py             # band power by eye state, alpha effect sizes, frontal blink check
│   ├── 03_drift_and_lag.py       # slow drift, label-lag scan, transition-locked averages
│   ├── 04_validation.py          # shuffled vs time-blocked vs forward CV, timestamp canary, window features
│   ├── 05_robustness.py          # label-misalignment test, 24 honest configurations, transition timing
│   └── 06_export_figures.py      # six PNG figures + chart data for the report page
├── honestsplit/
│   ├── honestsplit.py            # proposed tool: validation audit CLI (grade A–F, CI exit code)
│   ├── make_demo_data.py         # synthetic control datasets (real signal + drift, independent rows)
│   ├── demo/                     # audit reports for the two control datasets
│   └── README.md                 # tool documentation
├── outputs/
│   ├── tables/                   # every result table saved as CSV
│   ├── figures/                  # every figure saved as PNG
│   ├── report/index.html         # full report with interactive charts
│   └── honestsplit_report_eeg.*  # HonestSplit audit of the EEG file (md / html / json)
├── report_src/                   # report template + build script (fills every number from the results)
├── requirements.txt
└── README.md
```

## How to run (Windows, PowerShell)

Requirements: Python 3.10 or newer (developed on 3.13).

```powershell
cd "D:\Download\CapSelect"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Then run the analysis in order (each script reads the outputs of the earlier ones):

```powershell
python analysis/01_profile.py data/eeg-headset.csv
python analysis/02_spectra.py data/eeg-headset.csv analysis
python analysis/03_drift_and_lag.py data/eeg-headset.csv analysis
python analysis/04_validation.py data/eeg-headset.csv analysis outputs/tables
python analysis/05_robustness.py data/eeg-headset.csv analysis outputs/tables
python analysis/06_export_figures.py data/eeg-headset.csv analysis outputs
```

Run the HonestSplit audits and rebuild the report:

```powershell
python honestsplit/make_demo_data.py honestsplit/demo
python honestsplit/honestsplit.py data/eeg-headset.csv --label eye_state --fs 128 --out outputs/honestsplit_report_eeg
python honestsplit/honestsplit.py honestsplit/demo/real_signal.csv --label state --fs 128 --out honestsplit/demo/report_real_signal
python honestsplit/honestsplit.py honestsplit/demo/iid_rows.csv --label label --fs 1 --out honestsplit/demo/report_iid_rows
python report_src/build_report.py .
```

Approximate runtimes: scripts 01–03 and 06 take under a minute each, 04 and 05 a few minutes each, and each HonestSplit audit under a minute. The synthetic demo CSVs are not stored in the repository: `make_demo_data.py` regenerates them identically from a fixed seed.

If PowerShell blocks `Activate.ps1`, run this once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

## Evaluation protocol

- **Folds:** 10 throughout, with accuracy pooled over all test folds.
- **Shuffled 10-fold:** samples assigned to folds at random (seed 0). This is the usual protocol in published work on this file.
- **Time-blocked 10-fold:** each fold is one contiguous tenth of the recording, and a **1-second purge gap** (128 samples) is removed from the training data on each side of the test block.
- **Forward chaining:** train on everything before each of the last 7 blocks and test on that block, with a 1 s gap.
- **Timestamp canary:** kNN (k = 5) trained on the sample index alone, with no EEG.
- **Label-misalignment test:** labels circularly shifted 5, 15, 30 and 58.5 s relative to the EEG, which destroys any real signal-label link.
- **Cleaning:** only the **4 sensor-glitch rows** were interpolated. These are rows where at least half the channels exceed 8 robust SD at the same instant, with values up to 715,897 µV. The other 177 single-channel extremes (blinks, muscle bursts) are physiology and were kept.
- **Window models:** 0.5–4 s windows with a 0.25 s hop. Features are the log band power per channel (delta, theta, alpha, beta) plus the drift-corrected slow level, and the score is ROC-AUC.

## Main results: same models, different validation (raw 14-channel samples)

| Model | Shuffled 10-fold | Time-blocked (1 s gap) | Forward chaining |
|---|---|---|---|
| kNN (k=1) | **0.973** | 0.477 | 0.465 |
| kNN (k=5) | 0.963 | 0.476 | 0.470 |
| Random forest | 0.935 | 0.487 | 0.486 |
| Logistic regression | 0.640 | 0.364 | 0.408 |
| **Timestamp only (no EEG)** | **0.998** | 0.526 | 0.517 |
| Always guess "open" | 0.551 | 0.551 | 0.530 |

## Label-misalignment test (kNN k=1)

| Labels | Shuffled 10-fold | Time-blocked (1 s gap) |
|---|---|---|
| In sync (real labels) | 0.974 | 0.477 |
| Shifted 5 s | 0.964 | 0.481 |
| Shifted 15 s | 0.960 | 0.534 |
| Shifted 30 s | 0.961 | 0.553 |
| Shifted 58.5 s | 0.969 | 0.534 |

A shuffled score that survives scrambled labels is not evidence of an EEG signal.

## Window-feature models (1 s windows, accuracy)

| Features | Model | Shuffled | Time-blocked | Forward |
|---|---|---|---|---|
| All 70 (band power + slow level) | Gradient boosting | 0.901 | 0.480 | 0.558 |
| All 70 (band power + slow level) | Random forest | 0.858 | 0.512 | 0.571 |
| All 70 (band power + slow level) | Logistic regression | 0.727 | 0.471 | 0.475 |
| Band power only | Gradient boosting | 0.669 | 0.492 | 0.497 |
| Alpha power only | Logistic regression | 0.602 | 0.389 | 0.417 |

Across all 24 drift-corrected configurations (0.5–4 s windows, 5/10/20 folds, random forest and logistic regression), shuffled AUC ranges from 0.76 to 0.99. Time-blocked AUC has a median of **0.49**, and the best is **0.72** (logistic regression, 4 s windows, 20 folds). Full grid: `outputs/tables/robustness_auc.csv`.

## What the signal contains

| Check | Result |
|---|---|
| Lag-1 autocorrelation (mean over channels) | 0.97; still 0.37 at 1 s |
| Label structure | 24 contiguous runs (0.16–18.8 s); 5 closed runs under 0.6 s are blinks |
| Occipital alpha power, closed / open (O1/O2) | **0.95** (all 14 channels: 0.93–1.11); the Berger effect predicts a clear rise |
| Occipital alpha envelope vs label, any lag within ±3 s | \|r\| ≤ 0.18 |
| Frontal activity (AF3, AF4, F7, F8) around transitions | 3.3× the level at random moments, peaking 0.12 s **before** the label changes |
| Frontal burst before the labelled change | 18 of 23 transitions |
| Slow frontal level vs label | r = 0.11 in sync; r = 0.30 with the label moved 0.9 s earlier |

The headset registers eye **movements** at transitions, not a sustained eyes-closed state. The hand-made labels appear to trail the movement slightly.

## Proposed tool: HonestSplit

**HonestSplit** is a validation audit for time-ordered sensor data. Point it at a CSV with a label column and a sampling rate, and it answers one question: does the reported score measure the signal, or the clock?

1. **Integrity scan**: separates sensor glitches (interpolated) from physiological extremes (kept); flags missing values and flat channels.
2. **Temporal structure**: decorrelation time, and the number and length of label runs.
3. **Timestamp canary**: a model that sees only the sample index. A high score under a split means that split leaks.
4. **Misalignment test**: labels shifted half the recording out of sync. If the score survives, it is not evidence of a signal.
5. **Honest re-score**: shuffled vs time-blocked (with a purge gap) vs forward chaining, plus group-wise CV when a subject column is given (`--group`).
6. **Verdict**: grades A–F, where **F** means the score is an illusion, **D** a real signal overstated by more than 15 points, **C** weak or no signal, and **A/B** agreement between honest and shuffled scores. Exit code 2 fails a CI pipeline.

## HonestSplit results (balanced accuracy, chance = 0.50)

| Dataset | Best shuffled | Best honest | Canary (shuffled) | **Grade** | Exit code |
|---|---|---|---|---|---|
| EEG Eye State (this project) | 0.973 | 0.506 | 0.998 | **F** | 2 |
| Synthetic: real signal + drift | 0.964 | 0.783 | 0.999 | **D** | 2 |
| Synthetic: independent rows | 0.755 | 0.755 | 0.496 | **A** | 0 |

The tool tells the three cases apart. It fails the illusion, flags the overstated real signal, and passes data where shuffling is harmless.

## Intended users and offer

| User | Problem today | What HonestSplit gives them |
|---|---|---|
| Wearable and neurotech product teams | Models pass internal tests and fail on new users | The failure caught before launch; a defensible protocol for investors and regulators |
| Researchers and students | Leakage found late by reviewers or examiners, or never | A one-command check and a report to attach to a thesis or paper |
| Reviewers, supervisors, editors | No time to rerun every pipeline | A standard report to request with each submission |
| Investors and acquirers | No way to verify "97% accuracy" in a pitch | Independent evidence of performance on unseen data |
| Dataset hosts and educators | Benchmarks like this one keep producing inflated results | Warning labels, and this dataset as a teaching case |

Planned offer: a free open-source CLI, a team subscription (CI integration, audit history, signed reports), a paid expert audit service, and free validation-warning cards for public datasets. Prices are assumptions still to be tested with users.

## Limitations

- **Narrow data:** one person, one 117 s session and one consumer headset. The findings describe this recording, not EEG in general: eye closure is readily detected in good multi-subject EEG.
- **Pessimistic splits:** time-blocked splits underestimate on short, drifting recordings, so the honest performance of this file likely lies between chance and AUC 0.72.
- **Features not exhaustive:** a frontal eye-movement *event* detector was not built and might track eye state better than per-sample classifiers.
- **Tool scope:** HonestSplit can expose leakage but cannot prove that there is none, and it needs the original time order or subject IDs. The prototype handles binary labels and tabular features, and its thresholds still need calibration on many datasets.

## Data and licence

`data/eeg-headset.csv` is the [EEG Eye State](https://archive.ics.uci.edu/dataset/264/eeg+eye+state) dataset (Rösler and Suendermann, 2013) from the UCI Machine Learning Repository, licensed CC BY 4.0. In this copy the label is shifted by one: 1 = open and 2 = closed, where the original uses 0 = open and 1 = closed.
