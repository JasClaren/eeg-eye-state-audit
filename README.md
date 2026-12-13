# EEG eye-state data: the 97% is the clock

*Capita Selecta of Data Science final project.*

An exploratory analysis of the public **EEG Eye State** recording (14 Emotiv channels, 117 s, one person), and a proposal plus working prototype for **HonestSplit**, a validation audit for sensor and biosignal machine learning.

## Finding

Shuffled 10-fold cross-validation on this file gives 92–97% accuracy, the range usually published. Splitting the recording by time instead drops every model to chance.

| | Shuffled 10-fold | Split by time (1 s gap) |
|---|---|---|
| 1-nearest-neighbour | 97.3% | 47.7% |
| Random forest | 93.5% | 48.7% |
| **Timestamp only, no EEG at all** | **99.8%** | 52.6% |
| Always guess "eyes open" | 55.1% | 55.1% |

The other findings:

* **Leakage:** neighbouring samples are near-copies (r = 0.97), and the labels come in only 24 runs.
* **Misalignment test:** labels moved 5–58 s out of sync with the EEG still score 96–97% under shuffled validation.
* **No eyes-closed signal:** occipital alpha does not rise with closed eyes (closed/open power ratio 0.95).
* **What the headset sees:** frontal eye-movement bursts just before each labelled transition.
* **Best honest model:** AUC 0.72 at most (median 0.49 over 24 configurations).

The full write-up with charts is in [`outputs/report/index.html`](outputs/report/index.html); open it in a browser.

## The proposal: HonestSplit

A command-line audit that tells you whether a reported score measures the signal or the clock. It runs a timestamp canary, a misalignment test and honest re-scoring, then gives a grade from A to F. See [`honestsplit/README.md`](honestsplit/README.md).

```
python honestsplit/honestsplit.py data/eeg-headset.csv --label eye_state --fs 128 --out outputs/honestsplit_report_eeg
```

## Repository layout

| Path | Contents |
|---|---|
| `data/eeg-headset.csv` | The dataset (see Data and licence) |
| `analysis/` | Analysis scripts 01–06 and shared helpers |
| `honestsplit/` | The prototype audit tool, the control-data generator and the demo reports |
| `outputs/tables/` | Result tables (CSV) |
| `outputs/figures/` | Six PNG figures |
| `outputs/report/index.html` | The report page |
| `report_src/` | Template and build script for the report page |

## Reproduce

Python 3.10+:

```
pip install -r requirements.txt
python analysis/01_profile.py data/eeg-headset.csv
python analysis/02_spectra.py data/eeg-headset.csv analysis
python analysis/03_drift_and_lag.py data/eeg-headset.csv analysis
python analysis/04_validation.py data/eeg-headset.csv analysis outputs/tables
python analysis/05_robustness.py data/eeg-headset.csv analysis outputs/tables
python analysis/06_export_figures.py data/eeg-headset.csv analysis outputs
python honestsplit/make_demo_data.py honestsplit/demo
python honestsplit/honestsplit.py honestsplit/demo/real_signal.csv --label state --fs 128 --out honestsplit/demo/report_real_signal
python honestsplit/honestsplit.py honestsplit/demo/iid_rows.csv --label label --fs 1 --out honestsplit/demo/report_iid_rows
python honestsplit/honestsplit.py data/eeg-headset.csv --label eye_state --fs 128 --out outputs/honestsplit_report_eeg
python report_src/build_report.py .
```

Steps 04 and 05 take a few minutes each. The synthetic demo CSVs are not stored in the repository, because `make_demo_data.py` regenerates them identically from a fixed seed.

## Limitations

The data comes from one person, one 117-second session and one consumer headset. The findings describe this recording, not EEG in general. Splitting by time is pessimistic on such short data. HonestSplit can expose leakage but cannot prove that there is none. Details are in the report.

## Data and licence

`data/eeg-headset.csv` is the [EEG Eye State](https://archive.ics.uci.edu/dataset/264/eeg+eye+state) dataset from the UCI Machine Learning Repository (Rösler and Suendermann, 2013). It is licensed CC BY 4.0. In this copy the label is shifted by one (1 = open, 2 = closed; the original uses 0 = open, 1 = closed), and the `P` column is electrode P7.
