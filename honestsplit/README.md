# HonestSplit (prototype v0.1)

A validation audit for time-ordered sensor and biosignal datasets. It answers one question before anyone trusts a reported accuracy:

> Does this validation scheme measure the signal, or just the clock?

## Run it

```powershell
python honestsplit/honestsplit.py data/eeg-headset.csv --label eye_state --fs 128 --out outputs/honestsplit_report_eeg
```

Options: `--group <column>` adds subject/session-wise validation, `--features a,b,c` picks columns, `--folds` (default 10), `--gap` purge gap in seconds (default 1.0). It writes `<out>.md`, `<out>.html` and `<out>.json`. The exit code is **2 when random K-fold overstates the honest score by more than 15 points**, so it can fail a CI pipeline.

Requires Python 3 with numpy, pandas and scikit-learn.

## What it checks

| Check | What it does |
|---|---|
| Integrity | Separates sensor glitches (most channels extreme at once, interpolated) from physiological extremes (kept), plus missing values and flat channels |
| Temporal structure | Autocorrelation decay and the number and length of contiguous label runs |
| Timestamp canary | A model that sees only the sample index. A high score under a split means that split leaks |
| Misalignment test | Labels shifted by half the recording, which destroys the signal-label link. If the score survives, it is not evidence of signal |
| Honest re-score | Random K-fold vs blocked K-fold with a purge gap vs forward chaining (vs GroupKFold if `--group`) |
| Verdict | F = the score is an illusion; D = real signal but overstated by more than 15 points; C = weak or no signal; B/A = honest and random agree |

## Results on the included data

| Dataset | Best random K-fold | Best honest | Grade |
|---|---|---|---|
| `data/eeg-headset.csv` | 97.3% | ~50% | F |
| `demo/real_signal.csv` (synthetic, real signal plus drift) | 96.4% | 78.3% | D |
| `demo/iid_rows.csv` (synthetic, independent rows) | 75.5% | 75.5% | A |

Regenerate the synthetic controls with `python honestsplit/make_demo_data.py honestsplit/demo`.

## Limits

* It can expose leakage but not prove that there is none; grade A is not a certificate.
* It needs the original time order (or subject IDs).
* It tests the split, not feature-level leakage (global normalisation, feature selection on all data).
* Binary labels and tabular features only; thresholds are judgement calls still to be calibrated.
