# HonestSplit audit: `honestsplit/demo/iid_rows.csv`

**Grade A**: no leak detected by these checks

## Why
- Honest splits (75.5%) agree with random K-fold (75.5%) within 5 points.
- Under honest splits the best model reaches 75.5%: the signal generalises across time.

## Scores (balanced accuracy; chance = 50%)

| Model | Random K-fold | Blocked + purge gap | Forward chaining |
|---|---|---|---|
| 1-nearest-neighbour | 67.0% | 67.7% | 66.8% |
| random forest | 75.5% | 75.5% | 74.8% |
| *timestamp-only canary* | 49.6% | 49.9% | n/a |
| *1-NN with misaligned labels* | 51.6% | 52.0% | n/a |

## Data
- 6,000 rows, 6 features, 6000.0 s at 1.0 Hz
- Missing values: 0; duplicate rows: 0; flat channels: none
- Glitch rows (most channels extreme at once, interpolated): 0
- Local extremes kept as physiology (blinks, muscle): 0 rows
- Lag-1 autocorrelation: 0.002; signal decorrelates (mean r < 0.5) after ~1.0 s
- Label runs: 2966 (median 2.00 s, shortest 1.00 s, longest 12.00 s)

## What to do
- Report blocked (purged) or group-wise cross-validation as the headline number, never random K-fold on time-ordered samples.
- Use a purge gap at least as long as the decorrelation time (~1.0 s here) between train and test.
- Collect more independent sessions/subjects; evaluate on people the model has never seen.
- Re-run this audit in CI: exit code 2 means a leak was detected.

_HonestSplit prototype v0.1, run 2026-12-13 22:22 in 11 s._