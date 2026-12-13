# HonestSplit audit: `honestsplit/demo/real_signal.csv`

**Grade D**: LEAK DETECTED: do not trust random-split scores

## Why
- A model that sees only the timestamp reaches 99.9% balanced accuracy under random K-fold: random K-fold on this data rewards remembering *when* a sample was recorded.
- With labels deliberately shifted out of sync with the signal, random K-fold still reports 93.8%, so a random-K-fold score here is not evidence of a signal-label link.
- The best random-K-fold score (96.4%) drops to 78.3% under honest splits (random K-fold overstates by 18 points).
- Under honest splits the best model reaches 78.3%: the signal generalises across time.
- Only 16 contiguous label runs: the effective number of independent examples is tiny, whatever the row count says.

## Scores (balanced accuracy; chance = 50%)

| Model | Random K-fold | Blocked + purge gap | Forward chaining |
|---|---|---|---|
| 1-nearest-neighbour | 96.4% | 70.2% | 66.3% |
| random forest | 90.3% | 78.3% | 74.7% |
| *timestamp-only canary* | 99.9% | 52.6% | n/a |
| *1-NN with misaligned labels* | 93.8% | 47.7% | n/a |

## Data
- 15,000 rows, 6 features, 117.2 s at 128.0 Hz
- Missing values: 0; duplicate rows: 0; flat channels: none
- Glitch rows (most channels extreme at once, interpolated): 0
- Local extremes kept as physiology (blinks, muscle): 0 rows
- Lag-1 autocorrelation: 0.980; signal decorrelates (mean r < 0.5) after ~0.5 s
- Label runs: 16 (median 8.37 s, shortest 1.37 s, longest 11.73 s)

## What to do
- Report blocked (purged) or group-wise cross-validation as the headline number, never random K-fold on time-ordered samples.
- Use a purge gap at least as long as the decorrelation time (~0.5 s here) between train and test.
- Collect more independent sessions/subjects; evaluate on people the model has never seen.
- Re-run this audit in CI: exit code 2 means a leak was detected.

_HonestSplit prototype v0.1, run 2026-12-13 22:22 in 21 s._