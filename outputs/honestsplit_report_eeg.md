# HonestSplit audit: `data/eeg-headset.csv`

**Grade F**: LEAK DETECTED: do not trust random-split scores

## Why
- A model that sees only the timestamp reaches 99.8% balanced accuracy under random K-fold: random K-fold on this data rewards remembering *when* a sample was recorded.
- With labels deliberately shifted out of sync with the signal, random K-fold still reports 96.9%, so a random-K-fold score here is not evidence of a signal-label link.
- The best random-K-fold score (97.3%) drops to 50.6% under honest splits (random K-fold overstates by 47 points).
- Under honest splits the best model reaches 50.6% (chance is 50%): no generalisable signal was found with these features.
- 4 rows are sensor glitches (most channels extreme at once, worst |z| = 35,010); they were interpolated before modelling.
- Only 24 contiguous label runs: the effective number of independent examples is tiny, whatever the row count says.

## Scores (balanced accuracy; chance = 50%)

| Model | Random K-fold | Blocked + purge gap | Forward chaining |
|---|---|---|---|
| 1-nearest-neighbour | 97.3% | 46.7% | 47.3% |
| random forest | 92.8% | 48.3% | 50.6% |
| *timestamp-only canary* | 99.8% | 51.6% | n/a |
| *1-NN with misaligned labels* | 96.9% | 52.5% | n/a |

## Data
- 14,980 rows, 14 features, 117.0 s at 128.0 Hz
- Missing values: 0; duplicate rows: 0; flat channels: none
- Glitch rows (most channels extreme at once, interpolated): 4 at row 898, 10386, 11509, 13179
- Local extremes kept as physiology (blinks, muscle): 177 rows (AF3: 37, T7: 72, P: 91, O2: 3, P8: 19, T8: 23, FC6: 3, F4: 6, F8: 39, AF4: 36)
- Lag-1 autocorrelation: 0.971; signal decorrelates (mean r < 0.5) after ~1.0 s
- Label runs: 24 (median 3.92 s, shortest 0.16 s, longest 18.76 s)

## What to do
- Report blocked (purged) or group-wise cross-validation as the headline number, never random K-fold on time-ordered samples.
- Use a purge gap at least as long as the decorrelation time (~1.0 s here) between train and test.
- Collect more independent sessions/subjects; evaluate on people the model has never seen.
- Re-run this audit in CI: exit code 2 means a leak was detected.

_HonestSplit prototype v0.1, run 2026-12-14 02:00 in 22 s._