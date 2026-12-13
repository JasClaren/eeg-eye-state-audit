"""Step 1: profile structure and data quality of the EEG eye-state recording."""
import sys
import numpy as np
import pandas as pd

path = sys.argv[1]
df = pd.read_csv(path)
ch = [c for c in df.columns if c != "eye_state"]

print("shape", df.shape)
print("dtypes\n", df.dtypes.value_counts())
print("nulls", int(df.isna().sum().sum()), "dup rows", int(df.duplicated().sum()))
print("\nlabel counts\n", df.eye_state.value_counts().sort_index(),
      "\nshare\n", df.eye_state.value_counts(normalize=True).round(4))

fs = 128
print("\nduration at 128 Hz: %.1f s" % (len(df) / fs))

# label runs (contiguous blocks)
runs = (df.eye_state != df.eye_state.shift()).cumsum()
seg = df.groupby(runs).agg(state=("eye_state", "first"), n=("eye_state", "size"))
seg["start_s"] = df.groupby(runs).apply(lambda g: g.index[0] / fs).values
seg["dur_s"] = seg.n / fs
print("\nnumber of label segments", len(seg))
print(seg.to_string())
print("\nsegment duration by state\n", seg.groupby("state").dur_s.describe())

desc = df[ch].describe(percentiles=[0.001, 0.01, 0.5, 0.99, 0.999]).T
print("\nchannel describe\n", desc.round(1).to_string())

# robust outlier flag: > 8 robust SD from channel median
med = df[ch].median()
mad = (df[ch] - med).abs().median() * 1.4826
z = (df[ch] - med) / mad
bad = (z.abs() > 8)
print("\nrobust |z|>8 per channel\n", bad.sum().to_string())
badrow = bad.any(axis=1)
print("rows with any |z|>8:", int(badrow.sum()), "at indices",
      list(df.index[badrow][:40]))
print("extreme values (>10000 or <3000):")
ext = (df[ch] > 10000) | (df[ch] < 3000)
for i in df.index[ext.any(axis=1)]:
    print(i, round(i / fs, 2), df.loc[i, ch][ext.loc[i]].to_dict(), "label", df.eye_state[i])

# sample-to-sample similarity (autocorrelation) -> leakage risk
clean = df.loc[~badrow, ch]
ac = {c: clean[c].autocorr(lag=1) for c in ch}
print("\nlag-1 autocorrelation per channel", {k: round(v, 3) for k, v in ac.items()})
for lag in [1, 8, 32, 128, 640]:
    print("lag", lag, "mean autocorr", round(np.mean([clean[c].autocorr(lag=lag) for c in ch]), 3))
