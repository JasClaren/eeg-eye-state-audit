"""Synthetic control datasets for testing HonestSplit (so the audit is shown to pass good data, not only fail bad data).

real_signal.csv : block-structured labels like the EEG file, slow drifting noise, PLUS a genuine,
                  stable state-dependent shift on two channels -> honest validation should stay high.
iid_rows.csv    : rows are independent draws (no time structure) with a moderate real signal
                  -> random and honest splits should agree.
"""
import os, sys
import numpy as np
import pandas as pd


def make(out="honestsplit/demo"):
    """Write real_signal.csv and iid_rows.csv into `out` (identical on every run: seed 42)."""
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(42)
    fs, n, ch = 128, 15000, 6

    # label runs of 1-12 s
    lab, s = [], 0
    while len(lab) < n:
        lab += [s] * int(rng.uniform(1, 12) * fs); s = 1 - s
    y = np.array(lab[:n])

    # AR(1) noise with slow drift
    x = np.zeros((n, ch)); e = rng.normal(0, 1, (n, ch))
    for t in range(1, n):
        x[t] = 0.97 * x[t - 1] + e[t]
    drift = np.cumsum(rng.normal(0, 0.05, (n, ch)), axis=0)
    x = x + drift
    x[:, 0] += 6.0 * y   # genuine signal on two channels
    x[:, 1] -= 5.0 * y
    df = pd.DataFrame(x, columns=[f"ch{i+1}" for i in range(ch)]); df["state"] = y
    df.to_csv(f"{out}/real_signal.csv", index=False)

    m = 6000
    y2 = rng.integers(0, 2, m)
    X2 = rng.normal(0, 1, (m, ch)); X2[:, 0] += 1.2 * y2; X2[:, 2] -= 0.8 * y2
    df2 = pd.DataFrame(X2, columns=[f"f{i+1}" for i in range(ch)]); df2["label"] = y2
    df2.to_csv(f"{out}/iid_rows.csv", index=False)
    return f"{out}/real_signal.csv", f"{out}/iid_rows.csv"


if __name__ == "__main__":
    print("wrote", *make(sys.argv[1] if len(sys.argv) > 1 else "honestsplit/demo"))
