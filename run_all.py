"""Reproduce every table, figure, audit and the report page from data/eeg-headset.csv.

Usage (from anywhere):  python run_all.py
Each step's printed output is saved to outputs/logs/. Takes about 5-10 minutes; steps 04 and 05 are the slow ones.
All randomness is seeded, so a rerun reproduces the same numbers.
"""
import os, re, subprocess, sys, time

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA = "data/eeg-headset.csv"
AUDIT = ("honestsplit/honestsplit.py",)
STEPS = [
    ("01 profile and data quality", ["analysis/01_profile.py", DATA, "outputs/tables"]),
    ("02 spectra by eye state", ["analysis/02_spectra.py", DATA, "outputs/tables"]),
    ("03 drift and label lag", ["analysis/03_drift_and_lag.py", DATA, "outputs/tables"]),
    ("04 validation schemes", ["analysis/04_validation.py", DATA, "outputs/tables"]),
    ("05 robustness checks", ["analysis/05_robustness.py", DATA, "outputs/tables"]),
    ("06 result figures", ["analysis/06_export_figures.py", DATA, "outputs"]),
    ("07 EDA figures", ["analysis/07_eda_figures.py", DATA, "outputs"]),
    ("08 synthetic control data", ["honestsplit/make_demo_data.py", "honestsplit/demo"]),
    ("09 HonestSplit audit: EEG", [*AUDIT, DATA, "--label", "eye_state", "--fs", "128", "--out", "outputs/honestsplit_report_eeg"]),
    ("10 HonestSplit audit: real signal + drift", [*AUDIT, "honestsplit/demo/real_signal.csv", "--label", "state", "--fs", "128",
                                                   "--out", "honestsplit/demo/report_real_signal"]),
    ("11 HonestSplit audit: independent rows", [*AUDIT, "honestsplit/demo/iid_rows.csv", "--label", "label", "--fs", "1",
                                                "--out", "honestsplit/demo/report_iid_rows"]),
    ("12 report page", ["report_src/build_report.py", "."]),
]
OK_CODES = {"honestsplit.py": {0, 2}}  # HonestSplit exits 2 when it detects leakage: that is a result, not a failure


def main():
    for d in ("outputs/tables", "outputs/figures", "outputs/report", "outputs/logs", "honestsplit/demo"):
        os.makedirs(os.path.join(ROOT, d), exist_ok=True)
    py = [sys.executable] + (["-I"] if sys.flags.isolated else [])
    env = dict(os.environ, PYTHONWARNINGS="ignore", PYTHONIOENCODING="utf-8")
    t_all = time.time()
    for name, args in STEPS:
        t0 = time.time()
        print(f"{name:45s}", end="", flush=True)
        res = subprocess.run(py + args, cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8")
        log = os.path.join(ROOT, "outputs", "logs", re.sub(r"[^0-9a-z]+", "_", name.lower()).strip("_") + ".txt")
        with open(log, "w", encoding="utf-8") as fh:
            fh.write(res.stdout + ("\n--- stderr ---\n" + res.stderr if res.stderr.strip() else ""))
        ok = res.returncode in OK_CODES.get(os.path.basename(args[0]), {0})
        print(f"{'ok' if ok else 'FAILED'}  {time.time() - t0:6.1f} s")
        if not ok:
            print(res.stderr[-3000:], file=sys.stderr)
            sys.exit(f"Step '{name}' failed (exit code {res.returncode}); full output in {log}")
    print(f"\nDone in {(time.time() - t_all) / 60:.1f} min. Tables: outputs/tables, figures: outputs/figures, "
          f"report: outputs/report/index.html, logs: outputs/logs")


if __name__ == "__main__":
    main()
