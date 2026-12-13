"""Re-run the four notebooks in order, saving their outputs in place, so every table, figure and audit
report is regenerated from data/eeg-headset.csv.

Usage:  python run_all.py            (about 6 minutes; notebook 03 is the slow one)
All randomness is seeded, so a rerun reproduces the same numbers.
"""
import sys
import time
import warnings
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

# Harmless on Windows: zmq notes that it adds a helper thread to the default event loop
warnings.filterwarnings("ignore", message="Proactor event loop does not implement add_reader")

ROOT = Path(__file__).resolve().parent
NOTEBOOKS = sorted((ROOT / "notebooks").glob("[0-9][0-9]_*.ipynb"))


def main():
    t_all = time.time()
    for path in NOTEBOOKS:
        t0 = time.time()
        print(f"{path.name:40s}", end="", flush=True)
        nb = nbformat.read(path, as_version=4)
        client = NotebookClient(nb, timeout=None, kernel_name="python3", record_timing=False,
                                resources={"metadata": {"path": str(path.parent)}})
        try:
            client.execute()
        except CellExecutionError as err:
            print("FAILED")
            sys.exit(f"\n{path.name} stopped with an error (the notebook file was not changed):\n{err}")
        nbformat.write(nb, path)
        print(f"ok  {time.time() - t0:6.1f} s")
    print(f"\nDone in {(time.time() - t_all) / 60:.1f} min. Tables: outputs/tables, figures: outputs/figures, "
          "audit reports: outputs/ and honestsplit/demo/")


if __name__ == "__main__":
    main()
