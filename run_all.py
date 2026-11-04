"""Reproduce every result: train all conditions x seeds, evaluate, summarise.

    python run_all.py                     # 10 seeds x {control, no_expansion}
    python run_all.py --seeds 3 --workers 6

Runs already finished (model.zip present) are skipped, so the script can be
restarted after an interruption. On Windows it keeps the computer awake while
training.
"""

import argparse
import ctypes
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

import evaluate
import summarize
from train import train

ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001


def keep_awake(on):
    if sys.platform == "win32":
        flags = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0)
        ctypes.windll.kernel32.SetThreadExecutionState(flags)


def main(conditions, seeds, workers, config, out):
    jobs = [(c, s) for c in conditions for s in range(seeds)
            if not (Path(out) / c / f"seed_{s}" / "model.zip").exists()]
    print(f"{len(jobs)} training runs to do, {workers} at a time", flush=True)
    keep_awake(True)
    try:
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(train, c, s, config, None, out): (c, s) for c, s in jobs}
            for f in as_completed(futures):
                f.result()
                print(f"done {futures[f]}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
    finally:
        keep_awake(False)

    Path("results").mkdir(exist_ok=True)
    df = evaluate.main(out, "results/metrics.csv", config, None)
    summarize.summarize(df).to_csv("results/summary.csv", index=False)
    for c in conditions:
        if c != "control":
            summarize.summarize(df, f"ppo_{c}").to_csv(f"results/summary_{c}.csv", index=False)
    print("wrote results/metrics.csv, results/summary*.csv")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", nargs="+", default=["control", "no_expansion"])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--out", default="runs")
    a = ap.parse_args()
    main(a.conditions, a.seeds, a.workers, a.config, a.out)
