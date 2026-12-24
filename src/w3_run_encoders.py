"""Drive the whole encoder sweep in one process, with overall progress and ETA.

Runs, per encoder: embed (modelling-only, subsampled, resumable) then the encoder benchmark.
Prints an overall line after each: [i/N] done, elapsed, average per encoder, ETA for the rest.
Each encoder's own embedding still shows its live bar.

Run:  python src/w3_run_encoders.py
      python src/w3_run_encoders.py --encoders minilm,distilbert,bert --neg-sample 15000
At the end it prints the comparison table (same as: w3_encoder_benchmark.py --summary).
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

SRC = Path(__file__).resolve().parent
PY = sys.executable
DEFAULT = ["berttiny", "albert", "minilm", "distilbert", "bert", "roberta", "modernbert", "mpnet"]


def fmt(s):
    s = int(s)
    return f"{s // 3600}h{(s % 3600) // 60:02d}m" if s >= 3600 else f"{s // 60}m{s % 60:02d}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoders", default=",".join(DEFAULT))
    ap.add_argument("--neg-sample", type=int, default=20000)
    a = ap.parse_args()
    encoders = [e.strip() for e in a.encoders.split(",") if e.strip()]
    n = len(encoders)
    print(f"Encoder sweep: {n} encoders {encoders}\n")

    t_start = time.time()
    done = 0
    for i, E in enumerate(encoders, 1):
        print(f"\n######## [{i}/{n}] {E}  (elapsed {fmt(time.time() - t_start)}) ########")
        t0 = time.time()
        r1 = subprocess.run([PY, str(SRC / "w3_semantic.py"), "--model", E,
                             "--modeling-only", "--neg-sample", str(a.neg_sample)])
        if r1.returncode != 0:
            print(f"  [{E}] embedding failed/skipped — moving on.")
            continue
        env = {**os.environ, "MAILFUSION_ENCODER": E}
        r2 = subprocess.run([PY, str(SRC / "w3_encoder_benchmark.py")], env=env)
        if r2.returncode != 0:
            print(f"  [{E}] benchmark failed — moving on.")
            continue
        done += 1
        avg = (time.time() - t_start) / i
        remaining = avg * (n - i)
        print(f"  [{E}] done in {fmt(time.time() - t0)} | overall {fmt(time.time() - t_start)} | "
              f"avg {fmt(avg)}/encoder | ETA for remaining {n - i}: {fmt(remaining)}")

    print(f"\nSweep complete: {done}/{n} encoders in {fmt(time.time() - t_start)}\n")
    subprocess.run([PY, str(SRC / "w3_encoder_benchmark.py"), "--summary"])


if __name__ == "__main__":
    main()
