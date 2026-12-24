"""Measure an encoder's cost (params, ms/email, peak RAM) WITHOUT re-embedding the corpus,
and upsert the row into encoder_cost.csv. Use to backfill an encoder whose embedding already
existed during the sweep (so its cost row was never written -> NaN in --summary).

Run on the SAME machine as the sweep so the numbers stay comparable:
    python src/w3_cost_probe.py --model berttiny
    python src/w3_cost_probe.py --model berttiny --n 1000
"""
import argparse
import resource
import time

import numpy as np
import pandas as pd

import config
from w3_semantic import PRESETS, TOKENIZER_OVERRIDE, build_cls, build_st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(PRESETS))
    ap.add_argument("--n", type=int, default=1000, help="sample emails to time on")
    a = ap.parse_args()
    name, kind = PRESETS[a.model]

    # real email bodies -> realistic token lengths -> comparable ms/email
    d = pd.read_parquet(config.PROC / "w3_dataset.parquet", columns=["body"])
    texts = list(d["body"].fillna("").sample(min(a.n, len(d)), random_state=config.SEED))

    if kind == "st":
        enc, dim, n_params = build_st(name)
        batch = 256
    else:
        enc, dim, n_params = build_cls(name, tok_name=TOKENIZER_OVERRIDE.get(a.model))
        batch = 128

    enc(texts[:min(32, len(texts))])          # warm-up (not timed)
    t0 = time.time()
    for i in range(0, len(texts), batch):
        enc(texts[i:i + batch])
    secs = time.time() - t0

    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024  # KB->MB on Linux
    thr = len(texts) / secs if secs else 0
    cost = {
        "encoder": a.model, "hf_name": name, "params_M": round(n_params / 1e6, 1),
        "dim": dim, "n_emails": len(texts), "encode_sec": round(secs, 1),
        "emails_per_sec": round(thr, 1), "ms_per_email": round(1000 / thr, 2) if thr else None,
        "peak_ram_MB": round(peak_mb, 0),
    }
    print("COST:", cost)

    cc = config.REPORTS / "encoder_cost.csv"
    if cc.exists():
        prev = pd.read_csv(cc)
        prev = prev[prev["encoder"] != a.model]          # drop any stale/empty row for this encoder
        pd.concat([prev, pd.DataFrame([cost])], ignore_index=True).to_csv(cc, index=False)
    else:
        pd.DataFrame([cost]).to_csv(cc, index=False)
    print(f"Upserted {a.model} cost -> {cc}")


if __name__ == "__main__":
    main()
