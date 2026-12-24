"""Week 3, step 7. Encoder benchmark: one comparison table across BERT variants.

For the encoder set via MAILFUSION_ENCODER, measures the semantic (content) channel and the
content+behaviour fusion on BOTH axes that matter:
  - in-distribution recall@1%FPR (grouped CV) — note: partly reflects the LLM fingerprint
  - cross-generator recall@1%FPR (leave-one-generator-out) — the real test: does it generalise
and merges CPU cost (params, ms/email, RAM) from reports/encoder_cost.csv.

Run per encoder (after embedding it, e.g. --modeling-only):
  MAILFUSION_ENCODER=distilbert python src/w3_encoder_benchmark.py
  MAILFUSION_ENCODER=bert       python src/w3_encoder_benchmark.py
Then:
  python src/w3_encoder_benchmark.py --summary        # prints the full table across encoders
Output: reports[/..]/encoder_benchmark.csv
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import w3_models as M  # noqa: E402

ENCODER = os.environ.get("MAILFUSION_ENCODER", "minilm")
OUT = config.REPORTS / "encoder_benchmark.csv"
COST = config.REPORTS / "encoder_cost.csv"


def indist(X, y, groups):
    r = M.eval_set(X, y, groups, n_boot=100)["histgbm"]
    return r["recall@1%fpr"], r["auc"]


def cross_generator(X, y, gen, recipient, seed):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(seed)
    uniq = np.array(sorted(set(recipient[y == 0])))
    rng.shuffle(uniq)
    test_rec = set(uniq[: len(uniq) // 2])
    real_te = np.array([r in test_rec for r in recipient]) & (y == 0)
    real_tr = (y == 0) & ~real_te
    recs, aucs = [], []
    for g in sorted(set(gen[y == 1]) - {""}):
        tr = real_tr | ((y == 1) & (gen != "") & (gen != g))
        te = real_te | ((y == 1) & (gen == g))
        clf = make_pipeline(StandardScaler(with_mean=False),
                            LogisticRegression(max_iter=3000, class_weight="balanced"))
        clf.fit(X[tr], y[tr])
        p = clf.predict_proba(X[te])[:, 1]
        recs.append(M.recall_at_fpr(y[te], p))
        aucs.append(roc_auc_score(y[te], p))
    return float(np.mean(recs)), float(np.mean(aucs))


def cost_row(tag):
    if not COST.exists():
        return {}
    c = pd.read_csv(COST)
    c = c[c["encoder"] == tag]
    if c.empty:
        return {}
    r = c.iloc[-1]
    return {"params_M": r.get("params_M"), "dim": r.get("dim"),
            "ms_per_email": r.get("ms_per_email"), "peak_ram_MB": r.get("peak_ram_MB")}


def run_one():
    m, sem, beh = M.load_scoped(ENCODER, modeling_only=True)
    y = m["label"].to_numpy()
    rec = m["recipient_pid"].astype(str).to_numpy()
    gen = m["generator_model"].fillna("").to_numpy() if "generator_model" in m else np.array([""] * len(y))
    print(f"[{ENCODER}] rows {len(y):,}, attacks {int(y.sum())}, sem dim {sem.shape[1]}")

    row = {"encoder": ENCODER}
    for label, X in [("content", sem), ("content+behaviour", np.hstack([sem, beh]))]:
        X = np.asarray(X, float)
        ri, ai = indist(X, y, rec)
        rx, ax = cross_generator(X, y, gen, rec, config.SEED)
        row[f"{label}_indist_recall"] = round(ri, 3)
        row[f"{label}_indist_auc"] = round(ai, 3)
        row[f"{label}_xgen_recall"] = round(rx, 3)
        row[f"{label}_xgen_auc"] = round(ax, 3)
    row.update(cost_row(ENCODER))

    prev = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame()
    prev = prev[prev["encoder"] != ENCODER] if "encoder" in prev else prev
    pd.concat([prev, pd.DataFrame([row])], ignore_index=True).to_csv(OUT, index=False)
    print("Row:", row)
    print(f"Appended -> {OUT}")


def summary():
    if not OUT.exists():
        sys.exit("No results yet. Run per encoder first.")
    t = pd.read_csv(OUT)
    cols = ["encoder", "params_M", "ms_per_email", "peak_ram_MB",
            "content_indist_recall", "content_xgen_recall",
            "content+behaviour_indist_recall", "content+behaviour_xgen_recall"]
    cols = [c for c in cols if c in t.columns]
    if "params_M" in t.columns:
        t = t.sort_values("params_M")
    print("# Encoder benchmark — accuracy vs cost\n")
    print(t[cols].to_string(index=False))
    print("\nKey columns: *_xgen_recall (generalises to unseen generator) and cost "
          "(ms_per_email, peak_ram_MB). High in-dist but low xgen = riding the fingerprint.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        summary()
    else:
        run_one()


if __name__ == "__main__":
    main()
