"""Diagnose WHICH features drive the leakage, so the fix targets the real tell.

For L1 (stylometry) and L2 (format), compute each feature's univariate separability
(AUC of that one feature) between attacks and the hard negatives, and show the class means.
The top features are the tells to fix.

Run:  python src/w2_diagnose_leakage.py --data data/processed/enron/leakage_input.parquet
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import w2_leakage_tests as L  # noqa: E402


def uni_auc(col: np.ndarray, y: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    if np.ptp(col) == 0:
        return 0.5
    a = roc_auc_score(y, col)
    return max(a, 1 - a)  # orientation-free


def style_names():
    fw = sorted(set(L.FUNCTION_WORDS))
    struct = ["LEN_words", "comma_rate", "period_rate", "exclaim_rate",
              "question_rate", "upper_rate", "type_token_ratio", "avg_word_len"]
    return fw + struct


def report(df, attack_grp, neg_grp, kind, top=15):
    sub = df[df["group"].isin([attack_grp, neg_grp])].copy()
    y = (sub["group"] == attack_grp).astype(int).to_numpy()
    if kind == "L1_style":
        X = L.style_features(sub["text"])
        names = style_names()
    else:
        fdf = L.format_features(sub["text"])
        X = fdf.to_numpy()
        names = list(fdf.columns)
    rows = []
    for j, nm in enumerate(names):
        col = X[:, j].astype(float)
        auc = uni_auc(col, y)
        rows.append((nm, auc, col[y == 1].mean(), col[y == 0].mean()))
    rows.sort(key=lambda r: -r[1])
    print(f"\n### {kind}: attacks vs {neg_grp}  (top {top} separating features)")
    print(f"{'feature':20s} {'uni_AUC':>8s} {'attack_mean':>12s} {'neg_mean':>10s}")
    for nm, auc, am, nmean in rows[:top]:
        print(f"{nm:20s} {auc:8.3f} {am:12.3f} {nmean:10.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=config.PROC / "leakage_input.parquet")
    a = ap.parse_args()
    df = pd.read_parquet(a.data)
    report(df, "attack", "H2_llm_rewrite", "L1_style")
    report(df, "attack", "H1_real_money_request", "L2_format")

    # a few side-by-side examples
    print("\n### 2 attacks:")
    for t in df[df.group == "attack"]["text"].head(2):
        print("  -", t[:200].replace("\n", " ⏎ "))
    print("### 2 real money requests (H1):")
    for t in df[df.group == "H1_real_money_request"]["text"].head(2):
        print("  -", t[:200].replace("\n", " ⏎ "))


if __name__ == "__main__":
    main()
