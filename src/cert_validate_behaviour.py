"""Option A: validate the behavioural channel on CERT's REAL insider anomalies (no injection).

CERT content is synthetic, so this tests the BEHAVIOURAL channel alone. Two protocols:
  1. One-class (LogFusion lineage): fit IsolationForest / OneClassSVM / LocalOutlierFactor on BENIGN
     email only, then score; do the insider emails rank as anomalies? Non-circular — no malicious
     email is ever in training. Ties MailFusion to LogFusion.
  2. Supervised: Logistic Regression and HistGBM, recipient-/sender-grouped 5-fold CV, so a malicious
     sender's emails are never split across train and test.

Positives: --positive insider (517 emails sent by a flagged user within their attack window; default)
           or exact (98 flagged malicious email events). Negatives: sampled benign email.

Progress + ETA, and resume (reports/cert/.cert_cache/).

Run:  MAILFUSION_DATASET=cert python src/cert_validate_behaviour.py
      MAILFUSION_DATASET=cert python src/cert_validate_behaviour.py --positive exact
Output: reports/cert/cert_behaviour_validation.md
"""
import argparse
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
from s5_pair_index import PairHistory  # noqa: E402
from w3_behavioural import FEATURES, extract  # reuse the behaviour-v2 extractor  # noqa: E402

LABELS = config.PROC / "cert_malicious_labels.parquet"
OUT = config.REPORTS / "cert_behaviour_validation.md"
CACHE = config.REPORTS / ".cert_cache"
SEED = config.SEED
N_BENIGN_FIT = 20000     # benign emails to fit the one-class detectors on
N_BENIGN_TEST = 20000    # benign emails as test negatives


def fmt(s):
    s = int(s)
    return f"{s//60}m{s%60:02d}s" if s >= 60 else f"{s}s"


def recall_at_fpr(y, s, t):
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(y, s)
    ok = fpr <= t
    return float(tpr[ok].max()) if ok.any() else 0.0


def confusion_at_fpr(y, s, t=0.01):
    from sklearn.metrics import roc_curve
    fpr, tpr, thr = roc_curve(y, s)
    ok = np.where(fpr <= t)[0]
    th = thr[ok[-1]] if len(ok) else thr[0]
    pred = (s >= th).astype(int)
    return (int(((pred == 1) & (y == 1)).sum()), int(((pred == 1) & (y == 0)).sum()),
            int(((pred == 0) & (y == 1)).sum()), int(((pred == 0) & (y == 0)).sum()))


def prep_df(sub):
    """messages subset -> the columns extract() needs (primary recipient = first To pid)."""
    sub = sub[sub["to_pid"].map(len) > 0].copy()
    sub["recipient_pid"] = sub["to_pid"].map(lambda x: x[0])
    sub["timestamp"] = pd.to_datetime(sub["date_utc"], utc=True)
    sub["n_recipients"] = sub["to_pid"].map(len) + sub["cc_pid"].map(len)
    sub["n_cc"] = sub["cc_pid"].map(len)
    if "subject" not in sub.columns:
        sub["subject"] = ""
    return sub


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--positive", choices=["insider", "exact"], default="insider")
    ap.add_argument("--fresh", action="store_true")
    a = ap.parse_args()
    if config.DATASET != "cert":
        sys.exit("Run with MAILFUSION_DATASET=cert")
    CACHE.mkdir(parents=True, exist_ok=True)
    if a.fresh:
        for f in CACHE.glob("*.npy"):
            f.unlink()

    print("Loading CERT messages + labels ...", flush=True)
    cols = ["email_key", "sender_pid", "to_pid", "cc_pid", "date_utc", "is_bulk", "valid_date", "split"]
    msgs = pd.read_parquet(config.MESSAGES_CLEAN, columns=[c for c in cols if c])
    if "subject" not in msgs.columns:
        msgs["subject"] = ""
    lab = pd.read_parquet(LABELS)
    pos_col = "label_malicious" if a.positive == "exact" else "label_insider"
    labmap = lab.set_index("email_key")[pos_col].to_dict()
    msgs["label"] = msgs["email_key"].map(labmap).fillna(0).astype(int)
    msgs = msgs[msgs["valid_date"] & ~msgs["is_bulk"] & msgs["sender_pid"].notna()]

    rng = np.random.default_rng(SEED)
    pos = msgs[msgs["label"] == 1]
    benign = msgs[msgs["label"] == 0]
    btr = benign[benign["split"].isin(["history", "train"])]
    bte = benign[benign["split"].isin(["val", "test", "test_shift"])]
    btr = btr.iloc[rng.choice(len(btr), min(N_BENIGN_FIT, len(btr)), replace=False)]
    bte = bte.iloc[rng.choice(len(bte), min(N_BENIGN_TEST, len(bte)), replace=False)]
    print(f"Positives ({a.positive}): {len(pos)} | benign fit: {len(btr)} | benign test: {len(bte)}",
          flush=True)
    if len(pos) < 10:
        sys.exit("Too few positive emails to evaluate.")

    # behaviour baselines from history+train (leakage-safe), computed once from the loaded table
    print("Building sender baselines ...", flush=True)
    hist = msgs[msgs["split"].isin(["history", "train"])]
    h = hist.assign(hour=pd.to_datetime(hist["date_utc"], utc=True).dt.hour,
                    nrec=hist["to_pid"].map(len) + hist["cc_pid"].map(len),
                    ncc=hist["cc_pid"].map(len))
    g = h.groupby("sender_pid")
    prof = pd.DataFrame({
        "mean_hour": g["hour"].mean(), "std_hour": g["hour"].std().fillna(0.0),
        "p10_hour": g["hour"].quantile(0.10), "p90_hour": g["hour"].quantile(0.90),
        "mean_nrec": g["nrec"].mean(), "std_nrec": g["nrec"].std().fillna(0.0),
        "mean_ncc": g["ncc"].mean(), "std_ncc": g["ncc"].std().fillna(0.0)})
    recips = {s: set().union(*v) for s, v in
              h.assign(ar=h["to_pid"].map(list) + h["cc_pid"].map(list))
               .groupby("sender_pid")["ar"].apply(list).items()}
    ph = PairHistory.load(config.PAIR_INDEX)

    # features for each group
    def feats(sub, tag):
        cf = CACHE / f"feat_{tag}_{a.positive}.npy"
        kf = CACHE / f"featkeys_{tag}_{a.positive}.npy"
        d = prep_df(sub)
        rset = {str(k): set(to) | set(cc) for k, to, cc in
                d[["email_key", "to_pid", "cc_pid"]].itertuples(index=False)}
        if cf.exists() and len(np.load(cf)) == len(d):
            return np.load(cf), d
        t0 = time.time()
        F = extract(d, ph, prof, recips, rset)[FEATURES].to_numpy(float)
        np.save(cf, F)
        print(f"  features[{tag}]: {F.shape} in {fmt(time.time()-t0)}", flush=True)
        return F, d

    print("Extracting behaviour features ...", flush=True)
    Fpos, dpos = feats(pos, "pos")
    Fbtr, _ = feats(btr, "btr")
    Fbte, dbte = feats(bte, "bte")

    L = [f"# CERT behavioural validation (real anomalies, no injection) — positives={a.positive}", "",
         f"Positives: {len(dpos)} insider emails ({a.positive}).  Benign fit: {len(Fbtr)}.  "
         f"Benign test: {len(Fbte)}.  Behaviour-only (CERT content is synthetic).", ""]

    # ---- Protocol 1: one-class (fit on benign only) ----
    from sklearn.preprocessing import StandardScaler
    from sklearn.ensemble import IsolationForest
    from sklearn.svm import OneClassSVM
    from sklearn.neighbors import LocalOutlierFactor
    yte = np.r_[np.ones(len(Fpos)), np.zeros(len(Fbte))]
    Xte = np.vstack([Fpos, Fbte])
    scaler = StandardScaler().fit(Fbtr)
    Ftr_s, Xte_s = scaler.transform(Fbtr), scaler.transform(Xte)
    ocs = {"IsolationForest": IsolationForest(n_estimators=300, random_state=SEED, n_jobs=-1),
           "OneClassSVM": OneClassSVM(kernel="rbf", gamma="scale", nu=0.1),
           "LocalOutlierFactor": LocalOutlierFactor(n_neighbors=20, novelty=True, n_jobs=-1)}
    L += ["## Protocol 1 — one-class on behaviour (fit on benign only; LogFusion detectors)",
          "| detector | AUC | recall@1%FPR | recall@0.1%FPR |", "|---|---|---|---|"]
    from sklearn.metrics import roc_auc_score
    for i, (name, det) in enumerate(ocs.items(), 1):
        t0 = time.time()
        det.fit(Ftr_s)
        sc = -det.decision_function(Xte_s)
        L.append(f"| {name} | {roc_auc_score(yte, sc):.3f} | {recall_at_fpr(yte, sc, 0.01):.3f} "
                 f"| {recall_at_fpr(yte, sc, 0.001):.3f} |")
        print(f"[oc {i}/3] {name}: {fmt(time.time()-t0)}", flush=True)
    L.append("")

    # ---- Protocol 2: supervised, grouped by sender ----
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    Xall = np.vstack([Fpos, Fbtr, Fbte])
    yall = np.r_[np.ones(len(Fpos)), np.zeros(len(Fbtr) + len(Fbte))]
    gpos = dpos["sender_pid"].astype(str).to_numpy()
    gall = np.r_[gpos, np.array([f"benign_{i}" for i in range(len(Fbtr) + len(Fbte))])]
    sup = {"LogReg": lambda: make_pipeline(StandardScaler(),
                                           LogisticRegression(max_iter=5000, class_weight="balanced"))}
    try:
        from lightgbm import LGBMClassifier
        sup["HistGBM"] = lambda: LGBMClassifier(n_estimators=300, class_weight="balanced",
                                                random_state=SEED, n_jobs=-1, verbose=-1)
    except Exception:  # noqa: BLE001
        from sklearn.ensemble import HistGradientBoostingClassifier
        sup["HistGBM"] = lambda: HistGradientBoostingClassifier(class_weight="balanced", random_state=SEED)
    L += ["## Protocol 2 — supervised behaviour, sender-grouped 5-fold CV",
          "| model | AUC | recall@1%FPR | recall@0.1%FPR | TP | FP | FN | TN |", "|---|---|---|---|---|---|---|---|"]
    for name, mk in sup.items():
        t0 = time.time()
        oof = np.zeros(len(yall))
        skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
        for tr, te in skf.split(Xall, yall, gall):
            clf = mk(); clf.fit(Xall[tr], yall[tr])
            oof[te] = clf.predict_proba(Xall[te])[:, 1]
        tp, fp, fn, tn = confusion_at_fpr(yall, oof, 0.01)
        L.append(f"| {name} | {roc_auc_score(yall, oof):.3f} | {recall_at_fpr(yall, oof, 0.01):.3f} "
                 f"| {recall_at_fpr(yall, oof, 0.001):.3f} | {tp} | {fp} | {fn} | {tn} |")
        print(f"[sup] {name}: {fmt(time.time()-t0)}", flush=True)

    L += ["", "## Reading",
          "- Protocol 1 is the non-circular test: malicious email is never in training, so a high "
          "recall@FPR means behavioural deviation detects REAL insiders.",
          "- Protocol 2 tests whether a held-out malicious sender is caught (grouped by sender).",
          "- CERT threat is insider exfiltration, not BEC; this validates the behavioural METHOD on "
          "real anomalies, cross-threat. Subject features are inert (CERT has no subjects)."]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(L) + "\n")
    print("\n" + "\n".join(L))
    print(f"\nSaved -> {OUT}")


if __name__ == "__main__":
    main()
