"""Week 3. MailFusion justification from several angles, on the compromised-account slice:

  1. Which behavioural/bridge features actually carry signal (correlation with the label).
  2. Correlation-based feature selection: drop redundant features (|r|>0.95), keep a LEAN MailFusion.
  3. Confusion matrices at a 1%FPR operating point: content-only vs MailFusion (full and lean).
  4. Incremental catch: compromised-account BEC that MailFusion recovers which content-only MISSES
     at the same false-alarm budget.

Live progress + ETA, and per-(feature-set, seed) RESUME: if the server stalls, rerun the same
command and it continues from the last completed step (cache in reports/.slice_cache/).

NOTE: on Enron the attack behaviour is injected, so read these as sharpening the Enron story; the
validity test is CERT. Numbers rest on the pre-registered signature probabilities.

Run:  MAILFUSION_ENCODER=minilm python src/w3_slice_analysis.py
      ... --fresh      (ignore and overwrite the resume cache)
Output: reports[/..]/w3_slice_analysis.md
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
import config_attacks as ca  # noqa: E402
from w3_models import DATA, BEHAV, BRIDGE, EMB, KEYS  # reuse exact paths  # noqa: E402
from w3_behavioural import FEATURES  # noqa: E402

ENCODER = os.environ.get("MAILFUSION_ENCODER", "minilm")
OUT = config.REPORTS / "w3_slice_analysis.md"
CACHE = config.REPORTS / ".slice_cache"
SEEDS = [0, 1, 2, 3, 4]
CORR_DROP = 0.95
COMPROMISED = {"P2_compromised", "P3_thread_hijack"}


def fmt(s):
    s = int(s)
    return f"{s//3600}h{(s%3600)//60:02d}m" if s >= 3600 else (f"{s//60}m{s%60:02d}s" if s >= 60 else f"{s}s")


def load_light():
    """Like w3_models.load_matrices but WITHOUT the 77k-body stylometry (which this script never
    uses and which was the stall). Returns m (named df+beh+bridge), sem matrix, behaviour matrix."""
    print("Loading dataset, behaviour, bridge, embeddings ...", flush=True)
    df = pd.read_parquet(DATA)
    beh = pd.read_parquet(BEHAV).drop(columns=["label", "split"])
    df = df.drop(columns=[c for c in ["n_recipients", "n_cc"] if c in df.columns])
    m = df.merge(beh, on="email_key")
    if not BRIDGE.exists():
        sys.exit(f"{BRIDGE.name} missing; run w3_bridge.py (full {ENCODER}) first.")
    brg = pd.read_parquet(BRIDGE).drop(columns=["label", "split"])
    m = m.merge(brg, on="email_key")
    emb, keys = np.load(EMB), np.load(KEYS, allow_pickle=True)
    idx = {k: i for i, k in enumerate(keys)}
    sem = np.zeros((len(m), emb.shape[1]), dtype=np.float32)
    miss = 0
    for i, k in enumerate(m["email_key"].astype(str)):
        j = idx.get(k)
        if j is None:
            miss += 1
        else:
            sem[i] = emb[j]
    if miss > 0.5 * len(m):
        sys.exit(f"{miss}/{len(m)} rows missing in {EMB.name} — re-embed {ENCODER}.")
    beh_cols = [c for c in beh.columns if c != "email_key"]
    return m, sem, m[beh_cols].to_numpy(float)


def oof_scores(X, y, groups, name, state):
    """Pooled OOF LR probabilities averaged over seeds, with progress/ETA and per-seed resume."""
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    X = np.asarray(X, float)
    tag = re.sub(r"[^A-Za-z0-9]+", "_", name)
    acc = np.zeros(len(y))
    for seed in SEEDS:
        # cache key includes feature dimension, so changing the feature set invalidates stale scores
        cf = CACHE / f"{tag}__n{len(y)}__d{X.shape[1]}__s{seed}.npy"
        if cf.exists():
            oof = np.load(cf)
            if len(oof) == len(y):
                acc += oof
                state["done"] += 1
                print(f"[{state['done']}/{state['total']}] {name} seed {seed}: cached", flush=True)
                continue
        t0 = time.time()
        skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        oof = np.zeros(len(y))
        for tr, te in skf.split(X, y, groups):
            clf = make_pipeline(StandardScaler(with_mean=False),
                                LogisticRegression(max_iter=5000, class_weight="balanced"))
            clf.fit(X[tr], y[tr])
            oof[te] = clf.predict_proba(X[te])[:, 1]
        np.save(cf, oof)
        acc += oof
        state["done"] += 1
        el = time.time() - state["t0"]
        eta = el / state["done"] * (state["total"] - state["done"])
        print(f"[{state['done']}/{state['total']}] {name} seed {seed}: {fmt(time.time()-t0)} "
              f"| elapsed {fmt(el)} | ETA {fmt(eta)}", flush=True)
    return acc / len(SEEDS)


def thr_at_fpr(y, s, t=0.01):
    from sklearn.metrics import roc_curve
    fpr, _, thr = roc_curve(y, s)
    ok = np.where(fpr <= t)[0]
    return float(thr[ok[-1]]) if len(ok) else float(thr[0])


def recall_at_fpr(y, s, t):
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(y, s)
    ok = fpr <= t
    return float(tpr[ok].max()) if ok.any() else 0.0


def confusion(y, pred):
    return (int(((pred == 1) & (y == 1)).sum()), int(((pred == 1) & (y == 0)).sum()),
            int(((pred == 0) & (y == 1)).sum()), int(((pred == 0) & (y == 0)).sum()))


def greedy_corr_prune(F, y):
    cl = np.array([abs(np.corrcoef(F[:, i], y)[0, 1]) if np.std(F[:, i]) > 1e-9 else 0.0
                   for i in range(F.shape[1])])
    kept, dropped = [], []
    for i in list(np.argsort(-cl)):
        redundant = any(np.std(F[:, i]) > 1e-9 and np.std(F[:, j]) > 1e-9
                        and abs(np.corrcoef(F[:, i], F[:, j])[0, 1]) > CORR_DROP for j in kept)
        (dropped if redundant else kept).append(i)
    return kept, dropped, cl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", action="store_true", help="ignore and overwrite the resume cache")
    ap.add_argument("--drop-confounds", action="store_true",
                    help="drop days_since_last (target-selection artifact); keep normalized gap_ratio")
    ap.add_argument("--drop", default="", help="comma-separated feature names to also drop")
    a = ap.parse_args()
    drop = set(x.strip() for x in a.drop.split(",") if x.strip())
    if a.drop_confounds:
        drop |= {"days_since_last"}
    CACHE.mkdir(parents=True, exist_ok=True)
    if a.fresh:
        for f in CACHE.glob("*.npy"):
            f.unlink()

    m, sem, beh = load_light()
    afp = ca.ATTACKS.with_name("attacks_filled.parquet")
    af = pd.read_parquet(afp if afp.exists() else ca.ATTACKS)
    pos_map = {f"atk_{i}": str(af.iloc[i]["position"]) for i in range(len(af))}
    position = m["email_key"].map(pos_map).fillna("").to_numpy()

    y = m["label"].to_numpy()
    rec = m["recipient_pid"].astype(str).to_numpy()
    nprior = beh[:, FEATURES.index("n_prior_pair")]
    fc = beh[:, FEATURES.index("first_contact")]
    keep = ((y == 1) & np.isin(position, list(COMPROMISED))) | ((y == 0) & (fc == 0) & (nprior >= 5))

    bridge_cols = [c for c in m.columns if c.startswith("bridge") or c == "n_prior_emb"]
    nonsem_names = [c for c in (list(FEATURES) + bridge_cols) if c not in drop]
    if drop:
        print(f"Dropped features: {sorted(drop)}", flush=True)
    B_full = m.loc[:, nonsem_names].to_numpy(float)
    Sem, B = sem[keep], B_full[keep]
    yk, grp = y[keep], rec[keep]
    print(f"Slice: {int((yk==1).sum())} attacks + {int((yk==0).sum())} established-real negatives.\n",
          flush=True)

    kept, dropped, cl = greedy_corr_prune(B, yk)
    kept_names = [nonsem_names[i] for i in kept]
    drop_names = [nonsem_names[i] for i in dropped]

    sets = {
        "content (semantic)": Sem,
        "MailFusion (full)": np.hstack([Sem, B]),
        "MailFusion (lean, corr-filtered)": np.hstack([Sem, B[:, kept]]),
    }
    state = {"done": 0, "total": len(sets) * len(SEEDS), "t0": time.time()}
    scores = {name: oof_scores(X, yk, grp, name, state) for name, X in sets.items()}

    from sklearn.metrics import roc_auc_score
    thr = {name: thr_at_fpr(yk, s, 0.01) for name, s in scores.items()}
    rows = []
    for name, s in scores.items():
        pred = (s >= thr[name]).astype(int)
        tp, fp, fn, tn = confusion(yk, pred)
        rows.append((name, roc_auc_score(yk, s), recall_at_fpr(yk, s, 0.01),
                     recall_at_fpr(yk, s, 0.001), tp, fp, fn, tn))

    c = scores["content (semantic)"]; f = scores["MailFusion (lean, corr-filtered)"]
    cp = (c >= thr["content (semantic)"]).astype(int); fp_ = (f >= thr["MailFusion (lean, corr-filtered)"]).astype(int)
    atk = yk == 1
    recovered = int((atk & (cp == 0) & (fp_ == 1)).sum())
    lost = int((atk & (cp == 1) & (fp_ == 0)).sum())
    n_atk = int(atk.sum())
    rank = sorted(zip(nonsem_names, cl), key=lambda x: -x[1])

    L = [f"# MailFusion slice analysis (encoder={ENCODER})", "",
         f"Slice: {int((yk==1).sum())} compromised-account attacks vs {int((yk==0).sum())} "
         "established-relationship real emails. LR, recipient-grouped 5-fold, pooled OOF, 5 seeds.",
         "Enron behaviour is injected — validity test is CERT.",
         (f"Dropped features (confound check): {sorted(drop)}" if drop else ""), "",
         "## 1. Metrics + confusion matrix at a 1%FPR budget",
         "| feature set | AUC | r@1%FPR | r@0.1%FPR | TP | FP | FN | TN |",
         "|---|---|---|---|---|---|---|---|"]
    for name, auc, r1, r01, tp, fp, fn, tn in rows:
        L.append(f"| {name} | {auc:.3f} | {r1:.3f} | {r01:.3f} | {tp} | {fp} | {fn} | {tn} |")
    L += ["", "## 2. Incremental catch (lean MailFusion vs content, same 1%FPR budget)",
          f"- BEC recovered by MailFusion that content-only MISSES: **{recovered}/{n_atk} "
          f"({recovered/n_atk:.1%})**",
          f"- Lost (content catches, MailFusion misses): {lost}/{n_atk} ({lost/n_atk:.1%})",
          f"- Net: {recovered - lost}", "",
          "## 3. Correlation-based feature selection",
          f"- Kept ({len(kept_names)}): {kept_names}",
          f"- Dropped redundant (|r|>{CORR_DROP}): {drop_names}", "",
          "## 4. Non-semantic features by |corr with label|", "| feature | |corr| |", "|---|---|"]
    L += [f"| {nm} | {c:.3f} |" for nm, c in rank]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(L) + "\n")
    print("\n" + "\n".join(L))
    print(f"\nSaved -> {OUT}")


if __name__ == "__main__":
    main()
