"""Week 3, step 5. The model matrix: fusion vs each channel, and the S1 baselines.

Compares feature sets on the detection task, with recall at 1% FPR (primary) and ROC-AUC.
  content (semantic 384-d) | behaviour (10) | bridge (5) | content+behaviour | MailFusion (all)
  + baselines: style_only (topic-neutral stylometry), surface_only (format) -> the S1 gate.

The S1 pre-registered gate: the style_only / surface_only baselines must NOT already solve
the task; MailFusion must beat content-only with significance. If a trivial baseline wins,
the benchmark is contaminated. This is the real gate (the hard stylometric leakage gate was
replaced by this at modelling time).

Evaluation: StratifiedGroupKFold (group = recipient) so a recipient is never in both folds.
Out-of-fold probabilities -> recall@1%FPR and AUC with bootstrap CIs. Fusion vs content-only
recall difference is bootstrapped for significance.

Run:  python src/w3_models.py
Output: reports[/..]/w3_model_matrix.md
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import os  # noqa: E402
import config  # noqa: E402
import w2_leakage_tests as lk  # noqa: E402
from w3_semantic import emb_path, keys_path  # noqa: E402

ENCODER = os.environ.get("MAILFUSION_ENCODER", "minilm")
DATA = config.PROC / "w3_dataset.parquet"
BEHAV = config.PROC / "w3_behavioural.parquet"
BRIDGE = (config.PROC / f"w3_bridge_{ENCODER}.parquet")
if ENCODER == "minilm" and not BRIDGE.exists() and (config.PROC / "w3_bridge.parquet").exists():
    BRIDGE = config.PROC / "w3_bridge.parquet"   # backward-compat with the first minilm run
EMB = emb_path(ENCODER)
KEYS = keys_path(ENCODER)
SEED = config.SEED


def load_matrices():
    df = pd.read_parquet(DATA)
    beh = pd.read_parquet(BEHAV).drop(columns=["label", "split"])
    df = df.drop(columns=[c for c in ["n_recipients", "n_cc"] if c in df.columns])
    m = df.merge(beh, on="email_key")
    has_bridge = BRIDGE.exists()
    if has_bridge:
        brg = pd.read_parquet(BRIDGE).drop(columns=["label", "split"])
        m = m.merge(brg, on="email_key")
        brg_cols = [c for c in brg.columns if c != "email_key"]
    else:
        print(f"  note: {BRIDGE.name} missing (encoder embedded modelling-only); "
              "skipping bridge & fusion sets.")
        brg_cols = []
    # semantic matrix aligned to m — fail loudly if the encoder's cache is missing/mismatched
    if not EMB.exists() or not KEYS.exists():
        sys.exit(f"Embedding cache for encoder '{ENCODER}' not found ({EMB.name}). Embed it first:\n"
                 f"  python src/w3_semantic.py --model {ENCODER} --modeling-only")
    emb = np.load(EMB)
    keys = np.load(KEYS, allow_pickle=True)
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
        sys.exit(f"{miss}/{len(m)} rows have no embedding in {EMB.name} — wrong/stale cache for "
                 f"'{ENCODER}'. Re-embed: python src/w3_semantic.py --model {ENCODER} --modeling-only")
    if miss:
        print(f"  warning: {miss} rows had no embedding (zeros used)")
    beh_cols = [c for c in beh.columns if c != "email_key"]
    style = lk.style_features(m["body"])
    surface = lk.format_features(m["body"]).to_numpy()
    brg_mat = m[brg_cols].to_numpy(float) if brg_cols else np.zeros((len(m), 0))
    return m, sem, m[beh_cols].to_numpy(float), brg_mat, style, surface


def load_scoped(encoder, modeling_only=True):
    """Self-contained loader for the encoder/classifier benchmarks: semantic (from the given
    encoder's cache) + behaviour, aligned to the modelling set. Hard-stops on a bad cache so a
    misaligned/empty embedding can never produce fake numbers. Returns (m, sem, beh)."""
    from w3_semantic import emb_path, keys_path
    d = pd.read_parquet(DATA)
    beh = pd.read_parquet(BEHAV).drop(columns=["label", "split"])
    d = d.drop(columns=[c for c in ["n_recipients", "n_cc"] if c in d.columns])
    m = d.merge(beh, on="email_key")
    ep, kp = emb_path(encoder, modeling_only), keys_path(encoder, modeling_only)
    if not ep.exists() or not kp.exists():
        sys.exit(f"Embed '{encoder}' first:  python src/w3_semantic.py --model {encoder} --modeling-only")
    emb = np.load(ep)
    keys = np.load(kp, allow_pickle=True)
    if len(keys) != len(emb):
        sys.exit(f"{ep.name} ({len(emb)}) and {kp.name} ({len(keys)}) length mismatch — re-embed '{encoder}'.")
    idx = {k: i for i, k in enumerate(keys)}
    # restrict the modelling set to exactly what was embedded (supports negative subsampling)
    m = m[m["email_key"].astype(str).isin(set(idx))].reset_index(drop=True)
    if m["label"].sum() == 0 or (m["label"] == 0).sum() == 0:
        sys.exit(f"embedded subset for '{encoder}' is missing one class — re-embed without over-sampling.")
    sem = np.zeros((len(m), emb.shape[1]), dtype=np.float32)
    for i, k in enumerate(m["email_key"].astype(str)):
        sem[i] = emb[idx[k]]
    if float(sem.std()) < 1e-8:
        sys.exit(f"semantic matrix is ~constant for '{encoder}' — corrupt cache. Re-embed.")
    beh_cols = [c for c in beh.columns if c != "email_key"]
    return m, sem, m[beh_cols].to_numpy(float)


def recall_at_fpr(y, p, fpr_target=0.01):
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(y, p)
    ok = fpr <= fpr_target
    return float(tpr[ok].max()) if ok.any() else 0.0


def eval_set(X, y, groups, seed=SEED, n_boot=300):
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score
    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    results = {}
    for name, clf in [
        ("logreg", make_pipeline(StandardScaler(with_mean=False),
                                 LogisticRegression(max_iter=3000, class_weight="balanced"))),
        ("histgbm", HistGradientBoostingClassifier(random_state=seed, class_weight="balanced")),
    ]:
        oof = np.zeros(len(y))
        for tr, te in skf.split(X, y, groups):
            clf.fit(X[tr], y[tr])
            oof[te] = clf.predict_proba(X[te])[:, 1]
        auc = roc_auc_score(y, oof)
        rec = recall_at_fpr(y, oof)
        rng = np.random.default_rng(seed)
        boots = []
        for _ in range(n_boot):
            b = rng.choice(len(y), len(y), replace=True)
            if len(np.unique(y[b])) == 2:
                boots.append(recall_at_fpr(y[b], oof[b]))
        lo, hi = np.percentile(boots, [2.5, 97.5]) if boots else (0, 0)
        results[name] = {"auc": auc, "recall@1%fpr": rec, "ci": (lo, hi), "oof": oof}
    return results


def main():
    m, sem, beh, brg, style, surface = load_matrices()
    y = m["label"].to_numpy()
    groups = m["recipient_pid"].astype(str).to_numpy()
    print(f"Rows: {len(y):,}  attacks: {int(y.sum()):,}  prevalence: {y.mean():.3%}")

    sets = {
        "style_only (baseline)": np.asarray(style, float),
        "surface_only (baseline)": surface,
        "behaviour": beh,
        "content (semantic)": sem,
        "content+behaviour": np.hstack([sem, beh]),
    }
    if brg.shape[1] > 0:
        sets["bridge"] = brg
        sets["MailFusion (all)"] = np.hstack([sem, beh, brg])
    rows, oofs = [], {}
    for name, X in sets.items():
        X = np.asarray(X, dtype=float)
        res = eval_set(X, y, groups)
        for model, r in res.items():
            rows.append((name, model, r["auc"], r["recall@1%fpr"], r["ci"][0], r["ci"][1]))
        oofs[name] = res["histgbm"]["oof"]
    tab = pd.DataFrame(rows, columns=["feature_set", "model", "AUC", "recall@1%FPR", "ci_lo", "ci_hi"])

    lines = [f"# MailFusion model matrix (Enron pilot) — encoder: {ENCODER}", "",
             f"Rows {len(y):,}, attacks {int(y.sum()):,}, prevalence {y.mean():.3%}.",
             "Metric: recall at 1% FPR (out-of-fold, StratifiedGroupKFold by recipient).", "",
             tab.round(3).to_string(index=False), ""]
    if "MailFusion (all)" in oofs:
        rng = np.random.default_rng(SEED)
        diffs = []
        fo, co = oofs["MailFusion (all)"], oofs["content (semantic)"]
        for _ in range(2000):
            b = rng.choice(len(y), len(y), replace=True)
            if len(np.unique(y[b])) == 2:
                diffs.append(recall_at_fpr(y[b], fo[b]) - recall_at_fpr(y[b], co[b]))
        dlo, dhi = np.percentile(diffs, [2.5, 97.5])
        lines += ["## MailFusion vs content-only (recall@1%FPR, bootstrap)",
                  f"- difference = {float(np.mean(diffs)):+.3f}  (95% CI {dlo:+.3f} to {dhi:+.3f})",
                  f"- {'SIGNIFICANT (CI excludes 0)' if dlo > 0 else 'not significant'}", ""]
    lines += ["## S1 gate",
              "- Pass if style_only and surface_only recall@1%FPR are LOW (do not solve the task).",
              "- Pass if MailFusion beats content-only significantly (above)."]
    config.REPORTS.mkdir(parents=True, exist_ok=True)
    (config.REPORTS / "w3_model_matrix.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
