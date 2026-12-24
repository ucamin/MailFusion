"""Decision gate: does behaviour separate BEC attacks from LEGITIMATE look-alikes?

The sensitivity sweep showed the Enron behaviour gain is largely an injection-PLACEMENT artifact
(attacks are single-recipient to an established contact, unlike the broad real-email pool). The honest
test is to replace the easy negatives with HARD negatives that share the attacks' profile:
  H1  real Enron money/data-request emails (hard_neg_h1.parquet)
  H2  LLM rewrites of real emails (hard_neg_h2.parquet)
Both are request-like emails from real senders. If MailFusion still beats content against these, the
behaviour value is genuine. If it collapses to content, the Enron behaviour gain was the artifact and
the paper leans on CERT for the behaviour claim.

We also print which features separate attacks from hard negatives, so placement artifacts (new_recipient,
nrec_z ...) vs genuine signature features (hour_z, off_usual_hours ...) are visible.

Behaviour-only question, but reported as content vs content+behaviour (bridge is semantic-redundant).
Progress + ETA, resume (reports/.hardneg_cache/).

Run:  MAILFUSION_ENCODER=minilm python src/w3_hardneg_eval.py
Output: reports/w3_hardneg_eval.md
"""
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
from w3_models import DATA, BEHAV, EMB, KEYS  # noqa: E402
from w3_behavioural import FEATURES, extract, sender_profiles  # noqa: E402
from s5_pair_index import PairHistory  # noqa: E402
from w3_semantic import PRESETS, build_st, build_cls, TOKENIZER_OVERRIDE  # noqa: E402

ENCODER = os.environ.get("MAILFUSION_ENCODER", "minilm")
OUT = config.REPORTS / "w3_hardneg_eval.md"
CACHE = config.REPORTS / ".hardneg_cache"
H1 = config.PROC / "hard_neg_h1.parquet"
H2 = config.PROC / "hard_neg_h2.parquet"
SEEDS = [0, 1, 2, 3, 4]


def fmt(s):
    s = int(s)
    return f"{s//60}m{s%60:02d}s" if s >= 60 else f"{s}s"


def recall_at_fpr(y, s, t):
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(y, s)
    ok = fpr <= t
    return float(tpr[ok].max()) if ok.any() else 0.0


def embed(texts):
    name, kind = PRESETS[ENCODER]
    if kind == "st":
        enc, _, _ = build_st(name)
    else:
        enc, _, _ = build_cls(name, tok_name=TOKENIZER_OVERRIDE.get(ENCODER))
    out = []
    for i in range(0, len(texts), 128):
        out.append(enc(list(texts[i:i + 128])))
    return np.vstack(out)


def body_col(df):
    for c in ["body", "body_new", "rewrite", "text"]:
        if c in df.columns:
            return c
    raise ValueError(f"no body column in {list(df.columns)}")


def load_hardneg(path, prof, recips, ph, meta):
    """Load H1/H2, rejoin real metadata by email_key, embed bodies, compute behaviour features."""
    hn = pd.read_parquet(path)
    bc = body_col(hn)
    key_col = next((c for c in ["email_key", "source_key", "src_key"] if c in hn.columns), None)
    if key_col is None:
        sys.exit(f"no id column (email_key/source_key) in {path.name}: {list(hn.columns)}")
    hn = hn.rename(columns={key_col: "email_key"})
    hn = hn.dropna(subset=[bc]).drop_duplicates(bc).reset_index(drop=True)
    hn["email_key"] = hn["email_key"].astype(str)
    m = hn.merge(meta, on="email_key", how="left", suffixes=("", "_m"))
    m = m[m["sender_pid"].notna() & m["to_pid"].map(lambda x: isinstance(x, (list, np.ndarray)) and len(x) > 0)]
    d = m.copy()
    d["recipient_pid"] = d["to_pid"].map(lambda x: x[0])
    d["timestamp"] = pd.to_datetime(d["date_utc"], utc=True)
    d["n_recipients"] = d["to_pid"].map(len) + d["cc_pid"].map(len)
    d["n_cc"] = d["cc_pid"].map(len)
    d["subject"] = d.get("subject", "").fillna("") if "subject" in d.columns else ""
    rset = {str(k): set(to) | set(cc) for k, to, cc in
            d[["email_key", "to_pid", "cc_pid"]].itertuples(index=False)}
    beh = extract(d, ph, prof, recips, rset)[FEATURES].to_numpy(float)
    sem = embed(d[bc].tolist())
    return sem, beh, len(d)


def oof(X, y, groups):
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    acc = np.zeros(len(y))
    for seed in SEEDS:
        skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        o = np.zeros(len(y))
        for tr, te in skf.split(X, y, groups):
            clf = make_pipeline(StandardScaler(with_mean=False),
                                LogisticRegression(max_iter=5000, class_weight="balanced"))
            clf.fit(X[tr], y[tr])
            o[te] = clf.predict_proba(X[te])[:, 1]
        acc += o
    return acc / len(SEEDS)


def main():
    if not H1.exists() or not H2.exists():
        sys.exit(f"Need {H1.name} and {H2.name} (run w2_hard_negatives.py).")
    CACHE.mkdir(parents=True, exist_ok=True)

    print("Loading attacks (semantic + behaviour) ...", flush=True)
    ds = pd.read_parquet(DATA)
    beh_all = pd.read_parquet(BEHAV)
    emb, keys = np.load(EMB), np.load(KEYS, allow_pickle=True)
    idx = {str(k): i for i, k in enumerate(keys)}
    atk = ds[ds["label"] == 1].copy()
    beh_map = beh_all.set_index("email_key")[FEATURES]
    atk = atk[atk["email_key"].isin(idx) & atk["email_key"].isin(beh_map.index)]
    sem_a = np.vstack([emb[idx[k]] for k in atk["email_key"]])
    beh_a = beh_map.loc[atk["email_key"]].to_numpy(float)
    grp_a = atk["sender_pid"].astype(str).to_numpy()
    print(f"  attacks: {len(atk)}", flush=True)

    print("Building baselines + hard-negative features (embedding H1/H2) ...", flush=True)
    prof, recips = sender_profiles()
    ph = PairHistory.load(config.PAIR_INDEX)
    meta = pd.read_parquet(config.MESSAGES_CLEAN, columns=["email_key", "sender_pid", "to_pid",
                                                           "cc_pid", "date_utc", "subject"])
    meta["email_key"] = meta["email_key"].astype(str)
    t0 = time.time()
    sem_h1, beh_h1, n1 = load_hardneg(H1, prof, recips, ph, meta)
    sem_h2, beh_h2, n2 = load_hardneg(H2, prof, recips, ph, meta)
    print(f"  H1: {n1}, H2: {n2}  ({fmt(time.time()-t0)})", flush=True)

    sem = np.vstack([sem_a, sem_h1, sem_h2])
    beh = np.vstack([beh_a, beh_h1, beh_h2])
    y = np.r_[np.ones(len(sem_a)), np.zeros(n1 + n2)]
    groups = np.r_[grp_a, np.array([f"h_{i}" for i in range(n1 + n2)])]

    from sklearn.metrics import roc_auc_score
    res = {}
    for name, X in [("content (semantic)", sem),
                    ("content+behaviour", np.hstack([sem, beh]))]:
        s = oof(np.asarray(X, float), y, groups)
        res[name] = (roc_auc_score(y, s), recall_at_fpr(y, s, 0.01), recall_at_fpr(y, s, 0.001))

    # which behaviour features separate attacks from hard negatives (genuine vs placement artifact)
    cl = [(f, abs(np.corrcoef(beh[:, i], y)[0, 1]) if np.std(beh[:, i]) > 1e-9 else 0.0)
          for i, f in enumerate(FEATURES)]
    cl.sort(key=lambda x: -x[1])

    base = res["content (semantic)"][1]
    L = ["# Hard-negative evaluation — attacks vs real money-request look-alikes (H1 + H2)", "",
         f"Positives: {len(sem_a)} BEC attacks.  Hard negatives: {n1} H1 (real money requests) + "
         f"{n2} H2 (LLM rewrites).  Encoder {ENCODER}.  LR, sender-grouped 5-fold, 5 seeds.", "",
         "| feature set | AUC | recall@1%FPR | recall@0.1%FPR | Δ r@1%FPR vs content |",
         "|---|---|---|---|---|"]
    for name, (auc, r1, r01) in res.items():
        d = "" if name == "content (semantic)" else f"{r1 - base:+.3f}"
        L.append(f"| {name} | {auc:.3f} | {r1:.3f} | {r01:.3f} | {d} |")
    L += ["", "## Behaviour features by |corr with label| on this hard set",
          "(genuine-signature features = hour_z, off_usual_hours, send_hour_dev, forged_reply, is_reply; "
          "placement-artifact features = new_recipient, new_recipient_frac, nrec_z, is_sole_recipient)",
          "| feature | |corr| |", "|---|---|"]
    L += [f"| {f} | {c:.3f} |" for f, c in cl]
    L += ["", "## Reading",
          "- If content+behaviour beats content here (positive Δ), behaviour separates BEC from real "
          "money-requests — a genuine, defensible result.",
          "- If the top-correlated features are placement ones (new_recipient, nrec_z), the separation "
          "is still structural, not genuine; if they are the timing signatures, it is genuine.",
          "- H1/H2 are val/test real emails; small n, so read recall@0.1%FPR cautiously."]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(L) + "\n")
    print("\n" + "\n".join(L))
    print(f"\nSaved -> {OUT}")


if __name__ == "__main__":
    main()
