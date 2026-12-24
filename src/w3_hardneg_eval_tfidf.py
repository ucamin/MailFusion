"""Hard-negative evaluation WITH a TF-IDF lexical baseline added.

Same protocol as w3_hardneg_eval.py (sender-grouped 5-fold, 5 seeds, recall@1%FPR
on attacks vs H1+H2 hard negatives), but it also runs a TF-IDF bag-of-words model
on the same bodies, so you get content / content+behaviour / TF-IDF side by side.
This answers "why not just TF-IDF?" on the confusable cases.

Writes a separate report (reports/w3_hardneg_tfidf.md) so your original is untouched.

Run:  MAILFUSION_ENCODER=minilm python src/w3_hardneg_eval_tfidf.py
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
OUT = config.REPORTS / "w3_hardneg_tfidf.md"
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
    """Load H1/H2, rejoin real metadata by email_key, embed bodies, compute behaviour features.
    Also returns the body text so the TF-IDF baseline can use it."""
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
    bodies = d[bc].astype(str).tolist()
    sem = embed(bodies)
    return sem, beh, bodies, len(d)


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


def oof_tfidf(bodies, y, groups):
    """Same CV protocol, but fit a TF-IDF vectorizer on the train fold only."""
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.linear_model import LogisticRegression
    from sklearn.feature_extraction.text import TfidfVectorizer
    bodies = np.asarray(bodies, dtype=object)
    acc = np.zeros(len(y))
    for seed in SEEDS:
        skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        o = np.zeros(len(y))
        for tr, te in skf.split(np.zeros(len(y)), y, groups):
            vec = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=2)
            Xtr = vec.fit_transform(bodies[tr])
            Xte = vec.transform(bodies[te])
            clf = LogisticRegression(max_iter=5000, class_weight="balanced")
            clf.fit(Xtr, y[tr])
            o[te] = clf.predict_proba(Xte)[:, 1]
        acc += o
    return acc / len(SEEDS)


def main():
    if not H1.exists() or not H2.exists():
        sys.exit(f"Need {H1.name} and {H2.name} (run w2_hard_negatives.py).")
    CACHE.mkdir(parents=True, exist_ok=True)

    print("Loading attacks (semantic + behaviour + body) ...", flush=True)
    ds = pd.read_parquet(DATA)
    beh_all = pd.read_parquet(BEHAV)
    emb, keys = np.load(EMB), np.load(KEYS, allow_pickle=True)
    idx = {str(k): i for i, k in enumerate(keys)}
    atk = ds[ds["label"] == 1].copy()
    atk["email_key"] = atk["email_key"].astype(str)
    beh_map = beh_all.set_index("email_key")[FEATURES]
    atk = atk[atk["email_key"].isin(idx) & atk["email_key"].isin(beh_map.index)]
    sem_a = np.vstack([emb[idx[k]] for k in atk["email_key"]])
    beh_a = beh_map.loc[atk["email_key"]].to_numpy(float)
    body_a = atk[body_col(atk)].astype(str).tolist()
    grp_a = atk["sender_pid"].astype(str).to_numpy()
    print(f"  attacks: {len(atk)}", flush=True)

    print("Building baselines + hard-negative features (embedding H1/H2) ...", flush=True)
    prof, recips = sender_profiles()
    ph = PairHistory.load(config.PAIR_INDEX)
    meta = pd.read_parquet(config.MESSAGES_CLEAN, columns=["email_key", "sender_pid", "to_pid",
                                                           "cc_pid", "date_utc", "subject"])
    meta["email_key"] = meta["email_key"].astype(str)
    t0 = time.time()
    sem_h1, beh_h1, body_h1, n1 = load_hardneg(H1, prof, recips, ph, meta)
    sem_h2, beh_h2, body_h2, n2 = load_hardneg(H2, prof, recips, ph, meta)
    print(f"  H1: {n1}, H2: {n2}  ({fmt(time.time()-t0)})", flush=True)

    sem = np.vstack([sem_a, sem_h1, sem_h2])
    beh = np.vstack([beh_a, beh_h1, beh_h2])
    bodies = list(body_a) + list(body_h1) + list(body_h2)
    y = np.r_[np.ones(len(sem_a)), np.zeros(n1 + n2)]
    groups = np.r_[grp_a, np.array([f"h_{i}" for i in range(n1 + n2)])]

    from sklearn.metrics import roc_auc_score
    res = {}
    for name, X in [("content (semantic)", sem),
                    ("content+behaviour", np.hstack([sem, beh]))]:
        s = oof(np.asarray(X, float), y, groups)
        res[name] = (roc_auc_score(y, s), recall_at_fpr(y, s, 0.01), recall_at_fpr(y, s, 0.001))
    s_tf = oof_tfidf(bodies, y, groups)
    res["TF-IDF (lexical)"] = (roc_auc_score(y, s_tf), recall_at_fpr(y, s_tf, 0.01), recall_at_fpr(y, s_tf, 0.001))

    base = res["content (semantic)"][1]
    L = ["# Hard-negative evaluation with TF-IDF baseline — attacks vs real money-request look-alikes (H1 + H2)", "",
         f"Positives: {len(sem_a)} BEC attacks.  Hard negatives: {n1} H1 (real money requests) + "
         f"{n2} H2 (LLM rewrites).  Encoder {ENCODER}.  LR, sender-grouped 5-fold, 5 seeds.", "",
         "| feature set | AUC | recall@1%FPR | recall@0.1%FPR | Δ r@1%FPR vs content |",
         "|---|---|---|---|---|"]
    for name, (auc, r1, r01) in res.items():
        d = "" if name == "content (semantic)" else f"{r1 - base:+.3f}"
        L.append(f"| {name} | {auc:.3f} | {r1:.3f} | {r01:.3f} | {d} |")
    L += ["", "## Reading",
          "- If content+behaviour and the semantic model beat TF-IDF here, the lexical baseline "
          "fails on confusable cases and MailFusion's semantic+behaviour design is justified.",
          "- If TF-IDF matches them here too, the honest paper leans on deployability and the "
          "behaviour contribution, not on beating lexical features.",
          "- H1/H2 are val/test real emails; small n, so read recall@0.1%FPR cautiously."]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(L) + "\n")
    print("\n" + "\n".join(L))
    print(f"\nSaved -> {OUT}")


if __name__ == "__main__":
    main()
