#!/usr/bin/env python3
"""Hard-negative test for MailFusion.

Question: when the NEGATIVES are confusable 'money-request' emails (the cases
that look like an attack), can each detector still catch attacks at a 1% false-
positive budget? This is where a bag-of-words model should struggle and a
semantic + behavioural model should hold.

The script first prints how your dataset marks hard negatives. If it finds an
explicit marker in 'source' or 'attack_type', it uses that. If not, it falls
back to a transparent keyword money-request proxy so you still get a number
tonight; paste the output and we match it to your exact H1/H2 set.

Run from the project root:
    python src/w3_tfidf_hardneg.py
"""
import numpy as np, pandas as pd, glob, os, re
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold

D, ENC = "data/processed/enron", "minilm"
ds = pd.read_parquet(f"{D}/w3_dataset.parquet")
print("columns:", list(ds.columns))
for col in ["source", "attack_type", "split"]:
    if col in ds.columns:
        print(f"\n--- {col} by label ---")
        print(ds.groupby("label")[col].value_counts(dropna=False).head(30))
print("\nparquet files:", [os.path.basename(f) for f in glob.glob(f"{D}/*.parquet")])

# ---- align content + behaviour ----
beh = pd.read_parquet(f"{D}/w3_behavioural.parquet").drop(columns=["label", "split"], errors="ignore")
m = ds.merge(beh, on="email_key")
emb = np.load(f"{D}/w3_emb_{ENC}_mo.npy")
keys = np.load(f"{D}/w3_emb_keys_{ENC}_mo.npy", allow_pickle=True).astype(str)
kpos = {k: i for i, k in enumerate(keys)}
m["_ei"] = m["email_key"].astype(str).map(kpos)
m = m[m["_ei"].notna()].reset_index(drop=True)
E = emb[m["_ei"].astype(int).to_numpy()]
y = m["label"].to_numpy().astype(int)
B = m[[c for c in beh.columns if c != "email_key"]].to_numpy(float)
bodies = m["body"].astype(str).to_numpy()

# ---- identify hard negatives ----
HARD = ["hard", "money", "request", "rewrite", "confus", "h1", "h2", "legit"]
hard_idx, how = None, None
for col in ["source", "attack_type"]:
    if col in m.columns:
        v = m[col].astype(str).str.lower()
        sel = (y == 0) & v.apply(lambda s: any(k in s for k in HARD) and s not in ("nan", "none", ""))
        if sel.sum() >= 30:
            hard_idx = np.where(sel.to_numpy())[0]
            how = f"'{col}' marker"
            break
if hard_idx is None:
    pat = re.compile(r"\b(wire|transfer|invoice|payment|routing|gift ?card|funds|"
                     r"remittance|ach|swift|iban|overdue|vendor|bank account|payable)\b", re.I)
    sel = (y == 0) & np.array([bool(pat.search(b)) for b in bodies])
    hard_idx = np.where(sel)[0]
    how = "keyword money-request proxy (NOT your exact H1/H2 set)"

atk_idx = np.where(y == 1)[0]
print(f"\nhard negatives: {len(hard_idx)} via {how};  attacks: {len(atk_idx)}")
if len(hard_idx) < 30:
    raise SystemExit("Too few hard negatives found — paste the breakdown above and I'll target the right column.")

# ---- evaluate: positives = attacks, negatives = hard negatives only ----
idx = np.concatenate([atk_idx, hard_idx])
yy = np.concatenate([np.ones(len(atk_idx)), np.zeros(len(hard_idx))]).astype(int)
F = np.hstack([E, B])


def rec(yv, s, fpr=0.01):
    neg = np.sort(s[yv == 0])
    thr = neg[max(int((1 - fpr) * len(neg)) - 1, 0)]
    return float((s[yv == 1] >= thr).mean())


def cv(feat_fn, scale=True):
    oof = np.zeros(len(idx))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(idx, yy):
        Xtr, Xte = feat_fn(idx[tr], idx[te])
        if scale:
            sc = StandardScaler(with_mean=False).fit(Xtr)
            Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
        oof[te] = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Xtr, yy[tr]).predict_proba(Xte)[:, 1]
    return rec(yy, oof)


def tfidf(a, b):
    v = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=2).fit(bodies[a])
    return v.transform(bodies[a]), v.transform(bodies[b])


r_c = cv(lambda a, b: (E[a], E[b]))
r_f = cv(lambda a, b: (F[a], F[b]))
r_t = cv(tfidf, scale=False)
print(f"\nHARD-NEGATIVE recall@1%FPR:  content={r_c:.3f}  MailFusion={r_f:.3f}  TF-IDF={r_t:.3f}")
print(f"(hard negatives identified by: {how})")
