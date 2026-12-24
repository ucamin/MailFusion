#!/usr/bin/env python3
"""TF-IDF cross-generator confirmation for MailFusion.

Runs leave-one-generator-out: train on all-but-one generator's attacks (plus
negatives), test on the held-out generator. Reports recall@1%FPR for the
semantic channel, full MailFusion, and a TF-IDF lexical baseline, so the three
are directly comparable.

Run from the mailfusion project root:
    python src/w3_tfidf_crossgen.py
"""
import numpy as np, pandas as pd, glob, os
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer

D, ENC = "data/processed/enron", "minilm"
ds = pd.read_parquet(f"{D}/w3_dataset.parquet")
print("w3_dataset columns:", list(ds.columns))

# generator label per attack (real emails have NaN here)
GEN = ["generator_model", "generator", "gen", "llm", "llm_model",
       "attack_generator", "family", "attack_type"]
gen_col = next((c for c in GEN if c in ds.columns), None)
gen_map = ds.set_index("email_key")[gen_col] if gen_col else None
if gen_map is None:
    for f in sorted(glob.glob(f"{D}/*attack*.parquet")) + sorted(glob.glob(f"{D}/*.parquet")):
        try:
            cols = pd.read_parquet(f).columns
        except Exception:
            continue
        hit = next((c for c in GEN if c in cols), None)
        if hit and "email_key" in cols:
            print(f"generator column '{hit}' in {os.path.basename(f)}")
            gen_map = pd.read_parquet(f, columns=["email_key", hit]).set_index("email_key")[hit]
            gen_col = hit
            break
if gen_map is None:
    raise SystemExit("No generator column found. Columns printed above.")
print(f"using generator column: {gen_col}")

beh = pd.read_parquet(f"{D}/w3_behavioural.parquet").drop(columns=["label", "split"], errors="ignore")
m = ds[["email_key", "label", "body"]].merge(beh, on="email_key")
emb = np.load(f"{D}/w3_emb_{ENC}_mo.npy")
keys = np.load(f"{D}/w3_emb_keys_{ENC}_mo.npy", allow_pickle=True).astype(str)
kpos = {k: i for i, k in enumerate(keys)}
m["_ei"] = m["email_key"].astype(str).map(kpos)
m = m[m["_ei"].notna()].reset_index(drop=True)
E = emb[m["_ei"].astype(int).to_numpy()]
y = m["label"].to_numpy().astype(int)
B = m[[c for c in beh.columns if c != "email_key"]].to_numpy(float)
bodies = m["body"].astype(str).to_numpy()
gens = m["email_key"].astype(str).map(gen_map.astype(str)).to_numpy()

atk = sorted(set(gens[y == 1]) - {"nan", "None", ""})
print(f"\naligned rows={len(y)} attacks={int(y.sum())} generators={atk}")
for g in atk:
    print(f"  {g}: {int(((y == 1) & (gens == g)).sum())} attacks")
if len(atk) < 2:
    raise SystemExit("Need at least 2 generators for a leave-one-generator-out test.")


def rec(yy, s, fpr=0.01):
    neg = np.sort(s[yy == 0])
    thr = neg[max(int((1 - fpr) * len(neg)) - 1, 0)]
    return float((s[yy == 1] >= thr).mean())


def fit(Xtr, Xte, ytr, yte, scale=True):
    if scale:
        sc = StandardScaler(with_mean=False).fit(Xtr)
        Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(Xtr, ytr)
    return rec(yte, clf.predict_proba(Xte)[:, 1])


rng = np.random.RandomState(0)
neg = np.where(y == 0)[0]
rng.shuffle(neg)
ntr, nte = neg[:len(neg) // 2], neg[len(neg) // 2:]
F = np.hstack([E, B])
out = []
for g in atk:
    tr = np.concatenate([ntr, np.where((y == 1) & (gens != g))[0]])
    te = np.concatenate([nte, np.where((y == 1) & (gens == g))[0]])
    rc = fit(E[tr], E[te], y[tr], y[te])
    rf = fit(F[tr], F[te], y[tr], y[te])
    v = TfidfVectorizer(max_features=20000, ngram_range=(1, 2), min_df=2).fit(bodies[tr])
    rt = fit(v.transform(bodies[tr]), v.transform(bodies[te]), y[tr], y[te], scale=False)
    print(f"held-out {g:16s} content={rc:.3f}  MailFusion={rf:.3f}  TF-IDF={rt:.3f}")
    out.append((rc, rf, rt))
a = np.array(out)
print(f"\nMEAN  content={a[:,0].mean():.3f}  MailFusion={a[:,1].mean():.3f}  TF-IDF={a[:,2].mean():.3f}")
