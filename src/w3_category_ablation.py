# src/w3_category_ablation.py — align embeddings to behaviour by email_key (as w3_slice_analysis does)
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

D, ENC = "data/processed/enron", "minilm"
df  = pd.read_parquet(f"{D}/w3_dataset.parquet")[["email_key","label"]]
beh = pd.read_parquet(f"{D}/w3_behavioural.parquet").drop(columns=["label","split"], errors="ignore")
m   = df.merge(beh, on="email_key")
emb = np.load(f"{D}/w3_emb_{ENC}_mo.npy")
keys= np.load(f"{D}/w3_emb_keys_{ENC}_mo.npy", allow_pickle=True).astype(str)
kpos= {k:i for i,k in enumerate(keys)}
m["_ei"] = m["email_key"].astype(str).map(kpos)
m   = m[m["_ei"].notna()].reset_index(drop=True)          # keep only emails that were embedded
E   = emb[m["_ei"].astype(int).to_numpy()]                # embeddings aligned to m
y   = m["label"].to_numpy().astype(int)
print(f"aligned rows={len(m)}  attacks={int(y.sum())}")

CATS={
 "temporal":    ["hour_z","off_usual_hours","gap_ratio","log_gap_ratio","send_hour_dev","send_hour","day_of_week","is_weekend"],
 "relationship":["first_contact","n_prior_pair","log_n_prior","new_recipient","new_recipient_frac"],
 "volume":      ["nrec_z","ncc_z","is_sole_recipient","n_recipients","n_cc"],
 "thread":      ["forged_reply","is_reply","is_forward"],
 "subject":     ["subject_len","subject_caps_ratio"],
}
CATS={k:[f for f in v if f in m.columns] for k,v in CATS.items()}
allb=[f for v in CATS.values() for f in v]

def recall_at_fpr(y,s,fpr=0.01):
    neg=np.sort(s[y==0]); thr=neg[max(int((1-fpr)*len(neg))-1,0)]
    return float((s[y==1]>=thr).mean())

def ev(cols):
    Xb=m[cols].to_numpy(dtype=float) if cols else np.empty((len(m),0))
    X=np.hstack([E,Xb]); oof=np.zeros(len(m))
    for tr,te in StratifiedKFold(5,shuffle=True,random_state=0).split(X,y):
        sc=StandardScaler().fit(X[tr])
        clf=LogisticRegression(max_iter=2000,class_weight="balanced").fit(sc.transform(X[tr]),y[tr])
        oof[te]=clf.predict_proba(sc.transform(X[te]))[:,1]
    return recall_at_fpr(y,oof)

content, full = ev([]), ev(allb)
print(f"\ncontent only      recall@1%FPR={content:.3f}")
print(f"content + all 5   recall@1%FPR={full:.3f}   (gain {full-content:+.3f})")
print("\nleave-one-category-out  (change vs full; near 0 => droppable):")
for c in CATS:
    r=ev([f for f in allb if f not in CATS[c]]); print(f"  without {c:13s} {r:.3f}   ({r-full:+.3f})")
print("\neach category alone (content + one):")
for c in CATS:
    r=ev(CATS[c]); print(f"  + {c:13s} {r:.3f}   (gain {r-content:+.3f})")
