# src/w3_variance_baseline.py
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer

D, ENC = "data/processed/enron", "minilm"
df  = pd.read_parquet(f"{D}/w3_dataset.parquet")[["email_key","label","body"]]
beh = pd.read_parquet(f"{D}/w3_behavioural.parquet").drop(columns=["label","split"], errors="ignore")
m   = df.merge(beh, on="email_key")
emb = np.load(f"{D}/w3_emb_{ENC}_mo.npy")
keys= np.load(f"{D}/w3_emb_keys_{ENC}_mo.npy", allow_pickle=True).astype(str)
kpos= {k:i for i,k in enumerate(keys)}
m["_ei"]=m["email_key"].astype(str).map(kpos); m=m[m["_ei"].notna()].reset_index(drop=True)
E=emb[m["_ei"].astype(int).to_numpy()]; y=m["label"].to_numpy().astype(int)
B=m[[c for c in beh.columns if c!="email_key"]].to_numpy(float)
bodies=m["body"].astype(str).to_numpy()
print(f"aligned rows={len(y)}  attacks={int(y.sum())}")

def rec(y,s,fpr=0.01):
    neg=np.sort(s[y==0]); thr=neg[max(int((1-fpr)*len(neg))-1,0)]; return float((s[y==1]>=thr).mean())

def run(featfn, seeds=5):
    rs=[]
    for sd in range(seeds):
        oof=np.zeros(len(y))
        for tr,te in StratifiedKFold(5,shuffle=True,random_state=sd).split(np.zeros(len(y)),y):
            Xtr,Xte=featfn(tr,te)
            sc=StandardScaler(with_mean=False).fit(Xtr)
            clf=LogisticRegression(max_iter=2000,class_weight="balanced").fit(sc.transform(Xtr),y[tr])
            oof[te]=clf.predict_proba(sc.transform(Xte))[:,1]
        rs.append(rec(y,oof))
    return np.mean(rs), np.std(rs)

def f_content(tr,te): return E[tr], E[te]
def f_fusion(tr,te):  return np.hstack([E[tr],B[tr]]), np.hstack([E[te],B[te]])
def f_tfidf(tr,te):
    v=TfidfVectorizer(max_features=20000,ngram_range=(1,2),min_df=2).fit(bodies[tr])
    return v.transform(bodies[tr]), v.transform(bodies[te])

for name,fn in [("content (semantic)",f_content),("MailFusion (content+behav)",f_fusion),("TF-IDF surface baseline",f_tfidf)]:
    mu,sd=run(fn); print(f"{name:28s} recall@1%FPR = {mu:.3f} +/- {sd:.3f}")
