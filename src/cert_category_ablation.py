# src/cert_category_ablation.py — behaviour-only category ablation on CERT (real insiders)
import sys, numpy as np
sys.path.insert(0, "src")
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from w3_behavioural import FEATURES
from cert_validate_behaviour import CACHE

POS = "exact"
Fpos = np.load(CACHE / f"feat_pos_{POS}.npy")
Fbtr = np.load(CACHE / f"feat_btr_{POS}.npy")
Fbte = np.load(CACHE / f"feat_bte_{POS}.npy")
X = np.vstack([Fpos, Fbtr, Fbte])
y = np.r_[np.ones(len(Fpos)), np.zeros(len(Fbtr) + len(Fbte))].astype(int)
print(f"CERT behaviour matrix {X.shape}  insiders={int(y.sum())}")

idx = {f: i for i, f in enumerate(FEATURES)}
CATS = {
 "temporal":    ["hour_z","off_usual_hours","gap_ratio","log_gap_ratio","send_hour_dev","send_hour","day_of_week","is_weekend"],
 "relationship":["first_contact","n_prior_pair","log_n_prior","new_recipient","new_recipient_frac"],
 "volume":      ["nrec_z","ncc_z","is_sole_recipient","n_recipients","n_cc"],
 "thread":      ["forged_reply","is_reply","is_forward"],
 "subject":     ["subject_len","subject_caps_ratio"],      # inert on CERT (no subjects)
}
CATS = {k: [idx[f] for f in v if f in idx] for k, v in CATS.items()}
allc = [c for v in CATS.values() for c in v]

def recall_at_fpr(y, s, fpr=0.01):
    neg = np.sort(s[y==0]); thr = neg[max(int((1-fpr)*len(neg))-1, 0)]
    return float((s[y==1] >= thr).mean())

def ev(cols):
    Xc = X[:, cols] if cols else np.empty((len(X), 0)); oof = np.zeros(len(X))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(Xc, y):
        sc = StandardScaler().fit(Xc[tr])
        clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(Xc[tr]), y[tr])
        oof[te] = clf.predict_proba(sc.transform(Xc[te]))[:, 1]
    return recall_at_fpr(y, oof)

full = ev(allc)
print(f"\nall behaviour     recall@1%FPR={full:.3f}")
print("\nleave-one-category-out (change vs full):")
for c in CATS:
    r = ev([i for i in allc if i not in CATS[c]]); print(f"  without {c:13s} {r:.3f}   ({r-full:+.3f})")
print("\neach category alone:")
for c in CATS:
    r = ev(CATS[c]) if CATS[c] else 0.0; print(f"  {c:13s} {r:.3f}")
