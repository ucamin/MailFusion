# src/w3_latency_breakdown.py — per-stage latency with p50/p95/p99
import time, numpy as np, pandas as pd
from pathlib import Path
D = Path("data/processed/enron"); R = Path("reports"); R.mkdir(exist_ok=True)

def pct(xs):
    a = np.array(xs) * 1000.0  # ms
    return a.mean(), np.percentile(a,50), np.percentile(a,95), np.percentile(a,99)

df = pd.read_parquet(D/"w3_dataset.parquet")
bodies = df["body"].astype(str).tolist()[:600]        # adjust column name if not 'body'
rows = []

# Stage 1: semantic encoder — online (batch=1) vs batched
from sentence_transformers import SentenceTransformer
enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
enc.encode(bodies[:16], batch_size=16, show_progress_bar=False)   # warmup
single, N, t0 = [], 500, time.time()
for i, b in enumerate(bodies[:N]):
    s = time.perf_counter(); enc.encode([b], batch_size=1, show_progress_bar=False); single.append(time.perf_counter()-s)
    if (i+1) % 50 == 0:
        el = time.time()-t0; print(f"  encode {i+1}/{N}  {el:.0f}s  ETA {el/(i+1)*(N-i-1):.0f}s", flush=True)
em = pct(single); rows.append(("encoder_online_single", *em))
s = time.perf_counter(); enc.encode(bodies[:512], batch_size=128, show_progress_bar=False); batch_ms = (time.perf_counter()-s)/512*1000
print(f"Encoder: online {em[0]:.1f} ms (p95 {em[2]:.1f}) | batched(128) {batch_ms:.2f} ms/email", flush=True)

# Stage 2: fusion + classifier head (timing only — fit quality irrelevant)
from sklearn.linear_model import LogisticRegression
emb = np.load(D/"w3_emb_minilm_mo.npy"); beh = pd.read_parquet(D/"w3_behavioural.parquet")
FEATURES = [c for c in beh.columns if c not in ("label","email_key","split","body")]  # adjust if needed
m = min(len(emb), len(beh))
X = np.hstack([emb[:m], beh[FEATURES].to_numpy()[:m]]); yq = np.arange(m) % 2
clf = LogisticRegression(max_iter=200).fit(X, yq)
hi = [ (lambda s: (clf.predict_proba(X[i:i+1]), time.perf_counter()-s)[1])(time.perf_counter()) for i in range(500) ]
hm = pct(hi); rows.append(("fusion_head_single", *hm))
print(f"Fusion+head: {hm[0]:.4f} ms (p95 {hm[2]:.4f})", flush=True)

# Stage 3: behaviour feature computation (online) — needs your builder:
# tell me the function in w3_behavioural that computes the 24 features for ONE email
# given the as-of baselines, and I'll add its timing here.

pd.DataFrame(rows, columns=["stage","mean_ms","p50_ms","p95_ms","p99_ms"]).to_csv(R/"latency_breakdown.csv", index=False)
print(f"End-to-end online (encoder + head): ~{em[0]+hm[0]:.1f} ms/email -> reports/latency_breakdown.csv")
