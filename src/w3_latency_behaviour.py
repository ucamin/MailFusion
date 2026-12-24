# src/w3_latency_behaviour.py — online cost of the behaviour channel
import sys, time, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, "src")
import w3_behavioural as wb

df = pd.read_parquet(wb.DATASET)
df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
if "subject" not in df.columns: df["subject"] = ""

# baselines built ONCE (not part of per-email cost)
ph = wb.PairHistory.load(wb.config.PAIR_INDEX)
prof, recips = wb.sender_profiles()
rset = wb.recipient_sets()

wb.extract(df.head(64), ph, prof, recips, rset)   # warmup

# batched: amortised per-email compute over a 2,000-row slice
sl = df.head(2000).reset_index(drop=True)
t = time.perf_counter(); wb.extract(sl, ph, prof, recips, rset); dt = time.perf_counter()-t
batch_ms = dt/len(sl)*1000
print(f"behaviour batched: {batch_ms:.4f} ms/email over {len(sl)} rows", flush=True)

# online: one email at a time (includes per-call overhead)
single, N, t0 = [], 300, time.time()
for i in range(N):
    row = df.iloc[[i]].reset_index(drop=True)
    s = time.perf_counter(); wb.extract(row, ph, prof, recips, rset); single.append(time.perf_counter()-s)
    if (i+1) % 50 == 0: print(f"  {i+1}/{N}  {time.time()-t0:.0f}s", flush=True)
a = np.array(single)*1000
print(f"behaviour online single: mean {a.mean():.4f} ms  p95 {np.percentile(a,95):.4f}  p99 {np.percentile(a,99):.4f}", flush=True)

# append to the latency table
R = Path("reports"); csv = R/"latency_breakdown.csv"
rows = [("behaviour_batched", batch_ms, batch_ms, batch_ms, batch_ms),
        ("behaviour_online_single", a.mean(), np.percentile(a,50), np.percentile(a,95), np.percentile(a,99))]
add = pd.DataFrame(rows, columns=["stage","mean_ms","p50_ms","p95_ms","p99_ms"])
old = pd.read_csv(csv) if csv.exists() else pd.DataFrame(columns=add.columns)
pd.concat([old, add], ignore_index=True).to_csv(csv, index=False)
print(f"appended -> {csv}", flush=True)
