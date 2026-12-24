"""Week 3, step 4. The bridge feature: pair-conditioned semantic novelty.

For an email from sender s to recipient r at time t, measure how far its embedding is from
the embeddings of the emails s sent r BEFORE t. A compromised-insider BEC message is
semantically novel inside an otherwise-normal relationship -> large bridge distance, even
though behaviour looks normal. This is the feature behaviour alone cannot provide.

Features per row:
  bridge_centroid    cosine distance from the email to the centroid of its pair's past emails
  bridge_knn         mean cosine distance to the k nearest past emails in the pair
  bridge_min         cosine distance to the single nearest past email
  n_prior_emb        how many past pair emails had embeddings (context size)
  bridge_firstcontact 1 if the pair has no embeddable past email (bridge undefined -> sentinel)

Leakage-safe: only pair emails strictly before t are used (PairHistory.as_of).

Run:  python src/w3_bridge.py
Output: w3_bridge.parquet (email_key, label, split, <bridge features>)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
from s5_pair_index import PairHistory  # noqa: E402

DATASET = config.PROC / "w3_dataset.parquet"
EMB = config.PROC / "w3_emb.npy"
KEYS = config.PROC / "w3_emb_keys.npy"
OUT = config.PROC / "w3_bridge.parquet"
K = 5
SENTINEL = 1.0  # max cosine distance for first-contact (no prior) — embeddings are normalised


def load_cache():
    emb = np.load(EMB)
    keys = np.load(KEYS, allow_pickle=True)
    idx = {k: i for i, k in enumerate(keys)}
    return emb, idx


def bridge_row(own_key, s, r, t, ph, emb, idx):
    oi = idx.get(own_key)
    if oi is None:
        return (SENTINEL, SENTINEL, SENTINEL, 0, 1)
    prior_keys, _ = ph.as_of(s, r, t)           # strictly before t
    vecs = [emb[idx[k]] for k in prior_keys if k in idx]
    if not vecs:
        return (SENTINEL, SENTINEL, SENTINEL, 0, 1)
    V = np.vstack(vecs)                          # (m, 384), already L2-normalised
    o = emb[oi]
    sims = V @ o                                 # cosine similarity (normalised)
    dists = 1.0 - sims
    centroid = V.mean(axis=0)
    centroid = centroid / (np.linalg.norm(centroid) + 1e-9)
    cen_dist = float(1.0 - centroid @ o)
    k = min(K, len(dists))
    knn = float(np.sort(dists)[:k].mean())
    return (cen_dist, knn, float(dists.min()), len(vecs), 0)


def main():
    df = pd.read_parquet(DATASET)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    ph = PairHistory.load(config.PAIR_INDEX)
    emb, idx = load_cache()

    from progress import Progress
    bar = Progress(len(df), "Bridge feature", every=2000)
    rows = []
    for key, s, r, t in df[["email_key", "sender_pid", "recipient_pid", "timestamp"]].itertuples(index=False):
        rows.append(bridge_row(key, s, r, t, ph, emb, idx))
        bar.update()
    bar.close()
    feats = pd.DataFrame(rows, columns=["bridge_centroid", "bridge_knn", "bridge_min",
                                        "n_prior_emb", "bridge_firstcontact"])
    out = pd.concat([df[["email_key", "label", "split"]].reset_index(drop=True), feats], axis=1)
    out.to_parquet(OUT, index=False)
    print(f"Bridge features: {len(out):,} rows -> {OUT}")
    have = out[out["bridge_firstcontact"] == 0]
    print("\nBridge distance by label (non-first-contact rows; higher = more novel):")
    print(have.groupby("label")[["bridge_centroid", "bridge_knn", "bridge_min"]].mean().round(3).to_string())
    print(f"\nFirst-contact (no prior embeddings): {out['bridge_firstcontact'].mean():.1%}")


if __name__ == "__main__":
    main()
