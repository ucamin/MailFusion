"""Robustness: is the Enron fusion gain an artifact of the injection-signature strength?

For each signature scale (0 = no signatures ... up), re-sign the attacks, rebuild the dataset and
behaviour features, and measure the MailFusion-vs-content gain on the compromised-account slice.
A gain that appears only at one tuning is fragile; a gain that holds across a range (and a zero point
that shows the floor) is defensible. Pair with the CERT real-data result.

Chain per scale (no Ollama needed — signatures only post-process metadata):
  w2_attack_signatures --scale S  ->  w3_build_dataset  ->  w3_behavioural  ->  slice gain (here)

Live progress + ETA, and resume (reports/signature_sensitivity.csv; a cached scale is skipped,
chain included). Restores the default (scale 1.0) state at the end.

Run:  MAILFUSION_ENCODER=minilm python src/w3_signature_sensitivity.py
      ... --scales 0,0.5,1,1.5,2
Output: reports/signature_sensitivity.csv, .md, .png
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
import config  # noqa: E402
import config_attacks as ca  # noqa: E402
from w3_models import DATA, BEHAV, BRIDGE, EMB, KEYS  # noqa: E402
from w3_behavioural import FEATURES  # noqa: E402

PY = sys.executable
ENV = {**os.environ, "MAILFUSION_ENCODER": os.environ.get("MAILFUSION_ENCODER", "minilm")}
OUT_CSV = config.REPORTS / "signature_sensitivity.csv"
OUT_MD = config.REPORTS / "signature_sensitivity.md"
OUT_PNG = config.REPORTS / "signature_sensitivity.png"
COMPROMISED = {"P2_compromised", "P3_thread_hijack"}
SEEDS = [0, 1, 2]


def fmt(s):
    s = int(s)
    return f"{s//3600}h{(s%3600)//60:02d}m" if s >= 3600 else (f"{s//60}m{s%60:02d}s" if s >= 60 else f"{s}s")


def sh(script, *args):
    r = subprocess.run([PY, str(SRC / script), *args], env=ENV)
    if r.returncode != 0:
        raise RuntimeError(f"{script} failed (exit {r.returncode})")


def light_load():
    df = pd.read_parquet(DATA)
    beh = pd.read_parquet(BEHAV).drop(columns=["label", "split"])
    df = df.drop(columns=[c for c in ["n_recipients", "n_cc"] if c in df.columns])
    m = df.merge(beh, on="email_key").merge(
        pd.read_parquet(BRIDGE).drop(columns=["label", "split"]), on="email_key")
    emb, keys = np.load(EMB), np.load(KEYS, allow_pickle=True)
    idx = {k: i for i, k in enumerate(keys)}
    sem = np.zeros((len(m), emb.shape[1]), dtype=np.float32)
    for i, k in enumerate(m["email_key"].astype(str)):
        j = idx.get(k)
        if j is not None:
            sem[i] = emb[j]
    bridge_cols = [c for c in m.columns if c.startswith("bridge") or c == "n_prior_emb"]
    beh_cols = [c for c in FEATURES if c in m.columns]
    return m, sem, m[beh_cols].to_numpy(float), m[bridge_cols].to_numpy(float)


def recall_at_fpr(y, s, t):
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(y, s)
    ok = fpr <= t
    return float(tpr[ok].max()) if ok.any() else 0.0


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


def slice_gain():
    m, sem, beh, brg = light_load()
    af = pd.read_parquet(ca.ATTACKS.with_name("attacks_filled.parquet"))
    pos_map = {f"atk_{i}": str(af.iloc[i]["position"]) for i in range(len(af))}
    position = m["email_key"].map(pos_map).fillna("").to_numpy()
    y = m["label"].to_numpy()
    rec = m["recipient_pid"].astype(str).to_numpy()
    nprior = beh[:, FEATURES.index("n_prior_pair")]
    fc = beh[:, FEATURES.index("first_contact")]
    keep = ((y == 1) & np.isin(position, list(COMPROMISED))) | ((y == 0) & (fc == 0) & (nprior >= 5))
    S = lambda X: np.asarray(X, float)[keep]  # noqa: E731
    yk, grp = y[keep], rec[keep]
    cs = oof(S(sem), yk, grp)
    ms = oof(np.hstack([S(sem), S(beh), S(brg)]), yk, grp)
    # incremental catch at content's 1%FPR budget each
    from sklearn.metrics import roc_curve
    def thr(s):
        fpr, _, t = roc_curve(yk, s); ok = np.where(fpr <= 0.01)[0]
        return t[ok[-1]] if len(ok) else t[0]
    cp, mp = (cs >= thr(cs)).astype(int), (ms >= thr(ms)).astype(int)
    atk = yk == 1
    rec_gain = int((atk & (cp == 0) & (mp == 1)).sum()) - int((atk & (cp == 1) & (mp == 0)).sum())
    return {"n_attacks": int(atk.sum()),
            "content_r1": recall_at_fpr(yk, cs, 0.01), "content_r01": recall_at_fpr(yk, cs, 0.001),
            "mf_r1": recall_at_fpr(yk, ms, 0.01), "mf_r01": recall_at_fpr(yk, ms, 0.001),
            "incremental": rec_gain}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scales", default="0,0.5,1,1.5,2")
    a = ap.parse_args()
    scales = [float(x) for x in a.scales.split(",")]

    done = {}
    if OUT_CSV.exists():
        for r in pd.read_csv(OUT_CSV).itertuples():
            done[round(float(r.scale), 3)] = True
    todo = [s for s in scales if round(s, 3) not in done]
    print(f"Signature-sensitivity sweep: scales {scales}, {len(todo)} to run\n", flush=True)

    t0 = time.time()
    for i, s in enumerate(todo, 1):
        print(f"=== scale {s} ({i}/{len(todo)}) — re-sign, rebuild, behaviour ===", flush=True)
        sh("w2_attack_signatures.py", "--scale", str(s))
        sh("w3_build_dataset.py")
        sh("w3_behavioural.py")
        g = slice_gain()
        g["scale"] = s
        pd.DataFrame([g]).to_csv(OUT_CSV, mode="a", header=not OUT_CSV.exists(), index=False)
        el = time.time() - t0
        eta = el / i * (len(todo) - i)
        print(f"  scale {s}: content r@0.1%={g['content_r01']:.3f}  MailFusion r@0.1%={g['mf_r01']:.3f}"
              f"  Δ={g['mf_r01']-g['content_r01']:+.3f}  incremental={g['incremental']:+d}"
              f" | elapsed {fmt(el)} | ETA {fmt(eta)}", flush=True)

    print("\nRestoring default signatures (scale 1.0) ...", flush=True)
    sh("w2_attack_signatures.py", "--scale", "1.0"); sh("w3_build_dataset.py"); sh("w3_behavioural.py")

    df = pd.read_csv(OUT_CSV).sort_values("scale")
    # figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.plot(df["scale"], df["content_r01"], "o-", color="#6B6B6B", label="Content only")
    ax.plot(df["scale"], df["mf_r01"], "s-", color="#2B6CB0", label="MailFusion")
    ax.set_xlabel("Injection-signature strength (scale)")
    ax.set_ylabel("Recall @ 0.1% FPR")
    ax.set_title("Fusion gain vs injected-signature strength (compromised-account slice)")
    ax.set_ylim(0, 1.0); ax.legend(frameon=False); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT_PNG, dpi=200)

    L = ["# Signature-sensitivity sweep (Enron compromised-account slice)", "",
         "Recall@0.1%FPR as the injection-signature strength varies (0 = no signatures).",
         "A gain present across a range, not just one tuning, is defensible; scale 0 is the floor.", "",
         df.to_string(index=False), "",
         "## Reading",
         "- scale 0 shows what behaviour adds with NO injected signature (expected: little) — the honest floor.",
         "- A gain that rises smoothly and holds across scales is a dose-response, not a one-point artifact.",
         "- Report alongside CERT, where behaviour detects REAL anomalies with no injection."]
    OUT_MD.write_text("\n".join(L) + "\n")
    print("\n" + "\n".join(L))
    print(f"\nSaved -> {OUT_CSV} , {OUT_MD} , {OUT_PNG}")


if __name__ == "__main__":
    main()
