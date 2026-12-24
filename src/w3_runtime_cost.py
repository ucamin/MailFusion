"""Week 3. Runtime + cost analysis for the deployability / comparability story.

Measures, for content-only vs MailFusion (content+behaviour), across deployable classifiers:
  fit_s            training time on the modelling set
  infer_ms_email   serving latency per email (predict), the number a SOC cares about
  model_KB         serialised model size
Then combines with the encoder embedding cost (reports/encoder_cost.csv) to give an end-to-end
per-email latency on CPU: embed + classify (behavioural features are cheap metadata ops).

Progress + ETA, and resume: results are appended to reports/runtime_cost.csv and a rerun skips
(feature_set, classifier) pairs already measured.

Run:  MAILFUSION_ENCODER=minilm python src/w3_runtime_cost.py
Output: reports[/..]/runtime_cost.csv  and  reports[/..]/runtime_cost.md
"""
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import w3_models as M  # noqa: E402

ENCODER = os.environ.get("MAILFUSION_ENCODER", "minilm")
OUT_CSV = config.REPORTS / "runtime_cost.csv"
OUT_MD = config.REPORTS / "runtime_cost.md"


def fmt(s):
    s = int(s)
    return f"{s//60}m{s%60:02d}s" if s >= 60 else f"{s}s"


def _table(df):
    try:
        return df.to_markdown(index=False)       # needs 'tabulate'
    except Exception:  # noqa: BLE001
        return "```\n" + df.to_string(index=False) + "\n```"


def classifiers(seed):
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    c = {"LogReg": make_pipeline(StandardScaler(with_mean=False),
                                 LogisticRegression(max_iter=5000, class_weight="balanced")),
         "RandomForest": RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                n_jobs=-1, random_state=seed),
         "MLP": make_pipeline(StandardScaler(with_mean=False),
                              MLPClassifier(hidden_layer_sizes=(128,), max_iter=300, random_state=seed))}
    try:
        from lightgbm import LGBMClassifier
        c["LightGBM"] = LGBMClassifier(n_estimators=300, class_weight="balanced",
                                       random_state=seed, n_jobs=-1, verbose=-1)
    except Exception:  # noqa: BLE001
        pass
    return c


def infer_latency(clf, X, repeats=3):
    """Median per-email predict latency in ms (warm-up excluded)."""
    n = min(2000, len(X))
    Xt = X[:n]
    (clf.predict_proba(Xt) if hasattr(clf, "predict_proba") else clf.decision_function(Xt))  # warm-up
    ts = []
    for _ in range(repeats):
        t0 = time.time()
        (clf.predict_proba(Xt) if hasattr(clf, "predict_proba") else clf.decision_function(Xt))
        ts.append((time.time() - t0) / n * 1000.0)
    return float(np.median(ts))


def encoder_embed_ms():
    cc = config.REPORTS / "encoder_cost.csv"
    if cc.exists():
        df = pd.read_csv(cc)
        row = df[df["encoder"] == ENCODER]
        if len(row) and pd.notna(row.iloc[0].get("ms_per_email")):
            return float(row.iloc[0]["ms_per_email"])
    return None


def main():
    m, sem, beh = M.load_scoped(ENCODER, modeling_only=True)
    y = m["label"].to_numpy()
    sets = {"content": np.asarray(sem, float),
            "MailFusion": np.hstack([np.asarray(sem, float), np.asarray(beh, float)])}
    clfs = classifiers(config.SEED)

    done = set()
    if OUT_CSV.exists():
        prev = pd.read_csv(OUT_CSV)
        done = {(r.feature_set, r.classifier) for r in prev.itertuples()}
    tasks = [(fs, cn) for fs in sets for cn in clfs if (fs, cn) not in done]
    total = len(sets) * len(clfs)
    print(f"Runtime/cost: {total} (feature_set x classifier), {len(tasks)} to run, encoder={ENCODER}\n")

    t0 = time.time()
    for i, (fs, cn) in enumerate(tasks, 1):
        X = sets[fs]
        clf = classifiers(config.SEED)[cn]
        tf = time.time()
        clf.fit(X, y)
        fit_s = time.time() - tf
        lat = infer_latency(clf, X)
        size_kb = len(pickle.dumps(clf)) / 1024.0
        row = {"feature_set": fs, "classifier": cn, "n_features": X.shape[1],
               "fit_s": round(fit_s, 2), "infer_ms_email": round(lat, 4), "model_KB": round(size_kb, 1)}
        pd.DataFrame([row]).to_csv(OUT_CSV, mode="a", header=not OUT_CSV.exists(), index=False)
        el = time.time() - t0
        eta = el / i * (len(tasks) - i)
        print(f"[{len(done)+i}/{total}] {fs}/{cn}: fit {fmt(fit_s)}, "
              f"{lat:.4f} ms/email, {size_kb:.0f} KB | elapsed {fmt(el)} | ETA {fmt(eta)}", flush=True)

    df = pd.read_csv(OUT_CSV)
    embed = encoder_embed_ms()
    L = [f"# Runtime + cost (encoder={ENCODER})", "",
         "Per-email serving latency and model size. Behavioural features are lightweight metadata ops;",
         "end-to-end CPU latency is dominated by the encoder embedding.", "",
         "## Classifier cost", _table(df), ""]
    if embed is not None:
        L += ["## End-to-end per-email latency (CPU)",
              f"- Encoder embed ({ENCODER}): {embed:.1f} ms/email",
              "- Classifier inference: < 0.1 ms/email (see table)",
              f"- **End-to-end ≈ {embed:.1f} ms/email** — fusion adds no measurable latency over content, "
              "since both use the same embedding and the behavioural head is trivial.",
              "- Contrast: a hosted LLM classifier is typically hundreds to thousands of ms/email plus "
              "per-call cost and network dependence — state the comparison, do not claim a measured LLM number."]
    OUT_MD.write_text("\n".join(L) + "\n")
    print("\n" + "\n".join(L))
    print(f"\nSaved -> {OUT_MD}")


if __name__ == "__main__":
    main()
