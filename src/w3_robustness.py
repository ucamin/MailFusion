"""Week 3, step 6. Robustness under generator shift — the decisive test.

In-distribution, the content/LLM-style fingerprint saturates detection, so fusion cannot beat
content-only. The real question MailFusion was built for: when the attack's writing style is
UNFAMILIAR, does content-only collapse while behaviour+bridge (generator-agnostic) hold?

Leave-one-generator-out: the attacks span 3 generators. For each held-out generator g:
  train on real mail + attacks from the OTHER two generators,
  test on held-out real mail + attacks from g only.
A model riding the style fingerprint drops on g (it never saw g's style). Behaviour/bridge are
generator-agnostic, so they should transfer. Report recall@1%FPR per feature set, per held-out
generator, and the average.

Real mail is split by recipient (grouped) so a recipient is never in both train and test.

Run:  python src/w3_robustness.py
Output: reports[/..]/w3_robustness.md
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import w3_models as M  # noqa: E402


def recall_at_fpr(y, p, t=0.01):
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(y, p)
    ok = fpr <= t
    return float(tpr[ok].max()) if ok.any() else 0.0


def fit_eval(Xtr, ytr, Xte, yte, seed):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score
    clf = make_pipeline(StandardScaler(with_mean=False),
                        LogisticRegression(max_iter=3000, class_weight="balanced"))
    clf.fit(Xtr, ytr)
    p = clf.predict_proba(Xte)[:, 1]
    return roc_auc_score(yte, p), recall_at_fpr(yte, p)


def main():
    m, sem, beh, brg, style, surface = M.load_matrices()
    if "generator_model" not in m.columns:
        sys.exit("No generator_model column; rerun w3_build_dataset.py (updated) first.")
    y = m["label"].to_numpy()
    gen = m["generator_model"].fillna("").to_numpy()
    rng = np.random.default_rng(config.SEED)

    sets = {
        "behaviour": beh, "bridge": brg, "content (semantic)": sem,
        "content+behaviour": np.hstack([sem, beh]),
        "MailFusion (all)": np.hstack([sem, beh, brg]),
        "style_only (baseline)": np.asarray(style, float),
    }
    generators = sorted(set(gen[y == 1]) - {""})
    print(f"Generators: {generators}")

    # split real mail (label 0) once into train/test halves by recipient group
    rec = m["recipient_pid"].astype(str).to_numpy()
    uniq = np.array(sorted(set(rec[y == 0])))
    rng.shuffle(uniq)
    test_rec = set(uniq[: len(uniq) // 2])
    real_is_test = np.array([(r in test_rec) for r in rec]) & (y == 0)
    real_tr = (y == 0) & ~real_is_test

    rows = []
    for g in generators:
        atk_te = (y == 1) & (gen == g)
        atk_tr = (y == 1) & (gen != "") & (gen != g)
        tr = real_tr | atk_tr
        te = real_is_test | atk_te
        for name, X in sets.items():
            X = np.asarray(X, float)
            auc, rec_at = fit_eval(X[tr], y[tr], X[te], y[te], config.SEED)
            rows.append((g, name, int(atk_te.sum()), auc, rec_at))

    tab = pd.DataFrame(rows, columns=["heldout_generator", "feature_set", "n_test_attacks",
                                      "AUC", "recall@1%FPR"])
    avg = tab.groupby("feature_set")[["AUC", "recall@1%FPR"]].mean().round(3)

    lines = ["# Robustness: leave-one-generator-out (Enron)", "",
             "Train on real mail + attacks from the other generators; test on the held-out",
             "generator's attacks. A fingerprint-riding model drops; generator-agnostic features hold.",
             "", "## Per held-out generator (recall@1%FPR)",
             tab.pivot(index="feature_set", columns="heldout_generator",
                       values="recall@1%FPR").round(3).to_string(),
             "", "## Average across held-out generators",
             avg.to_string(),
             "", "## Reading",
             "- If content/style DROP but behaviour+bridge/MailFusion HOLD, the novel channels give",
             "  robustness the content fingerprint cannot. That is the contribution.",
             "- If MailFusion also drops to behaviour-only levels, the content channel was carrying it",
             "  and does not transfer; report honestly."]
    config.REPORTS.mkdir(parents=True, exist_ok=True)
    (config.REPORTS / "w3_robustness.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
