"""Week 3. The decisive bridge test: does the bridge/behaviour help WHERE IT IS DESIGNED TO?

The aggregate result (fusion = content) does NOT test the bridge's actual claim. The bridge is
built to flag a COMPROMISED but TRUSTED account — a sender with real history who suddenly sends a
BEC request. On the full attack mix, content saturates and drowns everything. This script isolates
the slice the bridge targets and asks whether adding behaviour/bridge beats content THERE.

Slice:
  positives = attacks whose position is P2_compromised or P3_thread_hijack (compromised-account BEC)
  negatives = real emails in ESTABLISHED relationships (first_contact=0 and >= 5 prior pair emails)
This is the regime where the email looks normal and the sender is trusted, so content is weakest and
pair-conditioned novelty (the bridge) should matter most.

Two conditions, both honest:
  in-distribution      StratifiedGroupKFold by recipient (5-fold, 5 seeds)
  leave-one-generator  train on other generators' attacks, test on the held-out one (style unseen)
Metrics: AUC, recall@1%FPR, recall@0.1%FPR. We report each feature set and its delta vs content.

Decision rule (state it BEFORE reading the numbers):
  If content+bridge / MailFusion beats content-only by a clear margin on this slice (especially
  leave-one-generator-out), the bridge is validated as the core contribution.
  If it does not beat content even here, report that honestly and demote the bridge.

Run:  MAILFUSION_ENCODER=minilm python src/w3_bridge_slice.py
Output: reports[/..]/w3_bridge_slice.md   (needs the FULL minilm bridge: run w3_bridge.py first)
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import config_attacks as ca  # noqa: E402
import w3_models as M  # noqa: E402
from w3_behavioural import FEATURES  # noqa: E402

ENCODER = os.environ.get("MAILFUSION_ENCODER", "minilm")
OUT = config.REPORTS / "w3_bridge_slice.md"
SEEDS = [0, 1, 2, 3, 4]
ESTABLISHED_MIN_PRIOR = 5
COMPROMISED = {"P2_compromised", "P3_thread_hijack"}


def recall_at_fpr(y, p, t):
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(y, p)
    ok = fpr <= t
    return float(tpr[ok].max()) if ok.any() else 0.0


def clf_kinds():
    kinds = ["LR"]
    try:
        import lightgbm  # noqa: F401
        kinds.append("LGBM")
    except Exception:  # noqa: BLE001
        pass
    return kinds


def make_clf(kind, seed):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if kind == "LR":
        return make_pipeline(StandardScaler(with_mean=False),
                             LogisticRegression(max_iter=5000, class_weight="balanced"))
    from lightgbm import LGBMClassifier
    return LGBMClassifier(n_estimators=300, class_weight="balanced", random_state=seed,
                          n_jobs=-1, verbose=-1)


def _metrics(y, p):
    from sklearn.metrics import roc_auc_score
    return roc_auc_score(y, p), recall_at_fpr(y, p, 0.01), recall_at_fpr(y, p, 0.001)


def eval_indist(X, y, groups, kind):
    from sklearn.model_selection import StratifiedGroupKFold
    A, R1, R01 = [], [], []
    for seed in SEEDS:
        skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        oof = np.zeros(len(y))
        try:
            for tr, te in skf.split(X, y, groups):
                clf = make_clf(kind, seed)
                clf.fit(X[tr], y[tr])
                oof[te] = clf.predict_proba(X[te])[:, 1]
        except Exception:  # noqa: BLE001
            return None
        a, b, c = _metrics(y, oof)
        A.append(a); R1.append(b); R01.append(c)
    return dict(auc=np.mean(A), r1=np.mean(R1), r01=np.mean(R01), r1_sd=np.std(R1))


def eval_xgen(X, y, gen, rec, kind):
    generators = sorted(set(gen[y == 1]) - {""})
    A, R1, R01 = [], [], []
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        uniq = np.array(sorted(set(rec[y == 0])))
        rng.shuffle(uniq)
        test_rec = set(uniq[: len(uniq) // 2])
        real_te = np.array([r in test_rec for r in rec]) & (y == 0)
        real_tr = (y == 0) & ~real_te
        g_a, g_r1, g_r01 = [], [], []
        for g in generators:
            atk_te = (y == 1) & (gen == g)
            atk_tr = (y == 1) & (gen != "") & (gen != g)
            if atk_te.sum() < 5 or atk_tr.sum() < 5:
                continue
            tr, te = real_tr | atk_tr, real_te | atk_te
            try:
                clf = make_clf(kind, seed)
                clf.fit(X[tr], y[tr])
                p = clf.predict_proba(X[te])[:, 1]
            except Exception:  # noqa: BLE001
                continue
            a, b, c = _metrics(y[te], p)
            g_a.append(a); g_r1.append(b); g_r01.append(c)
        if g_r1:
            A.append(np.mean(g_a)); R1.append(np.mean(g_r1)); R01.append(np.mean(g_r01))
    if not R1:
        return None
    return dict(auc=np.mean(A), r1=np.mean(R1), r01=np.mean(R01), r1_sd=np.std(R1))


def table(results, kind, condition):
    """results: {feature_set: dict or None}. Returns a markdown table string with delta vs content."""
    base = results.get("content (semantic)")
    base_r1 = base["r1"] if base else None
    lines = [f"### {condition} — {kind}", "",
             "| feature set | AUC | recall@1%FPR | recall@0.1%FPR | Δ r@1%FPR vs content |",
             "|---|---|---|---|---|"]
    for name, r in results.items():
        if r is None:
            lines.append(f"| {name} | — | (could not evaluate) | — | — |")
            continue
        d = "" if base_r1 is None or name == "content (semantic)" else f"{r['r1'] - base_r1:+.3f}"
        lines.append(f"| {name} | {r['auc']:.3f} | {r['r1']:.3f} ± {r['r1_sd']:.3f} "
                     f"| {r['r01']:.3f} | {d} |")
    lines.append("")
    return "\n".join(lines)


def main():
    m, sem, beh, brg, style, surface = M.load_matrices()
    if brg.shape[1] == 0:
        sys.exit("Bridge features missing. Run the full minilm bridge first:\n"
                 "  MAILFUSION_ENCODER=minilm python src/w3_bridge.py")

    # recover attack position (not in w3_dataset) via the atk_<i> index into attacks_filled
    afp = ca.ATTACKS.with_name("attacks_filled.parquet")
    if not afp.exists():
        afp = ca.ATTACKS
    if not afp.exists():
        sys.exit("attacks_filled.parquet not found — cannot recover attack position.")
    af = pd.read_parquet(afp)
    if "position" not in af.columns:
        sys.exit("attacks file has no 'position' column — re-run w2_select_targets.py.")
    pos_map = {f"atk_{i}": str(af.iloc[i]["position"]) for i in range(len(af))}
    position = m["email_key"].map(pos_map).fillna("").to_numpy()

    y = m["label"].to_numpy()
    rec = m["recipient_pid"].astype(str).to_numpy()
    gen = m["generator_model"].fillna("").to_numpy()
    nprior = beh[:, FEATURES.index("n_prior_pair")]
    fc = beh[:, FEATURES.index("first_contact")]

    established = (fc == 0) & (nprior >= ESTABLISHED_MIN_PRIOR)
    compromised = np.isin(position, list(COMPROMISED))
    slice_pos = (y == 1) & compromised
    slice_neg = (y == 0) & established
    keep = slice_pos | slice_neg

    n_pos, n_neg = int(slice_pos.sum()), int(slice_neg.sum())
    if n_pos < 20 or n_neg < 100:
        print(f"WARNING: small slice (pos={n_pos}, neg={n_neg}); treat numbers as indicative.")
    p2 = int(((position == "P2_compromised") & (y == 1)).sum())
    p3 = int(((position == "P3_thread_hijack") & (y == 1)).sum())
    gen_counts = (pd.Series(gen[slice_pos]).value_counts().to_dict())

    def S(X):
        return np.asarray(X, float)[keep]

    sets = {
        "content (semantic)": S(sem),
        "behaviour": S(beh),
        "bridge": S(brg),
        "content+behaviour": np.hstack([S(sem), S(beh)]),
        "content+bridge": np.hstack([S(sem), S(brg)]),
        "MailFusion (all)": np.hstack([S(sem), S(beh), S(brg)]),
    }
    yk, grp, genk = y[keep], rec[keep], gen[keep]

    header = [
        "# Bridge slice test — does fusion help where the bridge is designed to?", "",
        f"Encoder: {ENCODER}.  Slice = compromised-account attacks (P2/P3) vs established-relationship "
        "real email.",
        f"Slice size: {n_pos} attacks ({p2} P2, {p3} P3) + {n_neg} established-real negatives.",
        f"Attacks per generator in slice: {gen_counts}",
        f"Established = first_contact=0 and n_prior_pair >= {ESTABLISHED_MIN_PRIOR}.", "",
        "Decision rule (pre-stated): if content+bridge / MailFusion beats content-only by a clear "
        "margin here — especially leave-one-generator-out — the bridge is validated. If not, demote it.",
        "",
    ]
    blocks = []
    for kind in clf_kinds():
        ind = {name: eval_indist(X, yk, grp, kind) for name, X in sets.items()}
        xgn = {name: eval_xgen(X, yk, genk, grp, kind) for name, X in sets.items()}
        blocks.append(table(ind, kind, "In-distribution (grouped CV)"))
        blocks.append(table(xgn, kind, "Leave-one-generator-out"))

    reading = [
        "## How to read it",
        "- Compare `content+bridge` and `MailFusion (all)` against `content (semantic)` — the Δ column.",
        "- A positive Δ at recall@1%FPR (and @0.1%FPR) under leave-one-generator-out is the result that "
        "validates the bridge as the core innovation.",
        "- `bridge` and `behaviour` alone are expected to be weak; the claim is that they ADD to content "
        "on this slice, not that they beat it alone.",
        "- recall@0.1%FPR on a small negative pool is noisy — read it with the slice size above.",
    ]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    text = "\n".join(header + blocks + reading) + "\n"
    OUT.write_text(text)
    print(text)
    print(f"Saved -> {OUT}")


if __name__ == "__main__":
    main()
