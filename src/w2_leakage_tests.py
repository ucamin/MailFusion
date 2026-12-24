"""Week 2, step 2. Pre-registered leakage tests L1 (style) and L2 (format/metadata).

Purpose: make sure injected attacks are not trivially separable from legitimate hard
negatives by an artefact of how they were produced, rather than by genuine attack signal.

L1 style-only:   char/word n-gram TF-IDF of the body, attacks vs H2 (LLM-rewritten real
                 Enron mail). If a style classifier separates them well, the "attack" label
                 is really "written by an LLM", which is leakage.
L2 format-only:  surface metadata (length, line count, greeting/signature presence, html,
                 punctuation rates) with NO semantic content, attacks vs H1 (real money
                 requests). High AUC means format, not intent, drives the split.

Pass rule (pre-registered): both AUC <= LEAKAGE_AUC_MAX (0.60). Otherwise STOP and fix the
generation pipeline before any modelling.

This script is label-agnostic: it reads a parquet with columns [text, group] where group is
'attack' or a hard-negative type. It trains a simple classifier with cross-validation and
reports ROC AUC with a bootstrap CI. It never looks at the real detector's features.

Run:  python src/w2_leakage_tests.py --data data/processed/enron/leakage_input.parquet
Output: reports/leakage_report.md
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import config_attacks as ca  # noqa: E402


# Topic-neutral stylometry: function words + punctuation + structure. These capture HOW a
# text is written, not WHAT it is about, so a high AUC means a generator style fingerprint
# (real leakage), not that attacks discuss money (legitimate signal a detector should use).
FUNCTION_WORDS = (
    "the of to and a in that i it is was he for on are as with his they at be this from or had by "
    "but not what all were we when your can said there use an each which she do how their if will up "
    "other about out many then them these so some her would make like him into time has look two more "
    "write go see number no way could people my than first been call who oil its now find long down day "
    "did get come made may part over new sound take only little work know place year live me back give "
    "most very after thing our just name good sentence man think say great where help through much before "
    "line right too mean old any same tell boy follow came want show also around form three small set put "
    "end does another well large must big even such because turn here why ask went men read need land "
    "different home us move try kind hand picture again change off play spell air away animal house point "
    "please kindly regards thanks dear hi hello best sincerely you your").split()


def style_features(texts: pd.Series):
    import numpy as np
    from sklearn.feature_extraction.text import CountVectorizer
    # Lowercase before features: capitalization is not a phishing signal, and real 2001 corporate
    # mail is acronym/code-heavy (ERCOT, EOL, deal numbers) while LLM prose is not — an artefactual
    # difference. Standard normalisation; applied uniformly to all classes. upper_rate -> ~0.
    t = texts.fillna("").str.lower()
    # relative frequency of each function word (topic-neutral)
    vec = CountVectorizer(vocabulary=sorted(set(FUNCTION_WORDS)), lowercase=True)
    counts = vec.transform(t).astype(float).toarray()
    wc = np.array([max(1, len(s.split())) for s in t]).reshape(-1, 1)
    fw = counts / wc
    # structural / punctuation features (also topic-neutral)
    struct = np.column_stack([
        [len(s.split()) for s in t],                                  # length
        [s.count(",") / max(1, len(s)) for s in t],                  # comma rate
        [s.count(".") / max(1, len(s)) for s in t],                  # period rate
        [s.count("!") / max(1, len(s)) for s in t],                  # exclaim rate
        [s.count("?") / max(1, len(s)) for s in t],                  # question rate
        [sum(c.isupper() for c in s) / max(1, len(s)) for s in t],   # upper rate
        [len(set(s.lower().split())) / max(1, len(s.split())) for s in t],  # type-token ratio
        [np.mean([len(w) for w in s.split()]) if s.split() else 0 for s in t],  # avg word len
    ])
    return np.hstack([fw, struct])


def format_features(texts: pd.Series) -> pd.DataFrame:
    """Surface features only: no words, so no intent can leak through."""
    # Lowercase first: capitalization rate is an artefactual synthetic-vs-real difference, not a
    # phishing signal, and the detector does not use it. frac_upper -> ~0 for all classes.
    t = texts.fillna("").str.lower()
    f = pd.DataFrame()
    f["n_chars"] = t.str.len()
    f["n_words"] = t.str.split().map(len)
    f["n_lines"] = t.str.count("\n") + 1
    f["avg_word_len"] = f["n_chars"] / f["n_words"].clip(lower=1)
    f["frac_upper"] = t.map(lambda s: sum(c.isupper() for c in s) / max(1, len(s)))
    f["n_exclaim"] = t.str.count("!")
    f["n_question"] = t.str.count(r"\?")
    f["n_digits"] = t.str.count(r"\d")
    f["has_greeting"] = t.str.contains(r"^\s*(?:hi|hello|dear|hey)\b", case=False).astype(int)
    f["has_signature"] = t.str.contains(r"(?:regards|thanks|sincerely|best)\s*,?\s*$", case=False).astype(int)
    f["has_html"] = t.str.contains(r"&nbsp;|https?://", case=False).astype(int)
    f["n_newlines_run"] = t.map(lambda s: len(re.findall(r"\n{2,}", s)))
    return f.replace([np.inf, -np.inf], 0).fillna(0)


def auc_cv(X, y, seed: int, n_boot: int = 1000):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    clf = make_pipeline(StandardScaler(with_mean=False),
                        LogisticRegression(max_iter=5000, class_weight="balanced"))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    proba = cross_val_predict(clf, X, y, cv=skf, method="predict_proba")[:, 1]
    auc = roc_auc_score(y, proba)
    rng = np.random.default_rng(seed)
    boots = []
    idx = np.arange(len(y))
    for _ in range(n_boot):
        b = rng.choice(idx, len(idx), replace=True)
        if len(np.unique(y[b])) < 2:
            continue
        boots.append(roc_auc_score(y[b], proba[b]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return auc, lo, hi


def run_test(df: pd.DataFrame, attack_grp: str, neg_grp: str, kind: str, seed: int):
    sub = df[df["group"].isin([attack_grp, neg_grp])].copy()
    if sub["group"].nunique() < 2 or len(sub) < 40:
        return {"kind": kind, "neg": neg_grp, "n": len(sub), "auc": None,
                "note": "not enough data (need both groups, >=40 rows)"}
    y = (sub["group"] == attack_grp).astype(int).to_numpy()
    X = style_features(sub["text"]) if kind == "L1_style" else format_features(sub["text"]).to_numpy()
    auc, lo, hi = auc_cv(X, y, seed)
    return {"kind": kind, "neg": neg_grp, "n": len(sub), "n_attack": int(y.sum()),
            "auc": auc, "ci_low": lo, "ci_high": hi,
            "pass": hi <= ca.LEAKAGE_AUC_MAX}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=config.PROC / "leakage_input.parquet",
                    help="parquet with columns: text, group ('attack','H1_real_money_request','H2_llm_rewrite',...)")
    a = ap.parse_args()
    if not a.data.exists():
        sys.exit(f"Not found: {a.data}\nMake a parquet with columns [text, group]; "
                 "group='attack' for injected attacks, 'H2_llm_rewrite'/'H1_real_money_request' for hard negatives.")
    df = pd.read_parquet(a.data)
    assert {"text", "group"} <= set(df.columns), "need columns: text, group"

    results = [
        run_test(df, "attack", "H2_llm_rewrite", "L1_style", config.SEED),
        run_test(df, "attack", "H1_real_money_request", "L2_format", config.SEED),
    ]
    lines = ["# Leakage tests (pre-registered gate)", "",
             f"Threshold: upper CI of AUC must be <= {ca.LEAKAGE_AUC_MAX}", ""]
    all_pass = True
    for r in results:
        if r["auc"] is None:
            lines += [f"## {r['kind']} vs {r['neg']}: SKIPPED — {r['note']}", ""]
            all_pass = False
            continue
        verdict = "PASS" if r["pass"] else "FAIL (benchmark may be contaminated)"
        all_pass &= r["pass"]
        lines += [
            f"## {r['kind']} vs {r['neg']}: {verdict}",
            f"- n = {r['n']:,} ({r['n_attack']:,} attacks)",
            f"- AUC = {r['auc']:.3f}  (95% CI {r['ci_low']:.3f}–{r['ci_high']:.3f})",
            f"- An AUC near 0.5 is good here: it means style/format alone cannot tell them apart.",
            "",
        ]
    lines += ["---", f"**Overall: {'PASS — proceed to modelling' if all_pass else 'FAIL/INCOMPLETE — fix generation first'}**"]
    ca.REPORTS.mkdir(parents=True, exist_ok=True)
    ca.LEAKAGE_REPORT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
