"""Week 3, step 8. Classical ML classifier suite (literature-comparable).

Runs the standard phishing-ML classifiers used across the literature on each feature set, and
reports the metrics those papers report (accuracy, precision, recall, F1, ROC-AUC, PR-AUC) PLUS
recall@1%FPR (the realistic operating point). This makes the METHODOLOGY comparable to prior
work; raw cross-paper numbers still differ because datasets differ.

Classifiers: GaussianNB/MultinomialNB, LogisticRegression, LinearSVC, SGD(log),
             KNN, DecisionTree, RandomForest, ExtraTrees, AdaBoost, HistGradientBoosting,
             MLP, (+ LightGBM if installed). RBF-SVM is skipped (O(n^2), infeasible at 77k).

Feature sets: tfidf (classic baseline), semantic, behaviour, bridge, content+behaviour, fusion.

Run:  python src/w3_classifier_benchmark.py --features fusion
      python src/w3_classifier_benchmark.py --features all
      MAILFUSION_ENCODER=bert python src/w3_classifier_benchmark.py --features semantic
Output: reports[/..]/classifier_benchmark.csv
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import w3_models as M  # noqa: E402

OUT = config.REPORTS / "classifier_benchmark.csv"
ENCODER = os.environ.get("MAILFUSION_ENCODER", "minilm")


def feature_matrix(which, m, sem, beh, brg):
    if which == "tfidf":
        from sklearn.feature_extraction.text import TfidfVectorizer
        v = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=3, sublinear_tf=True)
        return v.fit_transform(m["body"].fillna(""))        # sparse, non-negative
    if which == "semantic":
        return sem
    if which == "behaviour":
        return beh
    if which == "bridge":
        return brg
    if which == "content+behaviour":
        return np.hstack([sem, beh])
    if which == "fusion":
        return np.hstack([sem, beh, brg]) if brg.shape[1] else np.hstack([sem, beh])
    raise ValueError(which)


def classifiers(is_sparse, is_nonneg, seed):
    from sklearn.naive_bayes import GaussianNB, MultinomialNB
    from sklearn.linear_model import LogisticRegression, SGDClassifier
    from sklearn.svm import LinearSVC
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier,
                                  AdaBoostClassifier, HistGradientBoostingClassifier)
    from sklearn.neural_network import MLPClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    sc = lambda c: make_pipeline(StandardScaler(with_mean=not is_sparse), c)  # noqa: E731
    clfs = {}
    clfs["NaiveBayes"] = (MultinomialNB() if is_nonneg else GaussianNB(), False)
    clfs["LogReg"] = (sc(LogisticRegression(max_iter=3000, class_weight="balanced")), True)
    clfs["LinearSVM"] = (sc(LinearSVC(class_weight="balanced")), True)          # decision_function
    clfs["SGD"] = (sc(SGDClassifier(loss="log_loss", class_weight="balanced", random_state=seed)), True)
    clfs["KNN"] = (KNeighborsClassifier(n_neighbors=15, n_jobs=-1), True)
    clfs["DecisionTree"] = (DecisionTreeClassifier(class_weight="balanced", random_state=seed), True)
    clfs["RandomForest"] = (RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                   n_jobs=-1, random_state=seed), True)
    clfs["ExtraTrees"] = (ExtraTreesClassifier(n_estimators=300, class_weight="balanced",
                                               n_jobs=-1, random_state=seed), True)
    clfs["AdaBoost"] = (AdaBoostClassifier(random_state=seed), True)
    if not is_sparse:
        clfs["HistGBM"] = (HistGradientBoostingClassifier(class_weight="balanced", random_state=seed), True)
    clfs["MLP"] = (sc(MLPClassifier(hidden_layer_sizes=(128,), max_iter=300, random_state=seed)), True)
    try:
        from lightgbm import LGBMClassifier
        clfs["LightGBM"] = (LGBMClassifier(n_estimators=300, class_weight="balanced",
                                           random_state=seed, n_jobs=-1, verbose=-1), True)
    except Exception:  # noqa: BLE001
        pass
    return clfs


def scores_of(clf, X):
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(X)[:, 1]
    return clf.decision_function(X)


def recall_at_fpr(y, s, t=0.01):
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(y, s)
    ok = fpr <= t
    return float(tpr[ok].max()) if ok.any() else 0.0


def evaluate(name, clf, X, y, groups, seed):
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                                 roc_auc_score, average_precision_score)
    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_s = np.zeros(len(y))
    oof_p = np.zeros(len(y), dtype=int)
    for tr, te in skf.split(X, y, groups):
        Xtr = X[tr] if not sparse.issparse(X) else X[tr]
        clf.fit(Xtr, y[tr])
        oof_s[te] = scores_of(clf, X[te])
        oof_p[te] = (oof_s[te] >= 0.5).astype(int) if hasattr(clf, "predict_proba") \
            else clf.predict(X[te])
    return {
        "classifier": name,
        "accuracy": round(accuracy_score(y, oof_p), 4),
        "precision": round(precision_score(y, oof_p, zero_division=0), 4),
        "recall": round(recall_score(y, oof_p, zero_division=0), 4),
        "f1": round(f1_score(y, oof_p, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y, oof_s), 4),
        "pr_auc": round(average_precision_score(y, oof_s), 4),
        "recall@1%FPR": round(recall_at_fpr(y, oof_s), 4),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="fusion",
                    help="tfidf|semantic|behaviour|bridge|content+behaviour|fusion|all")
    a = ap.parse_args()
    m, sem, beh = M.load_scoped(ENCODER, modeling_only=True)
    brg = np.zeros((len(m), 0))   # bridge is a minilm-full-only sub-result; not used in this suite
    y = m["label"].to_numpy()
    groups = m["recipient_pid"].astype(str).to_numpy()
    wanted = (["tfidf", "semantic", "behaviour", "bridge", "content+behaviour", "fusion"]
              if a.features == "all" else [a.features])

    all_rows = []
    for fs in wanted:
        X = feature_matrix(fs, m, sem, beh, brg)
        if (not sparse.issparse(X)) and np.asarray(X).shape[1] == 0:
            print(f"  (skip {fs}: no features in this scope)")
            continue
        is_sp = sparse.issparse(X)
        is_nn = is_sp or (np.asarray(X).min() >= 0 if not is_sp else True)
        if not is_sp:
            X = np.asarray(X, dtype=float)
        print(f"\n=== feature set: {fs}  (shape {X.shape}, sparse={is_sp}) ===")
        for name, (clf, _scale) in classifiers(is_sp, is_nn, config.SEED).items():
            try:
                r = evaluate(name, clf, X, y, groups, config.SEED)
            except Exception as e:  # noqa: BLE001
                print(f"  {name}: skipped ({str(e)[:60]})")
                continue
            r["feature_set"] = fs
            r["encoder"] = ENCODER if fs in ("semantic", "content+behaviour", "fusion") else ""
            all_rows.append(r)
            print(f"  {name:14s} acc={r['accuracy']:.3f} F1={r['f1']:.3f} "
                  f"AUC={r['roc_auc']:.3f} rec@1%FPR={r['recall@1%FPR']:.3f}")

    df = pd.DataFrame(all_rows)
    prev = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame()
    pd.concat([prev, df], ignore_index=True).to_csv(OUT, index=False)
    print(f"\nAppended {len(df)} rows -> {OUT}")


if __name__ == "__main__":
    main()
