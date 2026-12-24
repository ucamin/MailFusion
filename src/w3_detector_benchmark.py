"""Week 3. FULL detector benchmark — self-contained, separate output, live ETA.

Runs independently of w3_classifier_benchmark.py (leave that job running; this writes to its OWN
file), so both can coexist. Covers the broad literature-grounded suite PLUS the one-class/anomaly
detectors carried over from LogFusion:

  Supervised (up to 23): NaiveBayes, LogReg, Ridge, PassiveAggr, LinearSVM, SGD, KNN, DecisionTree,
    LDA, QDA, RandomForest, ExtraTrees, Bagging, AdaBoost, GradBoost, HistGBM, SVM-RBF~ (Nystroem),
    MLP, Voting, Stacking, (+XGBoost, LightGBM, CatBoost if installed).
  One-class / anomaly (3, LogFusion lineage): IsolationForest, OneClassSVM, LocalOutlierFactor.
    These are trained on legitimate email ONLY (novelty detection) and score how anomalous a message
    is; higher score = more likely phishing. Different paradigm from the supervised suite, so they
    are labelled paradigm="one-class" in the output and connect MailFusion to LogFusion's design.

Resumable: each result is appended as it finishes; a rerun skips (feature_set, detector) pairs
already in the output, so a stuck server continues from where it stopped.

One-class detectors are OFF by default (deferred to the thesis). Add --include-oneclass to run them.

Run:  MAILFUSION_ENCODER=minilm python src/w3_detector_benchmark.py --features all
      MAILFUSION_ENCODER=minilm python src/w3_detector_benchmark.py --features all --include-oneclass
Output: reports[/..]/detector_benchmark.csv   (SEPARATE from classifier_benchmark.csv)
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import w3_models as M  # noqa: E402

OUT = config.REPORTS / "detector_benchmark.csv"
ENCODER = os.environ.get("MAILFUSION_ENCODER", "minilm")


def fmt(s):
    s = int(s)
    if s >= 3600:
        return f"{s // 3600}h{(s % 3600) // 60:02d}m{s % 60:02d}s"
    return f"{s // 60}m{s % 60:02d}s" if s >= 60 else f"{s}s"


def feature_matrix(which, m, sem, beh, brg):
    if which == "tfidf":
        from sklearn.feature_extraction.text import TfidfVectorizer
        v = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), min_df=3, sublinear_tf=True)
        return v.fit_transform(m["body"].fillna(""))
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


def _xgb(seed):
    try:
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1, tree_method="hist",
                             eval_metric="logloss", n_jobs=-1, random_state=seed)
    except Exception:  # noqa: BLE001
        return None


def classifiers(is_sparse, is_nonneg, seed):
    from sklearn.naive_bayes import GaussianNB, MultinomialNB
    from sklearn.linear_model import (LogisticRegression, SGDClassifier, RidgeClassifier,
                                      PassiveAggressiveClassifier)
    from sklearn.svm import LinearSVC
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.ensemble import (RandomForestClassifier, ExtraTreesClassifier, AdaBoostClassifier,
                                  HistGradientBoostingClassifier, GradientBoostingClassifier,
                                  BaggingClassifier, VotingClassifier, StackingClassifier)
    from sklearn.discriminant_analysis import (LinearDiscriminantAnalysis,
                                               QuadraticDiscriminantAnalysis)
    from sklearn.neural_network import MLPClassifier
    from sklearn.kernel_approximation import Nystroem
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    sc = lambda c: make_pipeline(StandardScaler(with_mean=not is_sparse), c)  # noqa: E731
    clfs = {}
    clfs["NaiveBayes"] = MultinomialNB() if is_nonneg else GaussianNB()
    clfs["LogReg"] = sc(LogisticRegression(max_iter=5000, class_weight="balanced"))
    clfs["Ridge"] = sc(RidgeClassifier(class_weight="balanced"))
    clfs["PassiveAggr"] = sc(PassiveAggressiveClassifier(max_iter=5000, random_state=seed))
    clfs["LinearSVM"] = sc(LinearSVC(class_weight="balanced", max_iter=5000, dual="auto"))
    clfs["SGD"] = sc(SGDClassifier(loss="log_loss", class_weight="balanced", random_state=seed))
    clfs["KNN"] = KNeighborsClassifier(n_neighbors=15, n_jobs=-1)
    clfs["DecisionTree"] = DecisionTreeClassifier(class_weight="balanced", random_state=seed)
    if not is_sparse:
        clfs["LDA"] = LinearDiscriminantAnalysis()
        clfs["QDA"] = QuadraticDiscriminantAnalysis()
    clfs["RandomForest"] = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                  n_jobs=-1, random_state=seed)
    clfs["ExtraTrees"] = ExtraTreesClassifier(n_estimators=300, class_weight="balanced",
                                              n_jobs=-1, random_state=seed)
    clfs["Bagging"] = BaggingClassifier(n_estimators=50, n_jobs=-1, random_state=seed)
    clfs["AdaBoost"] = AdaBoostClassifier(random_state=seed)
    if not is_sparse:
        clfs["GradBoost"] = GradientBoostingClassifier(random_state=seed)
        clfs["HistGBM"] = HistGradientBoostingClassifier(class_weight="balanced", random_state=seed)
        clfs["SVM-RBF~"] = sc(make_pipeline(Nystroem(n_components=500, random_state=seed),
                                            LinearSVC(class_weight="balanced", max_iter=5000, dual="auto")))
    clfs["MLP"] = sc(MLPClassifier(hidden_layer_sizes=(128,), max_iter=300, random_state=seed))
    xgb = _xgb(seed)
    if xgb is not None:
        clfs["XGBoost"] = xgb
    try:
        from lightgbm import LGBMClassifier
        clfs["LightGBM"] = LGBMClassifier(n_estimators=300, class_weight="balanced",
                                          random_state=seed, n_jobs=-1, verbose=-1)
    except Exception:  # noqa: BLE001
        pass
    if not is_sparse:
        try:
            from catboost import CatBoostClassifier
            clfs["CatBoost"] = CatBoostClassifier(iterations=300, depth=6, learning_rate=0.1,
                                                  random_seed=seed, verbose=0, allow_writing_files=False)
        except Exception:  # noqa: BLE001
            pass
    lr = LogisticRegression(max_iter=5000, class_weight="balanced")
    rf = RandomForestClassifier(n_estimators=200, class_weight="balanced", n_jobs=-1, random_state=seed)
    members = [("lr", lr), ("rf", rf)] + ([("xgb", _xgb(seed))] if xgb is not None else [])
    clfs["Voting"] = VotingClassifier(estimators=members, voting="soft", n_jobs=-1)
    clfs["Stacking"] = StackingClassifier(
        estimators=[("rf", rf)] + ([("xgb", _xgb(seed))] if xgb is not None else []),
        final_estimator=LogisticRegression(max_iter=5000, class_weight="balanced"), cv=3, n_jobs=-1)
    return clfs


def oneclass_detectors(seed):
    """Novelty detectors (LogFusion lineage): fit on legit email only, score anomaly. Dense only."""
    from sklearn.ensemble import IsolationForest
    from sklearn.svm import OneClassSVM
    from sklearn.neighbors import LocalOutlierFactor
    return {
        "IsolationForest": lambda: IsolationForest(n_estimators=300, random_state=seed, n_jobs=-1),
        "OneClassSVM": lambda: OneClassSVM(kernel="rbf", gamma="scale", nu=0.1),
        "LocalOutlierFactor": lambda: LocalOutlierFactor(n_neighbors=20, novelty=True, n_jobs=-1),
    }


def scores_of(clf, X):
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(X)[:, 1]
    return clf.decision_function(X)


def recall_at_fpr(y, s, t=0.01):
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(y, s)
    ok = fpr <= t
    return float(tpr[ok].max()) if ok.any() else 0.0


def _metrics(name, paradigm, y, oof_s, oof_p):
    from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                                 roc_auc_score, average_precision_score)
    return {
        "detector": name, "paradigm": paradigm,
        "accuracy": round(accuracy_score(y, oof_p), 4),
        "precision": round(precision_score(y, oof_p, zero_division=0), 4),
        "recall": round(recall_score(y, oof_p, zero_division=0), 4),
        "f1": round(f1_score(y, oof_p, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y, oof_s), 4),
        "pr_auc": round(average_precision_score(y, oof_s), 4),
        "recall@1%FPR": round(recall_at_fpr(y, oof_s), 4),
    }


def evaluate(name, clf, X, y, groups, seed):
    from sklearn.model_selection import StratifiedGroupKFold
    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_s = np.zeros(len(y)); oof_p = np.zeros(len(y), dtype=int)
    for tr, te in skf.split(X, y, groups):
        clf.fit(X[tr], y[tr])
        oof_s[te] = scores_of(clf, X[te])
        oof_p[te] = (oof_s[te] >= 0.5).astype(int) if hasattr(clf, "predict_proba") else clf.predict(X[te])
    return _metrics(name, "supervised", y, oof_s, oof_p)


def evaluate_oneclass(name, make, X, y, groups, seed, max_fit=8000):
    """Semi-supervised: fit on TRAIN legitimate email only, score the test fold by anomaly."""
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(seed)
    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_s = np.zeros(len(y)); oof_p = np.zeros(len(y), dtype=int)
    for tr, te in skf.split(X, y, groups):
        neg = tr[y[tr] == 0]
        if len(neg) > max_fit:                       # cap O(n^2) OneClassSVM/LOF fit cost
            neg = rng.choice(neg, max_fit, replace=False)
        scaler = StandardScaler().fit(X[neg])
        clf = make()
        clf.fit(scaler.transform(X[neg]))
        Xte = scaler.transform(X[te])
        oof_s[te] = -clf.decision_function(Xte)      # higher = more anomalous = phishing
        oof_p[te] = (clf.predict(Xte) == -1).astype(int)
    return _metrics(name, "one-class", y, oof_s, oof_p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="all",
                    help="tfidf|semantic|behaviour|bridge|content+behaviour|fusion|all")
    ap.add_argument("--include-oneclass", action="store_true",
                    help="also run the 3 LogFusion one-class detectors (deferred to thesis; OFF by default)")
    ap.add_argument("--max-fit", type=int, default=8000, help="cap for one-class fit (speed)")
    a = ap.parse_args()

    m, sem, beh = M.load_scoped(ENCODER, modeling_only=True)
    brg = np.zeros((len(m), 0))
    y = m["label"].to_numpy()
    groups = m["recipient_pid"].astype(str).to_numpy()
    wanted = (["tfidf", "semantic", "behaviour", "bridge", "content+behaviour", "fusion"]
              if a.features == "all" else [a.features])

    # resume: skip (feature_set, detector) already done
    done = set()
    if OUT.exists():
        prev = pd.read_csv(OUT)
        done = {(r.feature_set, r.detector) for r in prev.itertuples()}
        if done:
            print(f"Resuming: {len(done)} (feature_set, detector) results already in {OUT.name}")

    # build matrices and the full task list first, so the ETA is honest
    mats, tasks = {}, []
    for fs in wanted:
        X = feature_matrix(fs, m, sem, beh, brg)
        if (not sparse.issparse(X)) and np.asarray(X).shape[1] == 0:
            print(f"  (skip {fs}: no features in this scope)")
            continue
        is_sp = sparse.issparse(X)
        if not is_sp:
            X = np.asarray(X, dtype=float)
        mats[fs] = X
        is_nn = True if is_sp else (X.min() >= 0)
        for name in classifiers(is_sp, is_nn, config.SEED):
            tasks.append((fs, name, "sup"))
        if a.include_oneclass and not is_sp:          # one-class (dense only), opt-in
            for name in oneclass_detectors(config.SEED):
                tasks.append((fs, name, "oc"))

    todo = [t for t in tasks if (t[0], t[1]) not in done]
    total = len(tasks)
    mode = "supervised + one-class" if a.include_oneclass else "supervised only (one-class deferred)"
    print(f"\nDetector benchmark [{mode}] — {total} (feature_set x detector) cells, {len(todo)} to run, "
          f"encoder={ENCODER}\n")

    t0 = time.time()
    ran = 0
    for fs, name, kind in todo:
        X = mats[fs]
        is_sp = sparse.issparse(X)
        is_nn = True if is_sp else (X.min() >= 0)
        tc = time.time()
        try:
            if kind == "sup":
                clf = classifiers(is_sp, is_nn, config.SEED)[name]
                r = evaluate(name, clf, X, y, groups, config.SEED)
            else:
                make = oneclass_detectors(config.SEED)[name]
                r = evaluate_oneclass(name, make, X, y, groups, config.SEED, a.max_fit)
        except Exception as e:  # noqa: BLE001
            print(f"  [{fs}/{name}] skipped ({str(e)[:70]})")
            continue
        r["feature_set"] = fs
        r["encoder"] = ENCODER if fs in ("semantic", "content+behaviour", "fusion") else ""
        pd.DataFrame([r]).to_csv(OUT, mode="a", header=not OUT.exists(), index=False)  # append now
        ran += 1
        done_total = len(done) + ran
        elapsed = time.time() - t0
        avg = elapsed / ran
        eta = avg * (len(todo) - ran)
        print(f"[{done_total}/{total}] {fs}/{name:16s} {r['paradigm']:10s} "
              f"rec@1%FPR={r['recall@1%FPR']:.3f} AUC={r['roc_auc']:.3f} F1={r['f1']:.3f} "
              f"| {fmt(time.time() - tc)} | elapsed {fmt(elapsed)} | ETA {fmt(eta)}")

    print(f"\nDone: ran {ran} cells in {fmt(time.time() - t0)} (total now {len(done)+ran}/{total}) -> {OUT}")


if __name__ == "__main__":
    main()
