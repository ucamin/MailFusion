import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


def parse_recipients(series: pd.Series) -> list[list[str]]:
    out = []
    for v in series.fillna(""):
        if isinstance(v, (list, tuple, np.ndarray)):
            items = [str(x).strip().lower() for x in v if str(x).strip()]
        else:
            s = str(v).strip()
            if not s:
                items = []
            else:
                items = [t.strip().lower() for t in s.replace(";", "|").replace(",", "|").split("|") if t.strip()]
        out.append(items)
    return out


def eval_scores(y_true: np.ndarray, scores: np.ndarray, name: str) -> dict:
    n_pos = int(y_true.sum())
    if n_pos == 0 or n_pos == len(y_true):
        return {"target": name, "n": len(y_true), "pos": n_pos, "roc_auc": np.nan, "pr_auc": np.nan}
    roc = roc_auc_score(y_true, scores)
    pr = average_precision_score(y_true, scores)
    order = np.argsort(-scores)
    y_sorted = y_true[order]
    res = {"target": name, "n": len(y_true), "pos": n_pos, "roc_auc": roc, "pr_auc": pr}
    for k in (100, 500, 1000, 5000):
        if k <= len(y_sorted):
            tp = int(y_sorted[:k].sum())
            res[f"prec@{k}"] = tp / k
            res[f"rec@{k}"] = tp / n_pos
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--messages", default="data/processed/cert/enron_messages.parquet")
    ap.add_argument("--labels", default="data/processed/cert/cert_malicious_labels.parquet")
    ap.add_argument("--out", default="reports/cert_option_a_behaviour.csv")
    args = ap.parse_args()

    cols = ["email_key", "sender", "to", "cc", "date_utc", "mailbox_owner"]
    m = pd.read_parquet(args.messages, columns=cols)
    l = pd.read_parquet(args.labels)
    df = m.merge(l, on="email_key", how="inner")

    df["date_utc"] = pd.to_datetime(df["date_utc"], utc=True, errors="coerce")
    df = df.dropna(subset=["date_utc"]).sort_values("date_utc").reset_index(drop=True)

    sender = df["sender"].fillna("").astype(str).str.strip().str.lower()
    to_list = parse_recipients(df["to"])
    cc_list = parse_recipients(df["cc"])

    df["sender_norm"] = sender
    df["n_to"] = [len(x) for x in to_list]
    df["n_cc"] = [len(x) for x in cc_list]
    df["n_recip"] = df["n_to"] + df["n_cc"]
    df["hour"] = df["date_utc"].dt.hour
    df["dow"] = df["date_utc"].dt.dayofweek
    df["is_off_hours"] = ((df["hour"] < 7) | (df["hour"] >= 19) | (df["dow"] >= 5)).astype(np.float32)

    # Primary recipient for pair history (first TO, else first CC, else "")
    primary_recip = [
        (to_list[i][0] if to_list[i] else (cc_list[i][0] if cc_list[i] else ""))
        for i in range(len(df))
    ]
    df["primary_recip"] = primary_recip
    df["pair"] = df["sender_norm"] + "->" + df["primary_recip"]

    # External recipient proxy (domain differs from sender domain)
    sender_dom = sender.str.split("@").str[-1]
    ext_flags = []
    for i, sd in enumerate(sender_dom):
        recips = to_list[i] + cc_list[i]
        if not recips or not sd:
            ext_flags.append(0.0)
        else:
            doms = [r.split("@")[-1] for r in recips if "@" in r]
            ext_flags.append(float(any(d != sd for d in doms)))
    df["has_ext_recip"] = np.array(ext_flags, dtype=np.float32)

    # Past-only (leak-free) behavioural features
    g_sender = df.groupby("sender_norm", sort=False)
    df["sender_cum_cnt"] = g_sender.cumcount().astype(np.float32)
    df["sender_prev_recip_mean"] = (
        g_sender["n_recip"].cumsum().shift(1).fillna(0.0) / np.maximum(df["sender_cum_cnt"], 1.0)
    ).astype(np.float32)
    df["sender_prev_offhrs_rate"] = (
        g_sender["is_off_hours"].cumsum().shift(1).fillna(0.0) / np.maximum(df["sender_cum_cnt"], 1.0)
    ).astype(np.float32)
    df["sender_prev_ext_rate"] = (
        g_sender["has_ext_recip"].cumsum().shift(1).fillna(0.0) / np.maximum(df["sender_cum_cnt"], 1.0)
    ).astype(np.float32)

    # Inter-arrival time per sender (hours)
    prev_ts = g_sender["date_utc"].shift(1)
    dt_hr = (df["date_utc"] - prev_ts).dt.total_seconds() / 3600.0
    df["sender_dt_hr"] = dt_hr.fillna(9999.0).clip(0.0, 9999.0).astype(np.float32)

    # Pair history count & novelty
    g_pair = df.groupby("pair", sort=False)
    df["pair_prev_cnt"] = g_pair.cumcount().astype(np.float32)
    df["pair_is_new"] = (df["pair_prev_cnt"] == 0).astype(np.float32)

    # Recipient burstiness (rolling 24h count via day bucket approximation for speed)
    df["day_bucket"] = (df["date_utc"].astype("int64") // (86400 * 10**9)).astype(np.int64)
    sender_day_cnt = df.groupby(["sender_norm", "day_bucket"])["email_key"].transform("count").astype(np.float32)
    df["sender_day_cnt"] = sender_day_cnt
    df["recip_ratio_vs_hist"] = (df["n_recip"] + 1.0) / (df["sender_prev_recip_mean"] + 1.0)

    feat_cols = [
        "n_to", "n_cc", "n_recip", "hour", "dow", "is_off_hours", "has_ext_recip",
        "sender_cum_cnt", "sender_prev_recip_mean", "sender_prev_offhrs_rate",
        "sender_prev_ext_rate", "sender_dt_hr", "pair_prev_cnt", "pair_is_new",
        "sender_day_cnt", "recip_ratio_vs_hist",
    ]
    X = df[feat_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)

    # Zero-shot / unsupervised behavioural anomaly score (z-style deviation)
    unsup_score = (
        0.4 * np.log1p(df["sender_day_cnt"].to_numpy())
        + 0.3 * df["pair_is_new"].to_numpy()
        + 0.2 * df["has_ext_recip"].to_numpy()
        + 0.1 * df["is_off_hours"].to_numpy()
    )

    rows = []
    for target in ("label_malicious", "label_insider"):
        y = df[target].to_numpy(dtype=np.int32)
        rows.append({"model": "unsup_behaviour_score", **eval_scores(y, unsup_score, target)})

        # Temporal 70/30 split evaluation
        cut = int(len(df) * 0.7)
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, class_weight="balanced"))
        clf.fit(X[:cut], y[:cut])
        p_temp = clf.predict_proba(X[cut:])[:, 1]
        rows.append({"model": "LogReg_temporal_70_30", **eval_scores(y[cut:], p_temp, target)})

        # GroupKFold by sender (tests generalization across unseen senders)
        groups = df["sender_norm"].to_numpy()
        gkf = GroupKFold(n_splits=5)
        oof = np.zeros(len(df), dtype=np.float64)
        for tr, va in gkf.split(X, y, groups):
            if y[tr].sum() == 0:
                continue
            m_gkf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, class_weight="balanced"))
            m_gkf.fit(X[tr], y[tr])
            oof[va] = m_gkf.predict_proba(X[va])[:, 1]
        rows.append({"model": "LogReg_GroupKFold5_sender", **eval_scores(y, oof, target)})

    out_df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out, index=False)
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
