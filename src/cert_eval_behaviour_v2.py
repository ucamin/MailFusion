import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline


def to_list_col(series: pd.Series) -> list[list[str]]:
    out = []
    for v in series:
        if isinstance(v, (list, tuple, np.ndarray)):
            out.append([str(x).strip().lower() for x in v if str(x).strip()])
        elif pd.isna(v):
            out.append([])
        else:
            s = str(v).strip()
            out.append([t.strip().lower() for t in s.replace(";", "|").replace(",", "|").split("|") if t.strip()])
    return out


def metrics_row(model_name: str, target: str, y: np.ndarray, scores: np.ndarray, n_total: int) -> dict:
    n_pos = int(y.sum())
    base_rate = n_pos / max(len(y), 1)
    row = {
        "model": model_name,
        "target": target,
        "n_eval": len(y),
        "pos_eval": n_pos,
        "base_rate": base_rate,
        "roc_auc": roc_auc_score(y, scores) if 0 < n_pos < len(y) else np.nan,
        "pr_auc": average_precision_score(y, scores) if 0 < n_pos < len(y) else np.nan,
    }
    order = np.argsort(-scores)
    y_s = y[order]
    for frac, tag in [(0.01, "1pct"), (0.05, "5pct")]:
        k = max(1, int(len(y_s) * frac))
        prec = float(y_s[:k].mean())
        rec = float(y_s[:k].sum() / max(n_pos, 1))
        row[f"prec_{tag}"] = prec
        row[f"rec_{tag}"] = rec
        row[f"lift_{tag}"] = prec / max(base_rate, 1e-12)
    for k in (500, 5000):
        if k <= len(y_s):
            prec = float(y_s[:k].mean())
            rec = float(y_s[:k].sum() / max(n_pos, 1))
            row[f"prec@{k}"] = prec
            row[f"rec@{k}"] = rec
            row[f"lift@{k}"] = prec / max(base_rate, 1e-12)
    row["total_corpus_n"] = n_total
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--messages", default="data/processed/cert/enron_messages.parquet")
    ap.add_argument("--labels", default="data/processed/cert/cert_malicious_labels.parquet")
    ap.add_argument("--out", default="reports/cert_option_a_v2.csv")
    args = ap.parse_args()

    cols = ["email_key", "sender", "to", "cc", "date_utc"]
    m = pd.read_parquet(args.messages, columns=cols)
    l = pd.read_parquet(args.labels)
    df = m.merge(l, on="email_key", how="inner")

    df["date_utc"] = pd.to_datetime(df["date_utc"], utc=True, errors="coerce")
    df = df.dropna(subset=["date_utc"]).sort_values("date_utc").reset_index(drop=True)
    n_total = len(df)

    sender = df["sender"].fillna("").astype(str).str.strip().str.lower()
    to_l = to_list_col(df["to"])
    cc_l = to_list_col(df["cc"])

    df["sender_norm"] = sender
    df["n_to"] = [len(x) for x in to_l]
    df["n_cc"] = [len(x) for x in cc_l]
    df["n_recip"] = df["n_to"] + df["n_cc"]
    df["hour"] = df["date_utc"].dt.hour
    df["dow"] = df["date_utc"].dt.dayofweek
    df["is_off_hours"] = ((df["hour"] < 7) | (df["hour"] >= 19) | (df["dow"] >= 5)).astype(np.float32)

    s_dom = sender.str.split("@").str[-1]
    ext_any = []
    ext_ratio = []
    for i, sd in enumerate(s_dom):
        recips = to_l[i] + cc_l[i]
        if not recips or not sd:
            ext_any.append(0.0)
            ext_ratio.append(0.0)
        else:
            doms = [r.split("@")[-1] for r in recips if "@" in r]
            n_ext = sum(1 for d in doms if d != sd)
            ext_any.append(float(n_ext > 0))
            ext_ratio.append(float(n_ext / max(len(doms), 1)))
    df["has_ext_recip"] = np.array(ext_any, dtype=np.float32)
    df["ext_recip_ratio"] = np.array(ext_ratio, dtype=np.float32)

    primary_recip = [(to_l[i][0] if to_l[i] else (cc_l[i][0] if cc_l[i] else "")) for i in range(n_total)]
    df["pair"] = df["sender_norm"] + "->" + pd.Series(primary_recip)

    g_s = df.groupby("sender_norm", sort=False)
    df["sender_cum_cnt"] = g_s.cumcount().astype(np.float32)
    df["sender_prev_recip_mean"] = (g_s["n_recip"].cumsum().shift(1).fillna(0.0) / np.maximum(df["sender_cum_cnt"], 1.0)).astype(np.float32)
    df["sender_prev_offhrs_rate"] = (g_s["is_off_hours"].cumsum().shift(1).fillna(0.0) / np.maximum(df["sender_cum_cnt"], 1.0)).astype(np.float32)
    df["sender_prev_ext_rate"] = (g_s["has_ext_recip"].cumsum().shift(1).fillna(0.0) / np.maximum(df["sender_cum_cnt"], 1.0)).astype(np.float32)

    prev_ts = g_s["date_utc"].shift(1)
    df["sender_dt_hr"] = ((df["date_utc"] - prev_ts).dt.total_seconds() / 3600.0).fillna(9999.0).clip(0.0, 9999.0).astype(np.float32)

    g_p = df.groupby("pair", sort=False)
    df["pair_prev_cnt"] = g_p.cumcount().astype(np.float32)
    df["pair_is_new"] = (df["pair_prev_cnt"] == 0).astype(np.float32)

    day_bucket = (df["date_utc"].astype("int64") // (86400 * 10**9)).astype(np.int64)
    df["sender_day_cnt"] = df.groupby([df["sender_norm"], day_bucket])["email_key"].transform("count").astype(np.float32)
    df["recip_ratio_vs_hist"] = (df["n_recip"] + 1.0) / (df["sender_prev_recip_mean"] + 1.0)
    df["ext_delta_vs_hist"] = df["has_ext_recip"] - df["sender_prev_ext_rate"]

    feat_cols = [
        "n_to", "n_cc", "n_recip", "hour", "dow", "is_off_hours",
        "has_ext_recip", "ext_recip_ratio", "sender_cum_cnt",
        "sender_prev_recip_mean", "sender_prev_offhrs_rate", "sender_prev_ext_rate",
        "sender_dt_hr", "pair_prev_cnt", "pair_is_new", "sender_day_cnt",
        "recip_ratio_vs_hist", "ext_delta_vs_hist",
    ]
    X = df[feat_cols].replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)

    unsup_pos = (
        0.4 * np.log1p(df["sender_day_cnt"].to_numpy())
        + 0.3 * df["pair_is_new"].to_numpy()
        + 0.2 * df["has_ext_recip"].to_numpy()
        + 0.1 * df["is_off_hours"].to_numpy()
    )

    # Canonical alias-safe group for GroupKFold
    mal_user = df["malicious_user"].fillna("").astype(str).str.strip().str.upper()
    groups = np.where(mal_user != "", "MAL_" + mal_user, "SND_" + df["sender_norm"].to_numpy())

    rows = []
    cut = int(n_total * 0.7)

    for target in ("label_insider", "label_malicious"):
        y = df[target].to_numpy(dtype=np.int32)

        rows.append(metrics_row("unsup_raw", target, y, unsup_pos, n_total))
        rows.append(metrics_row("unsup_negated", target, y, -unsup_pos, n_total))

        lr_temp = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, class_weight="balanced"))
        lr_temp.fit(X[:cut], y[:cut])
        rows.append(metrics_row("LogReg_temporal_70_30", target, y[cut:], lr_temp.predict_proba(X[cut:])[:, 1], n_total))

        hgb_temp = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.06, max_leaf_nodes=31, random_state=42)
        hgb_temp.fit(X[:cut], y[:cut])
        rows.append(metrics_row("HGB_temporal_70_30", target, y[cut:], hgb_temp.predict_proba(X[cut:])[:, 1], n_total))

        gkf = GroupKFold(n_splits=5)
        oof_lr = np.zeros(n_total, dtype=np.float64)
        oof_hgb = np.zeros(n_total, dtype=np.float64)
        for tr, va in gkf.split(X, y, groups):
            if y[tr].sum() == 0:
                continue
            m_lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, class_weight="balanced"))
            m_lr.fit(X[tr], y[tr])
            oof_lr[va] = m_lr.predict_proba(X[va])[:, 1]

            m_hgb = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.06, max_leaf_nodes=31, random_state=42)
            m_hgb.fit(X[tr], y[tr])
            oof_hgb[va] = m_hgb.predict_proba(X[va])[:, 1]

        rows.append(metrics_row("LogReg_GroupKFold5_alias_safe", target, y, oof_lr, n_total))
        rows.append(metrics_row("HGB_GroupKFold5_alias_safe", target, y, oof_hgb, n_total))

    out_df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out, index=False)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.width", 220)
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()
