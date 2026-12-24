import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def to_list_col(series: pd.Series) -> list[list[str]]:
    out = []
    for v in series:
        if isinstance(v, (list, tuple, np.ndarray)):
            out.append([str(x).strip().lower() for x in v if str(x).strip()])
        elif pd.isna(v):
            out.append([])
        else:
            s = str(v).strip()
            out.append(
                [t.strip().lower() for t in s.replace(";", "|").replace(",", "|").split("|") if t.strip()]
            )
    return out


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    n_total = len(df)
    sender = df["sender"].fillna("").astype(str).str.strip().str.lower()
    to_l = to_list_col(df["to"])
    cc_l = to_list_col(df["cc"])

    feat = pd.DataFrame(index=df.index)
    feat["n_to"] = [len(x) for x in to_l]
    feat["n_cc"] = [len(x) for x in cc_l]
    feat["n_recip"] = feat["n_to"] + feat["n_cc"]
    feat["hour"] = df["date_utc"].dt.hour
    feat["dow"] = df["date_utc"].dt.dayofweek
    feat["is_off_hours"] = ((feat["hour"] < 7) | (feat["hour"] >= 19) | (feat["dow"] >= 5)).astype(np.float32)

    s_dom = sender.str.split("@").str[-1]
    ext_any, ext_ratio = [], []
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
    feat["has_ext_recip"] = np.array(ext_any, dtype=np.float32)
    feat["ext_recip_ratio"] = np.array(ext_ratio, dtype=np.float32)

    primary_recip = [(to_l[i][0] if to_l[i] else (cc_l[i][0] if cc_l[i] else "")) for i in range(n_total)]
    pair = sender + "->" + pd.Series(primary_recip, index=df.index)

    g_s = df.groupby(sender, sort=False)
    feat["sender_cum_cnt"] = g_s.cumcount().astype(np.float32)
    feat["sender_prev_recip_mean"] = (
        g_s["email_key"].transform(lambda s: s.index)  # placeholder replaced below
    )
    # Leak-free cumulative stats using sender grouping on feat columns
    sender_series = sender.to_numpy()
    tmp = pd.DataFrame({
        "sender": sender_series,
        "n_recip": feat["n_recip"].to_numpy(dtype=np.float32),
        "is_off_hours": feat["is_off_hours"].to_numpy(dtype=np.float32),
        "has_ext_recip": feat["has_ext_recip"].to_numpy(dtype=np.float32),
        "date_utc": df["date_utc"].to_numpy(),
    })
    gt = tmp.groupby("sender", sort=False)
    cum_cnt = gt.cumcount().to_numpy(dtype=np.float32)
    denom = np.maximum(cum_cnt, 1.0)

    feat["sender_prev_recip_mean"] = (
        gt["n_recip"].cumsum().shift(1).fillna(0.0).to_numpy(dtype=np.float32) / denom
    )
    feat["sender_prev_offhrs_rate"] = (
        gt["is_off_hours"].cumsum().shift(1).fillna(0.0).to_numpy(dtype=np.float32) / denom
    )
    feat["sender_prev_ext_rate"] = (
        gt["has_ext_recip"].cumsum().shift(1).fillna(0.0).to_numpy(dtype=np.float32) / denom
    )

    prev_ts = gt["date_utc"].shift(1)
    dt_hr = (df["date_utc"] - prev_ts).dt.total_seconds() / 3600.0
    feat["sender_dt_hr"] = dt_hr.fillna(9999.0).clip(0.0, 9999.0).to_numpy(dtype=np.float32)

    pair_prev_cnt = df.groupby(pair, sort=False).cumcount().to_numpy(dtype=np.float32)
    feat["pair_prev_cnt"] = pair_prev_cnt
    feat["pair_is_new"] = (pair_prev_cnt == 0).astype(np.float32)

    day_bucket = (df["date_utc"].astype("int64") // (86400 * 10**9)).astype(np.int64)
    feat["sender_day_cnt"] = (
        df.groupby([sender, day_bucket])["email_key"].transform("count").to_numpy(dtype=np.float32)
    )
    feat["recip_ratio_vs_hist"] = (feat["n_recip"] + 1.0) / (feat["sender_prev_recip_mean"] + 1.0)
    feat["ext_delta_vs_hist"] = feat["has_ext_recip"] - feat["sender_prev_ext_rate"]

    groups = {
        "recipients": ["n_to", "n_cc", "n_recip", "recip_ratio_vs_hist"],
        "timing": ["hour", "dow", "is_off_hours", "sender_dt_hr"],
        "external_domain": ["has_ext_recip", "ext_recip_ratio", "sender_prev_ext_rate", "ext_delta_vs_hist"],
        "history_novelty": ["sender_cum_cnt", "sender_prev_recip_mean", "sender_prev_offhrs_rate", "pair_prev_cnt", "pair_is_new"],
        "burstiness": ["sender_day_cnt"],
    }
    feat = feat.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return feat, groups


def eval_oof_gkf(X: np.ndarray, y: np.ndarray, groups: np.ndarray, n_splits: int = 5) -> tuple[dict, np.ndarray]:
    gkf = GroupKFold(n_splits=n_splits)
    oof = np.zeros(len(y), dtype=np.float64)
    coefs = []

    for tr, va in gkf.split(X, y, groups):
        if y[tr].sum() == 0:
            continue
        scaler = StandardScaler()
        X_tr = scaler.fit_transform(X[tr])
        X_va = scaler.transform(X[va])
        clf = LogisticRegression(max_iter=500, class_weight="balanced")
        clf.fit(X_tr, y[tr])
        oof[va] = clf.predict_proba(X_va)[:, 1]
        coefs.append(clf.coef_[0])

    n_pos = int(y.sum())
    base_rate = n_pos / max(len(y), 1)
    roc = roc_auc_score(y, oof)
    pr = average_precision_score(y, oof)

    order = np.argsort(-oof)
    y_s = y[order]
    k1 = max(1, int(len(y_s) * 0.01))
    prec1 = float(y_s[:k1].mean())
    rec1 = float(y_s[:k1].sum() / max(n_pos, 1))
    lift1 = prec1 / max(base_rate, 1e-12)

    mean_coef = np.mean(coefs, axis=0) if coefs else np.zeros(X.shape[1])
    return {"roc_auc": roc, "pr_auc": pr, "prec_1pct": prec1, "rec_1pct": rec1, "lift_1pct": lift1}, mean_coef


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--messages", default="data/processed/cert/enron_messages.parquet")
    ap.add_argument("--labels", default="data/processed/cert/cert_malicious_labels.parquet")
    ap.add_argument("--target", default="label_insider", choices=["label_insider", "label_malicious"])
    ap.add_argument("--out-dir", default="reports/cert_ablation")
    args = ap.parse_args()

    cols = ["email_key", "sender", "to", "cc", "date_utc"]
    m = pd.read_parquet(args.messages, columns=cols)
    l = pd.read_parquet(args.labels)
    df = m.merge(l, on="email_key", how="inner")

    df["date_utc"] = pd.to_datetime(df["date_utc"], utc=True, errors="coerce")
    df = df.dropna(subset=["date_utc"]).sort_values("date_utc").reset_index(drop=True)

    feat, groups = build_features(df)
    all_cols = list(feat.columns)
    y = df[args.target].to_numpy(dtype=np.int32)

    sender_norm = df["sender"].fillna("").astype(str).str.strip().str.lower().to_numpy()
    mal_user = df["malicious_user"].fillna("").astype(str).str.strip().str.upper().to_numpy()
    alias_groups = np.where(mal_user != "", "MAL_" + mal_user, "SND_" + sender_norm)

    base_metrics, base_coef = eval_oof_gkf(feat.to_numpy(dtype=np.float32), y, alias_groups)
    rows = [{"ablation": "ALL_FEATURES", "dropped_cols": 0, **base_metrics}]

    for g_name, g_cols in groups.items():
        keep_cols = [c for c in all_cols if c not in set(g_cols)]
        X_sub = feat[keep_cols].to_numpy(dtype=np.float32)
        metrics, _ = eval_oof_gkf(X_sub, y, alias_groups)
        rows.append({
            "ablation": f"drop_{g_name}",
            "dropped_cols": len(g_cols),
            **metrics,
            "delta_roc": metrics["roc_auc"] - base_metrics["roc_auc"],
            "delta_pr": metrics["pr_auc"] - base_metrics["pr_auc"],
            "delta_lift_1pct": metrics["lift_1pct"] - base_metrics["lift_1pct"],
        })

    abl_df = pd.DataFrame(rows).sort_values("roc_auc", ascending=True)
    coef_df = pd.DataFrame({"feature": all_cols, "mean_std_coef": base_coef}).sort_values(
        "mean_std_coef", key=np.abs, ascending=False
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    abl_df.to_csv(out_dir / f"lofo_{args.target}.csv", index=False)
    coef_df.to_csv(out_dir / f"coefs_{args.target}.csv", index=False)

    print(f"\n=== Leave-One-Group-Out Ablation ({args.target}, alias-safe 5-fold GroupKFold) ===")
    print(abl_df.to_string(index=False))
    print(f"\n=== Top Standardized Coefficients ({args.target}) ===")
    print(coef_df.head(12).to_string(index=False))


if __name__ == "__main__":
    main()
