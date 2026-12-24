"""Step 4. Clean dates, tag bulk mail, map addresses to people, assign time splits.

Run:  python src/s4_clean_window.py            (writes splits.json from config if missing)
      python src/s4_clean_window.py --force    (overwrite splits.json from config)
Look at reports/monthly_volume.png, edit DEFAULT_SPLITS in config.py if needed, rerun with --force.
Output: enron_clean.parquet, splits.json, reports/monthly_volume.csv/.png
"""
import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

BULK_RE = re.compile("|".join(config.BULK_SENDER_PATTERNS))
DROP_ADDRESSES = {"no_address@enron.com", "user@enron.com", "no.address@enron.com"}
UNKNOWN_SENDERS = {"no_address@enron.com", "no.address@enron.com", "user@enron.com"}
# Automated scheduling mail (e.g. the "Schedule Crawler" that used pete.davis@enron.com)
AUTOMATED_RE = re.compile(r"^\s*(schedule crawler:|start date:\s*\d{1,2}/\d{1,2}/\d{2,4};\s*(hourahead|dayahead))", re.I)


def bulk_reason(row) -> str:
    sender = row["sender"] if isinstance(row["sender"], str) else None
    if sender is None:
        return "no_sender"
    if sender in UNKNOWN_SENDERS:
        return "unknown_sender"
    subj = row["subject"] if isinstance(row["subject"], str) else ""
    xf = row["x_from"] if isinstance(row["x_from"], str) else ""
    if AUTOMATED_RE.search(subj) or "schedule crawler" in xf.lower():
        return "automated"
    if BULK_RE.search(sender.split("@")[0]):
        return "sender_pattern"
    if row["n_recipients"] > config.BULK_MAX_RECIPIENTS:
        return "many_recipients"
    return ""


def _lst(v) -> list:
    return [x for x in v if isinstance(x, str)] if v is not None and not isinstance(v, float) else []


def assign_split(ts: pd.Series, splits: dict) -> pd.Series:
    out = pd.Series("out", index=ts.index)
    for name, (start, end) in splits.items():
        m = (ts >= pd.Timestamp(start, tz="UTC")) & (ts < pd.Timestamp(end, tz="UTC"))
        out[m] = name
    return out


def load_splits(force: bool) -> dict:
    if config.SPLITS_JSON.exists() and not force:
        return json.loads(config.SPLITS_JSON.read_text())
    config.SPLITS_JSON.write_text(json.dumps(config.DEFAULT_SPLITS, indent=2))
    return config.DEFAULT_SPLITS


def clean(df: pd.DataFrame, amap: dict, splits: dict) -> pd.DataFrame:
    df = df.copy()
    df["sender"] = df["sender"].map(lambda a: a if isinstance(a, str) else None)
    df["to"] = df["to"].map(lambda xs: [x for x in _lst(xs) if x not in DROP_ADDRESSES])
    df["cc"] = df["cc"].map(lambda xs: [x for x in _lst(xs) if x not in DROP_ADDRESSES])
    df["n_recipients"] = df["to"].map(len) + df["cc"].map(len)
    lo, hi = pd.Timestamp(config.VALID_START, tz="UTC"), pd.Timestamp(config.VALID_END, tz="UTC")
    df["valid_date"] = df["date_utc"].notna() & (df["date_utc"] >= lo) & (df["date_utc"] <= hi)
    df["bulk_reason"] = df.apply(bulk_reason, axis=1)
    df["is_bulk"] = df["bulk_reason"] != ""
    pid = lambda a: amap.get(a, a)  # noqa: E731  unmapped addresses stand for themselves
    df["sender_pid"] = df["sender"].map(lambda a: pid(a) if a else None)
    df["to_pid"] = df["to"].map(lambda xs: list(dict.fromkeys(pid(x) for x in xs)))
    df["cc_pid"] = df["cc"].map(lambda xs: list(dict.fromkeys(pid(x) for x in xs)))
    df["split"] = assign_split(df["date_utc"], splits)
    df.loc[~df["valid_date"], "split"] = "invalid_date"
    return df


def monthly_report(df: pd.DataFrame, splits: dict):
    config.REPORTS.mkdir(parents=True, exist_ok=True)
    v = df[df["valid_date"]]
    m = v.groupby([v["date_utc"].dt.tz_localize(None).dt.to_period("M"), "is_bulk"]).size().unstack(fill_value=0)
    m.columns = ["non_bulk" if not c else "bulk" for c in m.columns]
    m.to_csv(config.REPORTS / "monthly_volume.csv")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(10, 4))
        x = m.index.to_timestamp()
        ax.bar(x, m.get("non_bulk", 0), width=25, label="non-bulk", color="#3b6ea5")
        ax.bar(x, m.get("bulk", 0), width=25, bottom=m.get("non_bulk", 0), label="bulk", color="#c9c9c9")
        for name, (s, _e) in splits.items():
            ax.axvline(pd.Timestamp(s), color="k", lw=0.8, ls="--")
            ax.text(pd.Timestamp(s), ax.get_ylim()[1] * 0.95, f" {name}", fontsize=8, va="top")
        ax.set_ylabel("Emails per month (unique)")
        ax.set_title("Enron volume by month with pilot split boundaries")
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(config.REPORTS / "monthly_volume.png", dpi=150)
    except ImportError:
        print("matplotlib not installed; skipped plot")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="overwrite splits.json from config.DEFAULT_SPLITS")
    a = ap.parse_args()
    splits = load_splits(a.force)
    amap = dict(pd.read_csv(config.ADDRESS_MAP)[["address", "person_id"]].itertuples(index=False))
    df = clean(pd.read_parquet(config.MESSAGES_UNIQUE), amap, splits)
    df.to_parquet(config.MESSAGES_CLEAN, index=False)
    monthly_report(df, splits)
    print(f"Invalid dates: {(~df['valid_date']).sum():,}")
    print(f"Bulk: {df['is_bulk'].sum():,} ({df['is_bulk'].mean():.1%})")
    print(df.loc[df["is_bulk"], "bulk_reason"].value_counts().to_string())
    pdv = df[(df["sender"] == "pete.davis@enron.com") & ~df["is_bulk"]]
    print(f"pete.davis@enron.com emails kept as non-bulk: {len(pdv):,}")
    print(pdv["subject"].str[:50].value_counts().head(5).to_string())
    print("Rows per split (non-bulk):")
    print(df[~df["is_bulk"]]["split"].value_counts().to_string())


if __name__ == "__main__":
    main()
