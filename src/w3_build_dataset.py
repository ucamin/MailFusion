"""Week 3, step 1. Assemble the labelled modelling set.

One row per email, classified at the (sender -> primary recipient) pair.
  Negatives: real emails in the eval splits (val/test/test_shift), non-bulk, valid date.
  Positives: the injected attacks (attacks_filled.parquet), split by their insert time.

Realistic prevalence is kept as-is (attacks are rare vs real mail).

Run:  python src/w3_build_dataset.py                 # enron
      MAILFUSION_DATASET=cert python src/w3_build_dataset.py
Output: w3_dataset.parquet  [email_key, timestamp, sender_pid, recipient_pid, body, label,
                             split, n_recipients, n_cc, subject, source, attack_type]
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import config_attacks as ca  # noqa: E402

DATASET = config.PROC / "w3_dataset.parquet"
EVAL_SPLITS = ["val", "test", "test_shift"]


def assign_split(ts: pd.Series, splits: dict) -> pd.Series:
    out = pd.Series("out", index=ts.index)
    for name, (s, e) in splits.items():
        m = (ts >= pd.Timestamp(s, tz="UTC")) & (ts < pd.Timestamp(e, tz="UTC"))
        out[m] = name
    return out


def build_negatives(splits: dict) -> pd.DataFrame:
    df = pd.read_parquet(config.MESSAGES_CLEAN)
    df = df[df["valid_date"] & ~df["is_bulk"] & df["sender_pid"].notna()]
    df = df[df["split"].isin(EVAL_SPLITS)]
    df = df[df["to_pid"].map(len) > 0]
    out = pd.DataFrame({
        "email_key": df["email_key"].astype(str),
        "timestamp": df["date_utc"],
        "sender_pid": df["sender_pid"],
        "recipient_pid": df["to_pid"].map(lambda xs: xs[0]),
        "body": df["body_new"].fillna(""),
        "split": df["split"],
        "n_recipients": df["to_pid"].map(len) + df["cc_pid"].map(len),
        "n_cc": df["cc_pid"].map(len),
        "subject": df.get("subject", pd.Series("", index=df.index)).fillna(""),
    })
    out["label"] = 0
    out["source"] = "real"
    out["attack_type"] = ""
    out["generator_model"] = ""
    return out


def build_positives(splits: dict) -> pd.DataFrame:
    path = ca.ATTACKS.with_name("attacks_filled.parquet")
    if not path.exists():
        path = ca.ATTACKS
    if not path.exists():
        print("  No attacks found; dataset will be negatives only.")
        return pd.DataFrame()
    a = pd.read_parquet(path)
    out = pd.DataFrame({
        "email_key": ["atk_" + str(i) for i in range(len(a))],
        "timestamp": pd.to_datetime(a["date_utc"], utc=True),
        "sender_pid": a["sender_pid"],
        "recipient_pid": a["recipient_pid"],
        "body": a["body_new"].fillna(""),
        "n_recipients": a["n_recipients"] if "n_recipients" in a else 1,
        "n_cc": a["n_cc"] if "n_cc" in a else 0,
        "subject": a.get("subject", pd.Series("", index=a.index)).fillna(""),
        "attack_type": a.get("attack_type", pd.Series("", index=a.index)),
        "generator_model": a.get("generator_model", pd.Series("", index=a.index)),
    })
    out["split"] = assign_split(out["timestamp"], splits).values
    out["label"] = 1
    out["source"] = "attack"
    return out


def main():
    splits = json.loads(config.SPLITS_JSON.read_text())
    neg = build_negatives(splits)
    pos = build_positives(splits)
    both = pd.concat([neg, pos], ignore_index=True)
    both = both[both["split"].isin(EVAL_SPLITS)].reset_index(drop=True)
    both.to_parquet(DATASET, index=False)

    print(f"Modelling set: {len(both):,} rows -> {DATASET}")
    print(both.groupby(["split", "label"]).size().unstack(fill_value=0).to_string())
    prev = both.groupby("split")["label"].mean()
    print("\nAttack prevalence per split:")
    print((prev.map(lambda x: f"{x:.4%}")).to_string())


if __name__ == "__main__":
    main()
