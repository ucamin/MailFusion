"""Step 2. Remove duplicate copies of the same email across folders and mailboxes.

Key = sender + sorted(to+cc) + time to the minute + normalised subject + hash(new text).
Message-ID alone is not used: Enron copies of one email often carry different IDs.

Run:  python src/s2_dedup.py
Output: enron_messages.parquet (one row per email), enron_copies.parquet (all copies)
"""
import hashlib
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
from textutil import normalise_subject, text_hash  # noqa: E402


def _s(v) -> str:
    """Missing values may arrive as None or NaN depending on pandas version."""
    return v if isinstance(v, str) else ""


def _lst(v) -> list:
    return [x for x in v if isinstance(x, str)] if v is not None and not isinstance(v, float) else []


def dedup_key(row) -> str:
    recips = "|".join(sorted(set(_lst(row["to"]) + _lst(row["cc"]))))
    minute = row["date_utc"].floor("min").isoformat() if pd.notna(row["date_utc"]) else "NaT"
    parts = [_s(row["sender"]), recips, minute, _s(row["subject_norm"]), _s(row["body_hash"])]
    return hashlib.sha1("\x1f".join(parts).encode("utf-8")).hexdigest()


def dedup(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = df.copy()
    df["subject_norm"] = df["subject"].map(normalise_subject)
    df["body_hash"] = df["body_new"].map(text_hash)
    df["email_key"] = df.apply(dedup_key, axis=1)
    # Prefer the copy in a sent folder (closest to the sender's original).
    df["is_sent_folder"] = df["folder"].str.contains("sent", na=False)

    copies = df[["email_key", "mailbox_owner", "folder", "file_path", "message_id", "is_sent_folder"]].copy()

    df = df.sort_values(["email_key", "is_sent_folder", "file_path"], ascending=[True, False, True])
    agg = df.groupby("email_key").agg(
        n_copies=("file_path", "size"),
        owners=("mailbox_owner", lambda s: sorted(set(s))),
    )
    unique = df.drop_duplicates("email_key", keep="first").set_index("email_key").join(agg).reset_index()
    return unique, copies


def main():
    raw = pd.read_parquet(config.MESSAGES_RAW_DIR)
    print(f"Raw rows: {len(raw):,}")
    unique, copies = dedup(raw)
    unique.to_parquet(config.MESSAGES_UNIQUE, index=False)
    copies.to_parquet(config.COPIES, index=False)
    print(f"Unique emails: {len(unique):,}  (removed {len(raw) - len(unique):,} duplicate copies)")
    print(f"Emails with missing/invalid date: {unique['date_utc'].isna().sum():,}")
    print(f"Emails with missing sender: {unique['sender'].isna().sum():,}")


if __name__ == "__main__":
    main()
