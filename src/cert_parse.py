"""CERT r6.2 parser -> same schema as Enron's enron_messages.parquet.

CERT email.csv is ~11M rows of per-user email EVENTS. activity='Send' is the sender's record
of an outgoing email (one row = one email); 'View' is a recipient reading it. We keep Send
rows only and build the sender->recipient graph from them. Streamed in chunks (big file).

Columns in email.csv: id,date,user,pc,to,cc,bcc,from,activity,size,attachments,content
Output columns match what s4/s5/s6 expect: email_key, sender, to, cc, date_utc, subject,
body_new, body_raw, x_from, mailbox_owner, folder, message_id, is_sent_folder.

Run:  MAILFUSION_DATASET=cert python src/cert_parse.py
Output: data/processed/cert/enron_messages.parquet (+ enron_copies.parquet)
"""
import argparse
import sys
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
from progress import Progress  # noqa: E402

CHUNK = 500_000


def split_addrs(val) -> list:
    if not isinstance(val, str) or not val.strip():
        return []
    out, seen = [], set()
    for a in val.replace(",", ";").split(";"):
        a = a.strip().lower()
        if a and "@" in a and a not in seen:
            seen.add(a)
            out.append(a)
    return out


def process_chunk(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df["activity"].str.strip().str.lower() == "send"].copy()
    if df.empty:
        return df
    df["date_utc"] = pd.to_datetime(df["date"], format="%m/%d/%Y %H:%M:%S",
                                    errors="coerce").dt.tz_localize("UTC")
    df["sender"] = df["from"].str.strip().str.lower()
    df["to"] = df["to"].map(split_addrs)
    cc = df["cc"].map(split_addrs)
    bcc = df["bcc"].map(split_addrs)
    df["cc"] = [c + b for c, b in zip(cc, bcc)]
    df["subject"] = ""                       # CERT email has no subject field
    df["body_raw"] = df["content"].fillna("")
    df["body_new"] = df["body_raw"]
    df["x_from"] = df["user"].str.strip()    # the sending user_id
    df["mailbox_owner"] = df["x_from"]
    df["folder"] = "sent"
    df["is_sent_folder"] = True
    df["email_key"] = df["id"].str.strip()
    df["message_id"] = df["email_key"]
    return df[["email_key", "sender", "to", "cc", "date_utc", "subject", "body_new", "body_raw",
               "x_from", "mailbox_owner", "folder", "is_sent_folder", "message_id"]]


SCHEMA = pa.schema([
    ("email_key", pa.string()), ("sender", pa.string()),
    ("to", pa.list_(pa.string())), ("cc", pa.list_(pa.string())),
    ("date_utc", pa.timestamp("us", tz="UTC")), ("subject", pa.string()),
    ("body_new", pa.string()), ("body_raw", pa.string()), ("x_from", pa.string()),
    ("mailbox_owner", pa.string()), ("folder", pa.string()),
    ("is_sent_folder", pa.bool_()), ("message_id", pa.string()),
])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--email", type=Path, default=(config.RAW_CERT / "email.csv") if config.RAW_CERT else None)
    a = ap.parse_args()
    if config.DATASET != "cert":
        sys.exit("Run with MAILFUSION_DATASET=cert")
    if not a.email or not a.email.exists():
        sys.exit(f"Not found: {a.email}. Extract r6.2 so email.csv is at {config.RAW_CERT}")

    total_lines = sum(1 for _ in open(a.email, "rb")) - 1
    print(f"email.csv rows: {total_lines:,} (events; keeping activity=Send)")
    writer = pq.ParquetWriter(config.MESSAGES_UNIQUE, SCHEMA)
    bar = Progress(total_lines, "Parsing CERT email.csv", every=CHUNK)
    n_send, n_baddate = 0, 0
    reader = pd.read_csv(a.email, chunksize=CHUNK, dtype=str, keep_default_na=False,
                         usecols=["id", "date", "user", "to", "cc", "bcc", "from", "activity", "content"])
    try:
        for chunk in reader:
            out = process_chunk(chunk)
            if not out.empty:
                n_baddate += int(out["date_utc"].isna().sum())
                out = out[out["date_utc"].notna()]
                writer.write_table(pa.Table.from_pandas(out, schema=SCHEMA, preserve_index=False))
                n_send += len(out)
            bar.update(len(chunk))
    finally:
        bar.close()
        writer.close()
    print(f"Kept {n_send:,} Send emails -> {config.MESSAGES_UNIQUE}")
    print(f"Dropped {n_baddate:,} rows with unparseable dates")
    print("Note: CERT has no cross-folder duplicates, so no dedup/copies step is needed.")


if __name__ == "__main__":
    main()
