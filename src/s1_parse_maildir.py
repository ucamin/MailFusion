"""Step 1. Parse every Enron maildir file into parquet shards.

Run:  python src/s1_parse_maildir.py [--root PATH] [--workers 8]
Output: data/processed/enron/messages_raw/part-XXXX.parquet
"""
import argparse
import email
import os
import sys
from email import policy
from email.utils import parsedate_to_datetime
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
from progress import Progress  # noqa: E402
from textutil import new_text_only, normalise_address, parse_address_list  # noqa: E402

SHARD_ROWS = 50_000


def _decode_body(msg) -> str:
    if msg.is_multipart():
        parts = [p for p in msg.walk() if p.get_content_type() == "text/plain"]
    else:
        parts = [msg]
    chunks = []
    for p in parts:
        payload = p.get_payload(decode=True)
        if payload is None:
            payload = (p.get_payload() or "").encode("utf-8", "ignore") if isinstance(p.get_payload(), str) else b""
        charset = p.get_content_charset() or "latin-1"
        try:
            chunks.append(payload.decode(charset, errors="replace"))
        except LookupError:
            chunks.append(payload.decode("latin-1", errors="replace"))
    return "\n".join(chunks)


def _parse_date(value: str | None):
    if not value:
        return None
    try:
        dt = parsedate_to_datetime(value.split("(")[0].strip())
    except (TypeError, ValueError, IndexError):
        return None
    if dt is None:
        return None
    if dt.tzinfo is None:
        return None  # unknown zone: do not guess
    return pd.Timestamp(dt).tz_convert("UTC")


def parse_file(args):
    path_str, root_str = args
    p, root = Path(path_str), Path(root_str)
    try:
        raw = p.read_bytes()
    except OSError:
        return None
    msg = email.message_from_bytes(raw, policy=policy.compat32)
    rel = p.relative_to(root).parts
    body = _decode_body(msg)
    h = lambda k: (str(msg.get(k)) if msg.get(k) is not None else None)  # noqa: E731
    return {
        "file_path": str(Path(*rel)),
        "mailbox_owner": rel[0],
        "folder": "/".join(rel[1:-1]).lower(),
        "message_id": (h("Message-ID") or "").strip(),
        "date_raw": h("Date"),
        "date_utc": _parse_date(h("Date")),
        "sender": normalise_address(h("From")),
        "to": parse_address_list(h("To")),
        "cc": parse_address_list(h("Cc")),
        "bcc": parse_address_list(h("Bcc")),
        "x_from": h("X-From"),
        "x_to": h("X-To"),
        "x_cc": h("X-cc"),
        "x_folder": h("X-Folder"),
        "x_origin": h("X-Origin"),
        "subject": h("Subject") or "",
        "in_reply_to": h("In-Reply-To"),
        "references": h("References"),
        "body_raw": body,
        "body_new": new_text_only(body),
    }


def iter_files(root: Path):
    for dirpath, _dirs, files in os.walk(root):
        for f in files:
            yield str(Path(dirpath) / f)


def write_shard(rows, out_dir: Path, idx: int):
    df = pd.DataFrame(rows)
    df["date_utc"] = pd.to_datetime(df["date_utc"], utc=True)
    df.to_parquet(out_dir / f"part-{idx:04d}.parquet", index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=config.RAW_ENRON)
    ap.add_argument("--out", type=Path, default=config.MESSAGES_RAW_DIR)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()

    if not a.root.exists():
        sys.exit(f"Not found: {a.root}. Extract the tarball so that this folder holds allen-p/, arnold-j/, ...")
    a.out.mkdir(parents=True, exist_ok=True)
    for old in a.out.glob("part-*.parquet"):
        old.unlink()

    files = list(iter_files(a.root))
    print(f"Found {len(files):,} files under {a.root}")
    rows, shard, n_ok, n_fail = [], 0, 0, 0
    bar = Progress(len(files), "Parsing maildir", every=1000)
    with Pool(a.workers) as pool:
        for r in pool.imap_unordered(parse_file, ((f, str(a.root)) for f in files), chunksize=500):
            if r is None:
                n_fail += 1
            else:
                rows.append(r)
                n_ok += 1
                if len(rows) >= SHARD_ROWS:
                    write_shard(rows, a.out, shard)
                    shard, rows = shard + 1, []
            bar.set_postfix(ok=n_ok, fail=n_fail, shards=shard)
            bar.update()
    bar.close()
    if rows:
        write_shard(rows, a.out, shard)
    print(f"Parsed {n_ok:,} messages; {n_fail:,} unreadable files. Shards in {a.out}")


if __name__ == "__main__":
    main()
