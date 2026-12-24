"""Step 6. Sanity statistics for the data card.

Run:  python src/s6_data_report.py
Output: reports/data_stats.md (paste into reports/DATA_CARD.md)
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402


def main():
    # CERT has no raw shard dir (parsed straight to the unique file); fall back to it.
    if config.MESSAGES_RAW_DIR.exists():
        raw_n = len(pd.read_parquet(config.MESSAGES_RAW_DIR, columns=["file_path"]))
    else:
        raw_n = len(pd.read_parquet(config.MESSAGES_UNIQUE, columns=["email_key"]))
    df = pd.read_parquet(config.MESSAGES_CLEAN)
    people = pd.read_csv(config.PEOPLE)
    splits = json.loads(config.SPLITS_JSON.read_text())
    nb = df[df["valid_date"] & ~df["is_bulk"]]
    owners = set(people["person_id"])
    internal = nb["sender"].str.endswith("@enron.com", na=False)
    owner_sent = nb["sender_pid"].isin(owners)
    lines = [
        "# Enron data statistics (auto-generated)",
        "",
        f"- Files parsed: {raw_n:,}",
        f"- Unique emails after dedup: {len(df):,}",
        f"- Invalid or missing dates: {(~df['valid_date']).sum():,}",
        f"- Bulk-tagged: {df['is_bulk'].sum():,} ({df['is_bulk'].mean():.1%})",
        f"- Non-bulk, valid-date emails: {len(nb):,}",
        f"- Sent by an @enron.com address: {internal.mean():.1%}",
        f"- Sent by a mailbox owner: {owner_sent.mean():.1%}",
        f"- Distinct senders (person ids): {nb['sender_pid'].nunique():,}",
        f"- Mailbox owners: {len(owners)}; with role: {people.get('title', pd.Series(dtype=str)).notna().sum()}",
        f"- Median recipients per email: {nb['n_recipients'].median():.0f}",
        "",
        "## Splits (non-bulk, valid date)",
        "",
        "| split | from | to | emails |",
        "|---|---|---|---|",
    ]
    counts = nb["split"].value_counts()
    for name, (s, e) in splits.items():
        lines.append(f"| {name} | {s} | {e} | {counts.get(name, 0):,} |")
    lines.append(f"| out of window | | | {counts.get('out', 0):,} |")
    ps = config.REPORTS / "pair_history_summary.txt"
    if ps.exists():
        lines += ["", "## Pair history", "", "```", ps.read_text().strip(), "```"]
    out = config.REPORTS / "data_stats.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
