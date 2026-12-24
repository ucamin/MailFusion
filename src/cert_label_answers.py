"""CERT r6.2 ground-truth labeller (enables the real-anomaly validation, Option A).

The CERT red-team "answers" files (answers/r6.2-*.csv) list the malicious events of each insider
scenario. Each row is:  activity,"{event-id}","MM/DD/YYYY HH:MM:SS","USER","PC",...
We use the first four fields only (robust to quoted/unquoted content).

From them we label CERT emails two ways:
  label_malicious   the email's event-id is itself a flagged malicious EMAIL event (exact, precise)
  label_insider     the email was sent by a flagged malicious user within that user's malicious
                    time window (broader: the insider's activity during their attack period)

CERT content is synthetic (templated), so this validates the BEHAVIOURAL channel on REAL anomalous
activity with NO injection — the test that removes the injection-circularity objection. Note the
CERT threat is insider exfiltration, not BEC; it validates the behavioural-deviation METHOD on real
anomalies, cross-threat.

Run:  MAILFUSION_DATASET=cert python src/cert_label_answers.py --answers /path/to/answers
Output: data/processed/cert/cert_malicious_labels.parquet (email_key, label_malicious,
        label_insider, malicious_user)
"""
import argparse
import csv
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402


def norm_id(s: str) -> str:
    return str(s).strip().strip("{}").strip().lower()


def read_answers(answers_dir: Path):
    mal_email_ids, mal_all_ids = set(), set()
    user_times: dict[str, list] = {}
    files = sorted(answers_dir.glob("r6.2-*.csv"))  # scenario event files only (not insiders.csv)
    if not files:
        sys.exit(f"No r6.2-*.csv answer files in {answers_dir}. Pass --answers.")
    for f in files:
        with open(f, newline="") as fh:
            for row in csv.reader(fh):
                if len(row) < 4:
                    continue
                act, eid, date, user = row[0].strip().lower(), norm_id(row[1]), row[2].strip(), row[3].strip()
                mal_all_ids.add(eid)
                if act == "email":
                    mal_email_ids.add(eid)
                t = pd.to_datetime(date, format="%m/%d/%Y %H:%M:%S", errors="coerce")
                if pd.notna(t):
                    user_times.setdefault(user, []).append(t)
    windows = {u: (min(ts), max(ts)) for u, ts in user_times.items() if ts}
    print(f"Answer files: {len(files)} | malicious users: {len(windows)} | "
          f"flagged email events: {len(mal_email_ids)} | all flagged events: {len(mal_all_ids)}")
    return mal_email_ids, windows


def main():
    ap = argparse.ArgumentParser()
    default_ans = (config.RAW_CERT / "answers") if config.RAW_CERT else None
    ap.add_argument("--answers", type=Path, default=default_ans)
    a = ap.parse_args()
    if config.DATASET != "cert":
        sys.exit("Run with MAILFUSION_DATASET=cert")
    ans = a.answers
    if ans is None or not ans.exists():
        alt = (config.RAW_CERT.parent / "answers") if config.RAW_CERT else None
        if alt and alt.exists():
            ans = alt
        else:
            sys.exit(f"Answers dir not found: {a.answers}. Pass --answers /path/to/answers")

    mal_email_ids, windows = read_answers(ans)

    msgs = pd.read_parquet(config.MESSAGES_CLEAN)
    user_col = next((c for c in ["x_from", "mailbox_owner", "user", "sender"] if c in msgs.columns), None)
    if user_col is None:
        sys.exit("No user column (x_from/mailbox_owner/user/sender) in messages.")
    key = msgs["email_key"].map(norm_id)
    msgs["label_malicious"] = key.isin(mal_email_ids).astype(int)

    users = msgs[user_col].astype(str).str.strip()
    dt = pd.to_datetime(msgs["date_utc"], utc=True).dt.tz_localize(None)
    insider = []
    for u, t in zip(users, dt):
        w = windows.get(u)
        insider.append(int(w is not None and pd.notna(t) and w[0] <= t <= w[1]))
    msgs["label_insider"] = insider
    msgs["malicious_user"] = users.where(users.isin(windows), "")

    out = msgs[["email_key", "label_malicious", "label_insider", "malicious_user"]].copy()
    dest = config.PROC / "cert_malicious_labels.parquet"
    out.to_parquet(dest, index=False)
    print(f"Labelled {len(out):,} CERT emails -> {dest}")
    print(f"  exact malicious emails : {int(out['label_malicious'].sum()):,}")
    print(f"  insider-window emails  : {int(out['label_insider'].sum()):,}")
    mal = out[out["malicious_user"].ne("")]
    print(f"  emails from malicious users (all time): {len(mal):,}")
    print(f"  distinct malicious users seen as senders: {mal['malicious_user'].nunique():,}")
    if int(out["label_insider"].sum()) == 0:
        print("  NOTE: no insider emails matched — check the user id format matches the answers "
              "(answers use USER ids like ACM2278; messages use", user_col, ")")


if __name__ == "__main__":
    main()
