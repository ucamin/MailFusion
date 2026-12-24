"""Week 3, step 2. Behavioural / relationship features. No email *content* semantics used here.

Design principle (v2): BEC is a TRUSTED sender acting out of character, so the signal is DEVIATION
from the sender's / pair's own baseline, not absolute descriptors. Every baseline is built from
history+train ONLY (pre-eval), and every pair/thread lookup is as-of (strictly before t), so nothing
leaks. Lexical/urgency keywords are deliberately excluded — those are the generator style fingerprint
and collapse cross-generator; behaviour stays generator-agnostic.

Features per row (sender -> primary recipient, at time t):
  absolute (kept):   first_contact, n_prior_pair, log_n_prior, days_since_last, send_hour,
                     send_hour_dev, day_of_week, is_weekend, n_recipients, n_cc
  temporal deviation: hour_z            (send hour vs sender's own hour mean/std)
                      off_usual_hours   (outside the sender's p10-p90 active window)
                      gap_ratio         (days_since_last / this pair's median gap, as-of)
                      log_gap_ratio
  volume deviation:   nrec_z, ncc_z     (recipient / cc counts vs sender's norm)
                      is_sole_recipient
  relationship novelty: new_recipient       (any recipient the sender never wrote to before)
                        new_recipient_frac  (fraction of the recipient set that is new)
  thread integrity:   forged_reply      ("Re:" subject but NO prior email in this pair)
                      is_reply, is_forward
  subject structure:  subject_len, subject_caps_ratio   (structural, NOT lexical content)

Recipient SETS: real emails -> to_pid+cc_pid from the clean table; attacks -> recipient_set from
attacks_filled when the injection-signature step added it, else [recipient_pid].

Run:  python src/w3_behavioural.py        (enron)  /  MAILFUSION_DATASET=cert ...
Output: w3_behavioural.parquet  (email_key, label, split, <features>)
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import config_attacks as ca  # noqa: E402
from s5_pair_index import PairHistory  # noqa: E402

DATASET = config.PROC / "w3_dataset.parquet"
OUT = config.PROC / "w3_behavioural.parquet"

FEATURES = [
    # absolute (kept for backward comparability)
    "first_contact", "n_prior_pair", "log_n_prior", "days_since_last", "send_hour",
    "send_hour_dev", "day_of_week", "is_weekend", "n_recipients", "n_cc",
    # deviation / novelty (v2)
    "hour_z", "off_usual_hours", "gap_ratio", "log_gap_ratio", "nrec_z", "ncc_z",
    "is_sole_recipient", "new_recipient", "new_recipient_frac", "forged_reply",
    "is_reply", "is_forward", "subject_len", "subject_caps_ratio",
]
_RE_REPLY = re.compile(r"^\s*re\s*:", re.I)
_RE_FWD = re.compile(r"^\s*(fw|fwd)\s*:", re.I)


def sender_profiles():
    """Per-sender baselines from history+train ONLY: hour mean/std/p10/p90, recipient/cc counts,
    and the set of recipients ever contacted. Leakage-safe (entirely before the eval window)."""
    df = pd.read_parquet(config.MESSAGES_CLEAN,
                         columns=["sender_pid", "to_pid", "cc_pid", "date_utc",
                                  "is_bulk", "valid_date", "split"])
    df = df[df["valid_date"] & ~df["is_bulk"] & df["split"].isin(["history", "train"])
            & df["sender_pid"].notna()]
    df["hour"] = df["date_utc"].dt.hour
    df["nrec"] = df["to_pid"].map(len) + df["cc_pid"].map(len)
    df["ncc"] = df["cc_pid"].map(len)
    g = df.groupby("sender_pid")
    prof = pd.DataFrame({
        "mean_hour": g["hour"].mean(), "std_hour": g["hour"].std().fillna(0.0),
        "p10_hour": g["hour"].quantile(0.10), "p90_hour": g["hour"].quantile(0.90),
        "mean_nrec": g["nrec"].mean(), "std_nrec": g["nrec"].std().fillna(0.0),
        "mean_ncc": g["ncc"].mean(), "std_ncc": g["ncc"].std().fillna(0.0),
    })
    recips = {s: set().union(*v) for s, v in
              df.assign(all_r=df["to_pid"].map(list) + df["cc_pid"].map(list))
                .groupby("sender_pid")["all_r"].apply(list).items()}
    return prof, recips


def recipient_sets():
    """email_key -> set of recipient pids. Real from the clean table; attacks from attacks_filled
    (recipient_set if the signature step added it, else the single primary recipient)."""
    rs = {}
    df = pd.read_parquet(config.MESSAGES_CLEAN, columns=["email_key", "to_pid", "cc_pid"])
    for k, to, cc in df.itertuples(index=False):
        rs[str(k)] = set(to) | set(cc)
    afp = ca.ATTACKS.with_name("attacks_filled.parquet")
    if afp.exists():
        a = pd.read_parquet(afp)
        has_set = "recipient_set" in a.columns
        for i in range(len(a)):
            row = a.iloc[i]
            s = set(row["recipient_set"]) if has_set else {row["recipient_pid"]}
            rs[f"atk_{i}"] = s
    return rs


def _z(x, mu, sd):
    return float((x - mu) / sd) if sd and sd > 1e-9 and pd.notna(mu) else 0.0


def pair_median_gap_days(ph, s, r, t):
    _, times = ph.as_of(s, r, t)
    if len(times) < 2:
        return None
    d = np.diff(np.sort(times)) / 8.64e13  # ns -> days
    return float(np.median(d)) if len(d) else None


def caps_ratio(txt):
    letters = [c for c in txt if c.isalpha()]
    return float(sum(c.isupper() for c in letters) / len(letters)) if letters else 0.0


def extract(df, ph, prof, recips, rset):
    P = prof.to_dict("index")
    rows = []
    for key, s, r, t, nrec, ncc, subj in df[
        ["email_key", "sender_pid", "recipient_pid", "timestamp",
         "n_recipients", "n_cc", "subject"]].itertuples(index=False):
        n_prior = ph.count_before(s, r, t)
        last = ph.last_before(s, r, t)
        days_since = (t - last).total_seconds() / 86400.0 if last is not None else 999.0
        hour = t.hour
        p = P.get(s, {})
        mh = p.get("mean_hour")
        hour_dev = abs(hour - mh) if pd.notna(mh) else 0.0
        hour_z = _z(hour, mh, p.get("std_hour"))
        p10, p90 = p.get("p10_hour"), p.get("p90_hour")
        off_hours = int(pd.notna(p10) and (hour < p10 or hour > p90))
        med_gap = pair_median_gap_days(ph, s, r, t)
        gap_ratio = float(days_since / med_gap) if (med_gap and med_gap > 0 and days_since < 999) else 1.0
        nrec_z = _z(nrec, p.get("mean_nrec"), p.get("std_nrec"))
        ncc_z = _z(ncc, p.get("mean_ncc"), p.get("std_ncc"))

        rs = rset.get(str(key), {r})
        hist_r = recips.get(s, set())
        others = rs - {s}
        new_frac = float(sum(x not in hist_r for x in others) / len(others)) if others else 0.0

        subj = subj or ""
        is_reply = int(bool(_RE_REPLY.match(subj)))
        rows.append((
            int(n_prior == 0), n_prior, float(np.log1p(n_prior)), float(days_since),
            hour, float(hour_dev), t.dayofweek, int(t.dayofweek >= 5), int(nrec), int(ncc),
            hour_z, off_hours, gap_ratio, float(np.log1p(abs(gap_ratio))), nrec_z, ncc_z,
            int(nrec <= 1), int(new_frac > 0), new_frac, int(is_reply and n_prior == 0),
            is_reply, int(bool(_RE_FWD.match(subj))), int(len(subj.split())), caps_ratio(subj),
        ))
    return pd.DataFrame(rows, columns=FEATURES, index=df.index)


def main():
    df = pd.read_parquet(DATASET)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    if "subject" not in df.columns:
        df["subject"] = ""
    ph = PairHistory.load(config.PAIR_INDEX)
    prof, recips = sender_profiles()
    rset = recipient_sets()
    feats = extract(df, ph, prof, recips, rset)
    out = pd.concat([df[["email_key", "label", "split"]].reset_index(drop=True),
                     feats.reset_index(drop=True)], axis=1)
    out.to_parquet(OUT, index=False)
    print(f"Behavioural features: {len(out):,} rows x {len(FEATURES)} features -> {OUT}")
    print("\nMean by label (attack=1 vs real=0):")
    print(out.groupby("label")[FEATURES].mean().round(3).T.to_string())


if __name__ == "__main__":
    main()
