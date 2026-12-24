"""Week 2 add-on. Give injected attacks REALISTIC BEC behavioural signatures.

The deviation features in w3_behavioural v2 (new recipient, off-hours, forged reply, cadence break)
can only help if the attacks actually behave like compromised-account BEC. The base injection samples
metadata to look normal, so those features have nothing to detect. This step adds partial, realistic
signatures so behaviour has real signal — WITHOUT becoming a trivial tell.

It post-processes attacks_filled.parquet and adds:
  recipient_set    [primary recipient] + (sometimes) an attacker-added external recipient
  off_hours        (sometimes) send time shifted into the small hours, date unchanged
  forged_reply_flag, subject prefixed "Re:" for positions that impersonate a reply

Idempotent: backs up to attacks_filled_presign.parquet on first run and always recomputes from that
backup, so re-running (or changing the probabilities) never compounds.

!!! TWO THINGS YOU MUST DO AFTER RUNNING THIS !!!
  1. These probabilities are DESIGN CHOICES — pre-register them like your GO/STOP rules. They are
     deliberately PARTIAL (not every attack, and real mail has base rates too) so no single rule
     separates classes. Tune them in SIG below and justify them.
  2. RE-RUN THE LEAKAGE TESTS (w2_leakage_tests.py, and the S1 style baseline). Adding a signature
     can create a detectable tell that inflates results. If a surface/style baseline now solves the
     task, the signature is too strong — reduce the probabilities.

Then re-run: w3_build_dataset -> w3_behavioural -> w3_bridge_slice.

Run:  python src/w2_attack_signatures.py            (enron)  /  MAILFUSION_DATASET=cert ...
      python src/w2_attack_signatures.py --reset    (restore the pre-signature attacks and stop)
"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import config_attacks as ca  # noqa: E402

FILLED = ca.ATTACKS.with_name("attacks_filled.parquet")
BACKUP = ca.ATTACKS.with_name("attacks_filled_presign.parquet")
_RE_REPLY = re.compile(r"^\s*re\s*:", re.I)

# Per-position probability of each signature. PRE-REGISTER AND JUSTIFY THESE. Partial by design.
SIG = {
    "P1_external":      {"add_new": 0.30, "off_hours": 0.40, "force_reply": 0.50},
    "P2_compromised":   {"add_new": 0.50, "off_hours": 0.50, "force_reply": 0.10},
    "P3_thread_hijack": {"add_new": 0.30, "off_hours": 0.30, "force_reply": 1.00},
}
OFF_HOURS = (1, 5)  # shift into [1,5) local hour when off_hours fires


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true", help="restore pre-signature attacks and exit")
    ap.add_argument("--scale", type=float, default=1.0,
                    help="multiply every signature probability by this (0 = no signatures; for the "
                         "sensitivity sweep). Clipped to [0,1].")
    a = ap.parse_args()

    if a.reset:
        if BACKUP.exists():
            pd.read_parquet(BACKUP).to_parquet(FILLED, index=False)
            print(f"Restored {FILLED.name} from {BACKUP.name}.")
        else:
            print("No backup found; nothing to reset.")
        return

    if not FILLED.exists():
        sys.exit(f"{FILLED.name} not found — run w2_fill_placeholders.py first.")
    if not BACKUP.exists():                       # first run: snapshot the clean attacks
        pd.read_parquet(FILLED).to_parquet(BACKUP, index=False)
        print(f"Backed up clean attacks -> {BACKUP.name}")
    a_df = pd.read_parquet(BACKUP).reset_index(drop=True)   # always recompute from clean backup
    if "position" not in a_df.columns:
        sys.exit("attacks have no 'position' column — re-run w2_select_targets.py.")
    a_df["date_utc"] = pd.to_datetime(a_df["date_utc"], utc=True)

    rng = np.random.default_rng(config.SEED)
    rec_sets, offs, forged, dates, subjects, nrecs = [], [], [], [], [], []
    for i in range(len(a_df)):
        row = a_df.iloc[i]
        pos = str(row["position"])
        base = SIG.get(pos, {"add_new": 0.3, "off_hours": 0.3, "force_reply": 0.2})
        pr = {k: min(1.0, max(0.0, v * a.scale)) for k, v in base.items()}
        rset = [row["recipient_pid"]]
        if rng.random() < pr["add_new"]:          # attacker adds their own (new-to-sender) address
            rset.append(f"ext-attacker-{i}@lookalike-corp.com")
        off = int(rng.random() < pr["off_hours"])
        t = row["date_utc"]
        if off:
            t = t.replace(hour=int(rng.integers(*OFF_HOURS)))
        subj = str(row.get("subject", "") or "")
        fr = int(rng.random() < pr["force_reply"])
        if fr and not _RE_REPLY.match(subj):
            subj = "Re: " + subj
        rec_sets.append(rset); offs.append(off); forged.append(fr)
        dates.append(t); subjects.append(subj)
        nrecs.append(max(int(row.get("n_recipients", 1)), len(rset) + int(row.get("n_cc", 0))))

    a_df["recipient_set"] = rec_sets
    a_df["off_hours"] = offs
    a_df["forged_reply_flag"] = forged
    a_df["date_utc"] = dates
    a_df["subject"] = subjects
    a_df["n_recipients"] = nrecs
    a_df.to_parquet(FILLED, index=False)

    n = len(a_df)
    print(f"Signed {n} attacks -> {FILLED.name}")
    print(f"  added new recipient : {sum(len(s) > 1 for s in rec_sets)/n:.0%}")
    print(f"  off-hours shifted   : {np.mean(offs):.0%}")
    print(f"  forged/Re: subject  : {np.mean(forged):.0%}")
    print("\nNEXT: re-run leakage tests (w2_leakage_tests.py + S1), then "
          "w3_build_dataset -> w3_behavioural -> w3_bridge_slice.")
    print("If a style/surface baseline now solves the task, the signature is too strong — lower SIG.")


if __name__ == "__main__":
    main()
