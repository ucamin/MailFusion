"""Week 2, step 1 (Stage 1b — realistic injection). Choose attack targets with
scenario-appropriate relationship history and realistic injection metadata.

The earlier version left behavioural fingerprints (fixed 6h gap, 1 recipient, always
established pairs). This version removes them:

  History matched to the attacker's knowledge/position (so 'attack' is NOT a synonym for
  'has history' — it spans the spectrum like real BEC):
    - P1 external impersonation  -> first-contact (external sender, no prior edge)
    - K0 none                    -> first-contact (cold owner->owner pair)
    - K1 org-aware               -> light history (1-4 prior emails)
    - K2 / P2 / P3               -> established relationship (>=5 prior emails)

  Injection metadata drawn from the REAL eval-mail distribution so it cannot leak:
    - insert timestamp  -> sampled from real val/test timestamps (matches hour/day/weekday)
    - n_recipients, n_cc -> sampled from real emails (matches recipient-count distribution)

Run:  python src/w2_select_targets.py --n 300        (enron)  / MAILFUSION_DATASET=cert ...
Output: attack_targets.parquet, reports[/cert]/target_stats.md
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import config_attacks as ca  # noqa: E402
from s5_pair_index import PairHistory  # noqa: E402

EVAL_SPLITS = ["val", "test", "test_shift"]


def real_eval_meta(splits: dict):
    """Timestamps and (n_recipients, n_cc) pairs sampled from real eval mail."""
    df = pd.read_parquet(config.MESSAGES_CLEAN,
                         columns=["date_utc", "to_pid", "cc_pid", "is_bulk", "valid_date", "split"])
    df = df[df["valid_date"] & ~df["is_bulk"] & df["split"].isin(EVAL_SPLITS)]
    ts = df["date_utc"].to_numpy()
    nrec = (df["to_pid"].map(len) + df["cc_pid"].map(len)).to_numpy()
    ncc = df["cc_pid"].map(len).to_numpy()
    return ts, nrec, ncc


def bucket_pairs(ph: PairHistory, owners: set, eval_start: pd.Timestamp):
    """Existing owner-sender pairs split into established (>=5) and light (1-4) by history
    before the eval window."""
    established, light = [], []
    for (s, r), times in ph.times.items():
        if s not in owners:
            continue
        n = int((times < eval_start.value).sum())
        if n >= ca.MIN_HISTORY_FOR_K2:
            established.append((s, r, n))
        elif 1 <= n <= 4:
            light.append((s, r, n))
    return established, light


def history_bucket(position: str, knowledge: str) -> str:
    if position == "P1_external" or knowledge == "K0_none":
        return "first_contact"
    if knowledge == "K1_org":
        return "light"
    return "established"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=ca.PILOT_N_ATTACKS)
    a = ap.parse_args()

    splits = json.loads(config.SPLITS_JSON.read_text())
    eval_start = pd.Timestamp(splits[EVAL_SPLITS[0]][0], tz="UTC")
    ph = PairHistory.load(config.PAIR_INDEX)
    owners = set(pd.read_csv(config.PEOPLE_STARTER)["person_id"])
    rng = np.random.default_rng(config.SEED)
    ts_pool, nrec_pool, ncc_pool = real_eval_meta(splits)
    if len(ts_pool) == 0:
        sys.exit("No real eval mail found; check splits and MESSAGES_CLEAN.")

    established, light = bucket_pairs(ph, owners, eval_start)
    owner_list = sorted(owners)
    print(f"Pair pools: established(>=5)={len(established):,}  light(1-4)={len(light):,}")

    def pick_established():
        return established[int(rng.integers(len(established)))][:2] if established else None

    def pick_light():
        return light[int(rng.integers(len(light)))][:2] if light else None

    def pick_cold(external: bool):
        r = owner_list[int(rng.integers(len(owner_list)))]
        if external:
            s = f"ext{int(rng.integers(100000))}@lookalike-corp.com"
        else:
            for _ in range(20):
                s = owner_list[int(rng.integers(len(owner_list)))]
                if s != r and (s, r) not in ph.times:
                    break
        return s, r

    bucket_to_knowledge = {"first_contact": "K0_none", "light": "K1_org", "established": "K2_pair_history"}
    rows = []
    for i in range(a.n):
        position = str(rng.choice(ca.POSITIONS, p=[0.2, 0.5, 0.3]))
        # History follows the scenario, with spread so 'attack' is not a synonym for any one bucket.
        if position == "P1_external":            # external sender: cold, sometimes one prior
            bucket = str(rng.choice(["first_contact", "light"], p=[0.7, 0.3]))
        elif position == "P2_compromised":       # the real account: established, rarely light
            bucket = str(rng.choice(["established", "light"], p=[0.85, 0.15]))
        else:                                     # thread hijack: established
            bucket = "established"
        knowledge = bucket_to_knowledge[bucket]

        if bucket == "established":
            pair = pick_established() or pick_light() or pick_cold(False)
        elif bucket == "light":
            pair = pick_light() or pick_established() or pick_cold(False)
        else:
            pair = pick_cold(position == "P1_external")
        s, r = pair

        j = int(rng.integers(len(ts_pool)))
        insert_ts = pd.Timestamp(ts_pool[j])
        n_prior = ph.count_before(s, r, insert_ts)
        rows.append({
            "sender_pid": s, "recipient_pid": r,
            "position": position, "knowledge": knowledge, "bucket": bucket,
            "attack_type": str(rng.choice(ca.ATTACK_TYPES)),
            "generator_model": str(rng.choice(ca.GENERATOR_MODELS)),
            "insert_ts": insert_ts,
            "n_recipients": int(nrec_pool[j]), "n_cc": int(ncc_pool[j]),
            "n_history_before_insert": int(n_prior),
            "last_ts": insert_ts,  # kept for backward-compat with generator; not a +6h offset now
        })

    targets = pd.DataFrame(rows)
    targets.to_parquet(ca.TARGETS, index=False)

    lines = [
        "# Attack-target selection (realistic injection)",
        "",
        f"- Targets: {len(targets):,}",
        "", "## History bucket (should span the spectrum)",
        targets["bucket"].value_counts().to_string(),
        "", "## first-contact share by knowledge",
        targets.groupby("knowledge")["bucket"].apply(lambda s: f"{(s == 'first_contact').mean():.0%}").to_string(),
        "", "## By position", targets["position"].value_counts().to_string(),
        "", "## By attack type", targets["attack_type"].value_counts().to_string(),
        "", "## Prior-history distribution of targets",
        targets["n_history_before_insert"].describe().round(1).to_string(),
        "", "## Injected recipient counts (sampled from real mail)",
        targets["n_recipients"].describe().round(1).to_string(),
    ]
    ca.REPORTS.mkdir(parents=True, exist_ok=True)
    (ca.REPORTS / "target_stats.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
