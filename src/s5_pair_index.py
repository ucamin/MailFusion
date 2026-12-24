"""Step 5. Pair-history index with strict as-of lookups.

A directed pair is (sender_pid, recipient_pid) for every To/Cc recipient.
Only pairs with at least one mailbox owner are kept (others are only partly visible).
Bulk mail and invalid dates are excluded.

Rule: as_of(s, r, t) returns ONLY emails with timestamp < t (strictly before).
Emails at exactly the same timestamp as the query are excluded, which is conservative.

Run:  python src/s5_pair_index.py
Output: pair_index.pkl, reports/pair_stats.csv, reports/pair_history_summary.txt
"""
import pickle
import sys
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402


class PairHistory:
    def __init__(self):
        self.times: dict[tuple[str, str], np.ndarray] = {}  # int64 ns, sorted
        self.keys: dict[tuple[str, str], np.ndarray] = {}   # email_key, same order

    @classmethod
    def build(cls, df: pd.DataFrame, owners: set[str]) -> "PairHistory":
        buf = defaultdict(list)
        for s, to, cc, t, k in df[["sender_pid", "to_pid", "cc_pid", "date_utc", "email_key"]].itertuples(index=False):
            ts = t.value
            for r in dict.fromkeys(list(to) + list(cc)):
                if r == s:
                    continue
                if s in owners or r in owners:
                    buf[(s, r)].append((ts, k))
        ph = cls()
        for pair, ev in buf.items():
            ev.sort()
            ph.times[pair] = np.fromiter((e[0] for e in ev), dtype=np.int64, count=len(ev))
            ph.keys[pair] = np.array([e[1] for e in ev], dtype=object)
        return ph

    def _cut(self, s, r, t) -> int:
        arr = self.times.get((s, r))
        if arr is None:
            return 0
        return bisect_left(arr, pd.Timestamp(t).value)  # index of first element >= t

    def as_of(self, s, r, t):
        """(email_keys, times_ns) for s->r strictly before t."""
        i = self._cut(s, r, t)
        if i == 0:
            return np.array([], dtype=object), np.array([], dtype=np.int64)
        return self.keys[(s, r)][:i], self.times[(s, r)][:i]

    def count_before(self, s, r, t) -> int:
        return self._cut(s, r, t)

    def last_before(self, s, r, t):
        i = self._cut(s, r, t)
        return pd.Timestamp(self.times[(s, r)][i - 1], tz="UTC") if i else None

    def is_first_contact(self, s, r, t) -> bool:
        return self._cut(s, r, t) == 0

    def save(self, path: Path):
        with open(path, "wb") as f:
            pickle.dump({"times": self.times, "keys": self.keys}, f, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def load(cls, path: Path) -> "PairHistory":
        with open(path, "rb") as f:
            d = pickle.load(f)
        ph = cls()
        ph.times, ph.keys = d["times"], d["keys"]
        return ph


def owner_ids() -> set[str]:
    return set(pd.read_csv(config.PEOPLE_STARTER)["person_id"])


def main():
    df = pd.read_parquet(config.MESSAGES_CLEAN,
                         columns=["email_key", "sender_pid", "to_pid", "cc_pid", "date_utc", "is_bulk", "valid_date", "split"])
    df = df[df["valid_date"] & ~df["is_bulk"] & df["sender_pid"].notna()]
    owners = owner_ids()
    ph = PairHistory.build(df, owners)
    ph.save(config.PAIR_INDEX)

    # Statistics: history length per pair at the start of the train period.
    import json
    splits = json.loads(config.SPLITS_JSON.read_text())
    t_train = pd.Timestamp(splits["train"][0], tz="UTC")
    rows = [(s, r, len(v), ph.count_before(s, r, t_train), s in owners, r in owners)
            for (s, r), v in ph.times.items()]
    st = pd.DataFrame(rows, columns=["sender", "recipient", "n_total", "n_before_train", "sender_is_owner", "recipient_is_owner"])
    config.REPORTS.mkdir(parents=True, exist_ok=True)
    st.to_csv(config.REPORTS / "pair_stats.csv", index=False)
    q = st["n_before_train"].quantile([0.5, 0.75, 0.9, 0.99]).to_dict()
    summary = [
        f"Directed pairs (owner-involved): {len(st):,}",
        f"Pairs with >=1 email before train start: {(st['n_before_train'] > 0).sum():,}",
        f"Pairs with >=5 emails before train start: {(st['n_before_train'] >= 5).sum():,}",
        f"History length before train (p50/p75/p90/p99): {q}",
        f"Both ends are owners: {(st['sender_is_owner'] & st['recipient_is_owner']).sum():,}",
    ]
    (config.REPORTS / "pair_history_summary.txt").write_text("\n".join(summary) + "\n")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
