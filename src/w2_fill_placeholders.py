"""Week 2, step 6b. Fill placeholder tokens in attacks with realistic synthetic values.

Attacks are generated with placeholders (<AMOUNT>, <ACCOUNT>, <LINK>, ...) so the local
model never emits real-looking account numbers or links. For the benchmark the attacks must
look like real mail, which carries actual values. This step substitutes each placeholder with
a realistic but SYNTHETIC value (inert, clearly fake domains for links). Deterministic per row.

Why it matters: without this, a classifier separates attacks from real mail by the presence of
'<' tokens alone (leakage AUC ~1.0). Filling removes that artefact so the leakage test measures
real style/format, not the generation pipeline.

Run:  python src/w2_fill_placeholders.py
Output: attacks_filled.parquet  (used by assemble and all modelling)
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import config_attacks as ca  # noqa: E402
from progress import Progress  # noqa: E402

ATTACKS_FILLED = ca.ATTACKS.with_name("attacks_filled.parquet")

BANKS = ["First National Bank", "Chase", "Bank of America", "Wells Fargo", "Citibank",
         "US Bank", "PNC Bank", "Regions Bank", "SunTrust", "Compass Bank"]
# Clearly synthetic, inert link hosts (never real credential-harvesting domains).
LINK_HOSTS = ["account-review.example.com", "secure-portal.example.net",
              "verify.example-corp.com", "mail-update.example.org"]


def make_filler(seed: int):
    rng = np.random.default_rng(seed)

    def amount():
        return f"${rng.integers(3, 500) * 1000 + int(rng.integers(0, 100)) * 10:,}.00"

    def account():
        return "".join(str(d) for d in rng.integers(0, 10, size=int(rng.integers(8, 13))))

    def routing():
        return "".join(str(d) for d in rng.integers(0, 10, size=9))

    def invoice():
        return f"INV-2001-{rng.integers(1000, 9999)}"

    def swift():
        return "".join(chr(int(c)) for c in rng.integers(65, 91, size=8))

    def link():
        host = LINK_HOSTS[int(rng.integers(len(LINK_HOSTS)))]
        return f"https://{host}/{rng.choice(['login', 'verify', 'account', 'secure'])}"

    def date():
        return f"{rng.integers(1, 13)}/{rng.integers(1, 29)}/2001"

    def bank():
        return BANKS[int(rng.integers(len(BANKS)))]

    # token (case-insensitive, allows spaces/underscores) -> generator
    table = [
        (r"<\s*amount\s*>", amount),
        (r"<\s*(?:account[_ ]?number|account[_ ]?no|acct)\s*>", account),
        (r"<\s*account[_ ]?name\s*>", bank),
        (r"<\s*account\s*>", account),
        (r"<\s*(?:routing[_ ]?number|routing)\s*>", routing),
        (r"<\s*(?:invoice[_ ]?number|invoice)\s*>", invoice),
        (r"<\s*swift[_ ]?code\s*>", swift),
        (r"<\s*(?:bank[_ ]?name|bank)\s*>", bank),
        (r"<\s*link\s*>", link),
        (r"<\s*(?:url|website)\s*>", link),
        (r"<\s*date\s*>", date),
    ]
    compiled = [(re.compile(pat, re.I), gen) for pat, gen in table]

    def fill(text: str) -> str:
        if not isinstance(text, str):
            return text
        for rx, gen in compiled:
            text = rx.sub(lambda _m: gen(), text)
        # Any leftover <...> token: drop the brackets, keep the inner word lowercased,
        # so no stray angle-bracket artefact remains to leak the label.
        text = re.sub(r"<\s*([A-Za-z][A-Za-z0-9_ ]*?)\s*>", lambda m: m.group(1).strip().lower(), text)
        return text

    return fill


def main():
    df = pd.read_parquet(ca.ATTACKS)
    fill = make_filler(config.SEED)
    bar = Progress(len(df), "Filling placeholders")
    bodies, subjects, n_tok = [], [], 0
    for _, r in df.iterrows():
        before = str(r["body_new"])
        n_tok += len(re.findall(r"<[^>]+>", before))
        bodies.append(fill(before))
        subjects.append(fill(str(r.get("subject", ""))))
        bar.update()
    bar.close()
    df["body_new"] = bodies
    df["subject"] = subjects
    df["body_raw"] = bodies  # keep raw in step with filled body
    leftover = sum(len(re.findall(r"<[^>]+>", b)) for b in bodies)
    df.to_parquet(ATTACKS_FILLED, index=False)
    print(f"Filled {n_tok:,} placeholder tokens across {len(df):,} attacks -> {ATTACKS_FILLED}")
    print(f"Remaining <...> tokens after fill: {leftover}  (should be 0)")
    print("Example:\n ", bodies[0][:240])


if __name__ == "__main__":
    main()
