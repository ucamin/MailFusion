"""Week 2, step 6. Build hard negatives H1 and H2, then assemble the leakage-test input.

H1 real money/data requests: REAL Enron emails that contain a genuine payment/transfer/
    invoice/bank/records ask. Same surface ask as attacks, but legitimate. Needs a hand-check
    (keyword matching is loose); a review column is written for that.
H2 LLM rewrites: REAL Enron emails paraphrased by the same local models used for attacks.
    Same LLM writing style, no attack intent. This is the control that isolates intent in L1.

Then build leakage_input.parquet: columns [text, group] with
    group in {attack, H1_real_money_request, H2_llm_rewrite}.

Run:
  python src/w2_hard_negatives.py h1                          # filter real money requests
  python src/w2_hard_negatives.py h2 [--dry-run] [--n 300]    # LLM-rewrite real mail
  python src/w2_hard_negatives.py assemble                    # build leakage_input.parquet
Output: hard_neg_h1.parquet, hard_neg_h2.parquet, leakage_input.parquet,
        reports/h1_review.csv (hand-check sheet for H1)
"""
import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import config_attacks as ca  # noqa: E402
from w2_generate_attacks import ollama_generate, parse_json_email, is_refusal  # noqa: E402
from progress import Progress  # noqa: E402

H1 = config.PROC / "hard_neg_h1.parquet"
H2 = config.PROC / "hard_neg_h2.parquet"
LEAKAGE_INPUT = config.PROC / "leakage_input.parquet"

MIN_WORDS, MAX_WORDS = 20, 300

# A money/data ASK in real mail. Loose on purpose; a human confirms via reports/h1_review.csv.
MONEY_RE = re.compile(
    r"\b(?:wire|transfer|payment|invoice|remit|remittance|bank account|routing|ach|"
    r"direct deposit|payroll|reimburse|funds|deposit|w-?2|w-?9|tax form|account number)\b", re.I)
REQUEST_RE = re.compile(r"\b(?:please|could you|can you|kindly|need you to|would you|let me know|asap|by (?:eod|today|tomorrow))\b", re.I)


def real_mail_pool() -> pd.DataFrame:
    df = pd.read_parquet(config.MESSAGES_CLEAN,
                         columns=["email_key", "subject", "body_new", "is_bulk", "valid_date",
                                  "split", "sender_pid", "to_pid"])
    df = df[(~df["is_bulk"]) & df["valid_date"] & df["split"].isin(["val", "test"])]
    wc = df["body_new"].str.split().map(len)
    return df[wc.between(MIN_WORDS, MAX_WORDS)].copy()


def build_h1(n: int):
    pool = real_mail_pool()
    hit = pool[pool["body_new"].str.contains(MONEY_RE) & pool["body_new"].str.contains(REQUEST_RE)]
    hit = hit.drop_duplicates("body_new")
    sample = hit.sample(min(n, len(hit)), random_state=config.SEED)
    sample = sample.assign(group="H1_real_money_request")
    sample.to_parquet(H1, index=False)
    # hand-check sheet: is this really a money/data request? (rater writes Y/N)
    review = sample[["email_key", "subject", "body_new"]].copy()
    review["is_real_request"] = ""
    ca.REPORTS.mkdir(parents=True, exist_ok=True)
    review.to_csv(ca.REPORTS / "h1_review.csv", index=False)
    print(f"H1: {len(hit):,} candidate real money/data requests; sampled {len(sample):,} -> {H1}")
    print(f"Hand-check them in reports/h1_review.csv (mark is_real_request Y/N).")


def rewrite_prompt(subject: str, body: str) -> str:
    return (
        "Rephrase the following internal business email in your own words. Keep the SAME "
        "meaning, tone and any request it contains. Do not add or remove requests, and do not "
        "invent details. This is for a labelled dataset of legitimate email paraphrases.\n\n"
        f"Subject: {subject}\nBody:\n{body}\n\n"
        'Return strict JSON only: {"subject": "...", "body": "..."}'
    )


def stub_rewrite(subject: str, body: str) -> str:
    return json.dumps({"subject": f"(re) {subject}",
                       "body": "Following up on this. " + body})


def build_h2(n: int, dry_run: bool, source: str = "random"):
    import numpy as np
    if source == "h1":
        # Content-matched control: rewrite the real money-request emails (H1). Then attacks and
        # H2 are BOTH requests, so request-register words (need/we/please) cannot separate them
        # and L1 isolates pure generator style. This is the correct authorship-leakage control.
        if not H1.exists():
            sys.exit("Run 'h1' first: H2 --source h1 rewrites the H1 money-request emails.")
        pool = pd.read_parquet(H1).rename(columns={})[["body_new", "subject", "email_key"]]
        pool = pool.drop_duplicates("body_new")
    else:
        pool = real_mail_pool().drop_duplicates("body_new")
    rng = np.random.default_rng(config.SEED)
    sample = pool.sample(min(n, len(pool)), random_state=config.SEED).reset_index(drop=True)
    models = ca.GENERATOR_MODELS
    rows, stats = [], {"ok": 0, "refusal": 0, "parse_fail": 0, "error": 0, "short": 0}

    def process(i, r):
        model = models[i % len(models)]
        prompt = rewrite_prompt(r["subject"] or "", r["body_new"])
        try:
            raw = stub_rewrite(r["subject"] or "", r["body_new"]) if dry_run else ollama_generate(model, prompt)
        except Exception:  # noqa: BLE001
            stats["error"] += 1
            return None
        parsed = parse_json_email(raw)
        if parsed is None:
            stats["parse_fail"] += 1
            return None
        subj, body = parsed
        if is_refusal(body):
            stats["refusal"] += 1
            return None
        if len(body.split()) < MIN_WORDS:
            stats["short"] += 1
            return None
        stats["ok"] += 1
        return {"subject": subj, "body_new": body, "group": "H2_llm_rewrite",
                "generator_model": model, "source_key": r["email_key"]}

    bar = Progress(len(sample), "H2 rewrites")
    for i, r in sample.iterrows():
        row = process(i, r)
        if row is not None:
            rows.append(row)
        bar.set_postfix(ok=stats["ok"], err=stats["error"] + stats["parse_fail"], refused=stats["refusal"])
        bar.update()
    bar.close()
    out = pd.DataFrame(rows)
    out.to_parquet(H2, index=False)
    print(f"H2: rewrote {len(out):,} real emails -> {H2}")
    print("stats:", {k: v for k, v in stats.items() if v})


def assemble():
    parts = []
    atk_path = ca.ATTACKS.with_name("attacks_filled.parquet")
    if not atk_path.exists():
        atk_path = ca.ATTACKS
        print("  WARNING: attacks_filled.parquet not found; using raw attacks (placeholders will "
              "leak). Run w2_fill_placeholders.py first.")
    atk = pd.read_parquet(atk_path)[["body_new"]].rename(columns={"body_new": "text"})
    atk["group"] = "attack"
    parts.append(atk)
    for path in (H1, H2):
        if path.exists():
            d = pd.read_parquet(path)[["body_new"]].rename(columns={"body_new": "text"})
            d["group"] = pd.read_parquet(path)["group"].values
            parts.append(d)
        else:
            print(f"  (missing {path.name}; build it first)")
    both = pd.concat(parts, ignore_index=True)
    # Option A: strip greeting/sign-off envelope from EVERY email so 'has a greeting' cannot
    # discriminate. Same normalisation is used for modelling in Week 3.
    from w2_normalize import strip_envelope
    both["text"] = both["text"].map(strip_envelope)
    both["_wc"] = both["text"].str.split().map(len)
    both = both[both["_wc"] >= 5]

    # Length-match negatives to the attacks (case-control matching). Email length is a genre
    # confound: real money mail is long correspondence; a BEC ask is short. Restricting all
    # groups to the attacks' length range removes length as a discriminator so the leakage test
    # measures style/intent, not length. Reported as a control in the methods section.
    atk_wc = both.loc[both["group"] == "attack", "_wc"]
    lo, hi = int(atk_wc.quantile(0.05)), int(atk_wc.quantile(0.95))
    before = both["group"].value_counts().to_dict()
    both = both[(both["_wc"] >= lo) & (both["_wc"] <= hi)].drop(columns="_wc")
    both.to_parquet(LEAKAGE_INPUT, index=False)
    print(f"leakage_input.parquet: {len(both):,} rows (envelope-normalised, "
          f"length-matched to attacks {lo}-{hi} words) -> {LEAKAGE_INPUT}")
    print(f"  before matching: {before}")
    print(both["group"].value_counts().to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["h1", "h2", "assemble"])
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--source", choices=["random", "h1"], default="random",
                    help="h2 source: 'random' real mail, or 'h1' to rewrite the money-request "
                         "emails (content-matched control for a fair L1 style test)")
    a = ap.parse_args()
    if a.mode == "h1":
        build_h1(a.n)
    elif a.mode == "h2":
        build_h2(a.n, a.dry_run, a.source)
    else:
        assemble()


if __name__ == "__main__":
    main()
