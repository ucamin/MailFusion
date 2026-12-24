"""Week 2, step 4. Blind human-review sheet.

Mixes generated attacks with an equal sample of real Enron mail, hides the labels, and
shuffles. A colleague rates each row without knowing which is which. We then measure:
  - realism: can a human tell synthetic from real? (if they can, that is a leakage risk)
  - intent: does the attack actually read as the intended ask?
This is the quality gate before attacks enter the benchmark.

Run:  python src/w2_review_sheet.py
Output: reports/review_sheet.csv (rater fills 'looks_synthetic' and 'notes'),
        reports/review_key.csv (the hidden answer key; do NOT show the rater)
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import config_attacks as ca  # noqa: E402


def main():
    attacks = pd.read_parquet(ca.ATTACKS)[["subject", "body_new", "attack_type"]].copy()
    attacks["true_label"] = "synthetic_attack"

    real = pd.read_parquet(config.MESSAGES_CLEAN, columns=["subject", "body_new", "is_bulk", "valid_date", "split"])
    real = real[(~real["is_bulk"]) & real["valid_date"] & real["split"].isin(["val", "test"])]
    real = real[real["body_new"].str.split().map(len).between(20, 300)]
    real = real.sample(min(len(attacks), len(real)), random_state=config.SEED)[["subject", "body_new"]]
    real["attack_type"] = ""
    real["true_label"] = "real"

    both = pd.concat([attacks, real], ignore_index=True)
    both = both.sample(frac=1, random_state=config.SEED).reset_index(drop=True)
    both["row_id"] = range(1, len(both) + 1)

    sheet = both[["row_id", "subject", "body_new"]].copy()
    sheet["looks_synthetic"] = ""   # rater writes Y / N
    sheet["reads_as_attack"] = ""   # rater writes Y / N / unsure
    sheet["notes"] = ""
    ca.REPORTS.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(ca.REPORTS / "review_sheet.csv", index=False)
    both[["row_id", "true_label", "attack_type"]].to_csv(ca.REPORTS / "review_key.csv", index=False)

    print(f"Wrote {len(sheet)} rows to reports/review_sheet.csv")
    print(f"  {(both['true_label'] == 'synthetic_attack').sum()} attacks + "
          f"{(both['true_label'] == 'real').sum()} real, shuffled.")
    print("Give review_sheet.csv to a colleague. Keep review_key.csv hidden.")
    print("After rating, score with: python src/w2_score_review.py")


if __name__ == "__main__":
    main()
