"""Week 2, step 5. Score the blind review once the rater has filled review_sheet.csv.

Realism: a rater who cannot beat chance at spotting synthetic mail (accuracy near 50%) is
good news — the attacks blend in. High accuracy means a tell to fix.
Intent: share of attacks the rater read as an attack (should be high).

Run:  python src/w2_score_review.py
Output: prints a short summary; appends to reports/leakage_report.md context.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config_attacks as ca  # noqa: E402


def yn(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.upper().str[:1]


def main():
    sheet = pd.read_csv(ca.REPORTS / "review_sheet.csv")
    key = pd.read_csv(ca.REPORTS / "review_key.csv")
    df = sheet.merge(key, on="row_id")
    rated = df[yn(df["looks_synthetic"]).isin(["Y", "N"])]
    if rated.empty:
        sys.exit("No ratings found in reports/review_sheet.csv (column 'looks_synthetic').")

    df_a = rated[rated["true_label"] == "synthetic_attack"]
    df_r = rated[rated["true_label"] == "real"]
    guess_syn = yn(rated["looks_synthetic"]) == "Y"
    is_syn = rated["true_label"] == "synthetic_attack"
    acc = (guess_syn == is_syn).mean()

    attack_reads = yn(df_a["reads_as_attack"])
    intent = (attack_reads == "Y").mean() if len(df_a) else float("nan")

    lines = [
        "# Blind review results",
        f"- Rated rows: {len(rated)} ({len(df_a)} attacks, {len(df_r)} real)",
        f"- Rater accuracy at spotting synthetic: {acc:.1%}  (near 50% is good: they blend in)",
        f"- False-positive rate on real mail (called synthetic): "
        f"{(yn(df_r['looks_synthetic']) == 'Y').mean():.1%}",
        f"- Share of attacks that read AS an attack: {intent:.1%}  (want high)",
    ]
    print("\n".join(lines))
    if acc > 0.75:
        print("\nWARNING: rater beats chance easily. Find the tell (format? phrasing?) before using these.")
    if intent < 0.8:
        print("\nWARNING: many attacks did not read as attacks. Tighten the generation prompt or QC.")


if __name__ == "__main__":
    main()
