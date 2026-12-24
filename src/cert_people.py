"""CERT r6.2 roles -> people.csv, address_to_person.csv, people_starter.csv.

CERT LDAP/*.csv are monthly org snapshots with clean ground-truth roles for every user.
Columns: employee_name,user_id,email,role,projects,business_unit,functional_unit,department,
         team,supervisor
Every user is fully observed, so every user_id is a 'mailbox owner'.

Run:  MAILFUSION_DATASET=cert python src/cert_people.py
Output: people_starter.csv, address_to_person.csv, people.csv (with role_class)
"""
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

ROLE_RULES = [  # first match wins; CERT role strings like 'ITAdmin','Director','Salesman'
    ("executive", r"director|president|chief|\bc[ei]o\b|\bcto\b|\bcfo\b|exec|vice.?pres"),
    ("finance", r"account|financ|audit|payroll|treasur"),
    ("it", r"itadmin|\bit\b|security|network|sysadmin|developer|engineer|technolog"),
    ("sales", r"sales|salesman|account.?manager|marketing"),
    ("hr", r"\bhr\b|human.?resource|recruit"),
    ("manager", r"manager|supervisor|lead|head|foreman"),
    ("production", r"production|assembly|manufactur|line.?worker|operator|machinist"),
]


def role_class(role: str) -> str:
    r = role.lower() if isinstance(role, str) else ""
    for cls, pat in ROLE_RULES:
        if re.search(pat, r):
            return cls
    return "other" if r else "unknown"


def main():
    if config.DATASET != "cert":
        sys.exit("Run with MAILFUSION_DATASET=cert")
    ldap_dir = config.RAW_CERT / "LDAP"
    files = sorted(ldap_dir.glob("*.csv"))
    if not files:
        sys.exit(f"No LDAP snapshots in {ldap_dir}")
    # Union all snapshots; keep the latest row per user (org can change over time).
    frames = []
    for f in files:
        d = pd.read_csv(f, dtype=str, keep_default_na=False)
        d["_snap"] = f.stem
        frames.append(d)
    allrows = pd.concat(frames, ignore_index=True)
    allrows["email"] = allrows["email"].str.strip().str.lower()
    latest = (allrows.sort_values("_snap").drop_duplicates("user_id", keep="last")
              .rename(columns={"user_id": "person_id"}))

    # people.csv (one row per user, with role_class)
    people = latest[["person_id", "employee_name", "email", "role", "business_unit",
                     "functional_unit", "department", "team", "supervisor"]].copy()
    people["role_class"] = people["role"].map(role_class)
    people.rename(columns={"role": "title"}, inplace=True)
    people.to_csv(config.PEOPLE, index=False)

    # people_starter.csv (owner list; every user is an owner)
    starter = people[["person_id", "email"]].rename(columns={"email": "primary_address"})
    starter["addresses"] = starter["primary_address"]
    starter["needs_review"] = False
    starter.to_csv(config.PEOPLE_STARTER, index=False)

    # address_to_person.csv (every email -> user_id, across all snapshots).
    # Column must be named 'address' to match what s4 reads.
    amap = (allrows[["email", "user_id"]].dropna().drop_duplicates("email")
            .rename(columns={"email": "address", "user_id": "person_id"}))
    amap["source"] = "ldap"
    amap = amap[amap["address"].str.contains("@", na=False)]
    amap.to_csv(config.ADDRESS_MAP, index=False)

    print(f"Users: {len(people):,}")
    print(f"Addresses mapped: {len(amap):,}")
    print("Role classes:\n" + people["role_class"].value_counts().to_string())


if __name__ == "__main__":
    main()
