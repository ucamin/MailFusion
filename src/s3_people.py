"""Step 3. Build the alias table (address -> person) and join roles.

Run (first pass):   python src/s3_people.py
  -> people_starter.csv, top_addresses_review.csv, address_to_person.csv
Then review top_addresses_review.csv by hand and write alias_overrides.csv:
      address,person_id
      jeff.skilling@enron.com,skilling-j
      jeffrey.skilling@enron.com,skilling-j
Run again (with roles):  python src/s3_people.py --roles "data/raw/enron/Enron Employee Information.csv"
  -> people.csv with department, title, role_class

Owner addresses are inferred from each mailbox's sent folders: an address counts if it
sent >= 20 emails and >= 10% of that owner's sent-folder mail.
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
from textutil import normalise_address  # noqa: E402

MIN_SENT, MIN_SHARE = 20, 0.10

ROLE_RULES = [  # first match wins
    ("legal", r"legal|counsel|attorney|lawyer"),
    ("executive", r"\bceo\b|\bcoo\b|\bcfo\b|chief|president|chairman|\bvp\b|vice pres|managing director|\bmd\b"),
    ("finance", r"financ|account|treasur|controller|credit|tax|audit|risk"),
    ("trading", r"trad|desk|origination|structur"),
    ("assistant", r"assistant|secretary|admin|coordinator"),
    ("it", r"\bit\b|technolog|systems|developer|engineer"),
    ("manager", r"director|manager|head|lead"),
]


def role_class(title: str | None) -> str:
    t = title.lower() if isinstance(title, str) else ""
    for cls, pat in ROLE_RULES:
        if re.search(pat, t):
            return cls
    return "other" if t else "unknown"


def infer_owner_addresses(msgs: pd.DataFrame) -> pd.DataFrame:
    # Use all copies (sent folders) so each owner's sent mail is visible.
    copies = pd.read_parquet(config.COPIES, columns=["email_key", "mailbox_owner", "is_sent_folder"])
    sent = copies[copies["is_sent_folder"]].merge(msgs[["email_key", "sender", "x_from"]], on="email_key")
    counts = sent.groupby(["mailbox_owner", "sender"]).size().rename("n").reset_index()
    counts["share"] = counts["n"] / counts.groupby("mailbox_owner")["n"].transform("sum")
    owners = counts[(counts["n"] >= MIN_SENT) & (counts["share"] >= MIN_SHARE)]
    names = (sent.dropna(subset=["x_from"]).groupby("mailbox_owner")["x_from"]
             .agg(lambda s: "; ".join(s.str.strip().value_counts().index[:3])))
    starter = (owners.sort_values("n", ascending=False).groupby("mailbox_owner")
               .agg(primary_address=("sender", "first"),
                    addresses=("sender", lambda s: ";".join(s)),
                    n_sent=("n", "sum")).join(names.rename("x_from_names")).reset_index())
    all_owners = pd.DataFrame({"mailbox_owner": sorted(copies["mailbox_owner"].unique())})
    starter = all_owners.merge(starter, how="left").rename(columns={"mailbox_owner": "person_id"})
    starter["needs_review"] = starter["primary_address"].isna()
    return starter


def build_address_map(starter: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in starter.dropna(subset=["addresses"]).iterrows():
        for a in r["addresses"].split(";"):
            rows.append((a, r["person_id"], "inferred_owner"))
    amap = pd.DataFrame(rows, columns=["address", "person_id", "source"])
    # One address -> one person: if an address was inferred for two owners, keep the larger.
    amap = amap.drop_duplicates("address", keep="first")
    if config.ALIAS_OVERRIDES.exists():
        ov = pd.read_csv(config.ALIAS_OVERRIDES)
        ov["address"] = ov["address"].map(normalise_address)
        ov = ov.dropna(subset=["address"]).assign(source="manual")
        amap = pd.concat([amap[~amap["address"].isin(ov["address"])], ov[["address", "person_id", "source"]]])
        print(f"Applied {len(ov)} manual alias overrides")
    return amap


def top_addresses(msgs: pd.DataFrame, amap: pd.DataFrame, n=300) -> pd.DataFrame:
    vol = msgs.groupby("sender").agg(n_sent=("email_key", "size"),
                                     x_from_example=("x_from", lambda s: s.dropna().head(1).str.strip().tolist()))
    vol = vol.sort_values("n_sent", ascending=False).head(n).reset_index().rename(columns={"sender": "address"})
    vol["x_from_example"] = vol["x_from_example"].map(lambda v: v[0] if v else "")
    vol = vol.merge(amap[["address", "person_id"]], how="left")
    vol["person_id_manual"] = ""  # fill this, then copy rows to alias_overrides.csv
    return vol


def join_roles(starter: pd.DataFrame, amap: pd.DataFrame, roles_path: Path) -> pd.DataFrame:
    roles = pd.read_csv(roles_path, encoding="latin-1")
    print(f"Roles file columns: {list(roles.columns)}")
    email_col = next((c for c in roles.columns if roles[c].astype(str).str.contains("@").mean() > 0.5), None)
    title_col = next((c for c in roles.columns if re.search(r"title|position|job", c, re.I)), None)
    dept_col = next((c for c in roles.columns if re.search(r"dep|division|group|unit", c, re.I)), None)
    print(f"Using email={email_col!r}, title={title_col!r}, department={dept_col!r}  (edit here if wrong)")
    # Prefer a column holding mailbox folder names (e.g. 'allen-p'): exact join on person_id.
    owners = set(starter["person_id"])
    folder_col = max(roles.columns, key=lambda c: roles[c].astype(str).str.strip().str.lower().isin(owners).mean())
    if roles[folder_col].astype(str).str.strip().str.lower().isin(owners).mean() > 0.5:
        print(f"Joining on mailbox folder column {folder_col!r}")
        roles["person_id"] = roles[folder_col].astype(str).str.strip().str.lower()
        roles = roles[roles["person_id"].isin(owners)]
    elif email_col is not None:
        roles["address"] = roles[email_col].astype(str).map(normalise_address)
        roles = roles.merge(amap[["address", "person_id"]], on="address", how="left")
    else:
        sys.exit("No folder or email column found in the roles file; edit join_roles().")
    roles = roles.dropna(subset=["person_id"]).drop_duplicates("person_id")
    keep = {"person_id": "person_id"}
    if title_col: keep[title_col] = "title"  # noqa: E701
    if dept_col: keep[dept_col] = "department"  # noqa: E701
    people = starter.merge(roles[list(keep)].rename(columns=keep), on="person_id", how="left")
    people["role_class"] = (people["title"] if "title" in people else pd.Series(None, index=people.index)).map(role_class)
    print(f"Owners with a role: {people['title'].notna().sum() if 'title' in people else 0} / {len(people)}")
    return people


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roles", type=Path, default=None, help="CSV with employee email + title/department")
    a = ap.parse_args()

    msgs = pd.read_parquet(config.MESSAGES_UNIQUE, columns=["email_key", "sender", "x_from"])
    starter = infer_owner_addresses(msgs)
    starter.to_csv(config.PEOPLE_STARTER, index=False)
    amap = build_address_map(starter)
    amap.to_csv(config.ADDRESS_MAP, index=False)
    top_addresses(msgs, amap).to_csv(config.TOP_ADDRESSES, index=False)
    print(f"Mailbox owners: {len(starter)}; with inferred address: {starter['primary_address'].notna().sum()}")
    print(f"Owners needing manual review: {starter['needs_review'].sum()}")
    print(f"Address map rows: {len(amap)} -> {config.ADDRESS_MAP}")
    if a.roles:
        join_roles(starter, amap, a.roles).to_csv(config.PEOPLE, index=False)
        print(f"Wrote {config.PEOPLE}")
    else:
        starter.assign(role_class="unknown").to_csv(config.PEOPLE, index=False)


if __name__ == "__main__":
    main()
