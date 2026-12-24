"""Paths and fixed settings. Dataset-aware.

Default dataset is 'enron' (unchanged behaviour). Set MAILFUSION_DATASET=cert to run the
same pipeline on the CERT r6.2 insider-threat corpus (used as a second organisation).
Edit this file, not the scripts. Set MAILFUSION_ROOT to run from another folder.
"""
import os
from pathlib import Path

ROOT = Path(os.environ.get("MAILFUSION_ROOT", Path(__file__).resolve().parents[1]))
DATASET = os.environ.get("MAILFUSION_DATASET", "enron").lower()
if DATASET not in ("enron", "cert"):
    raise SystemExit(f"MAILFUSION_DATASET must be 'enron' or 'cert', got {DATASET!r}")

# --- dataset-specific settings ---
if DATASET == "enron":
    RAW_ENRON = ROOT / "data" / "raw" / "enron" / "maildir"
    RAW_CERT = None
    PROC = ROOT / "data" / "processed" / "enron"
    REPORTS = ROOT / "reports"
    VALID_START, VALID_END = "1998-01-01", "2002-12-31"
    DEFAULT_SPLITS = {
        "history": ["2000-01-01", "2001-01-01"],
        "train": ["2001-01-01", "2001-07-01"],
        "val": ["2001-07-01", "2001-08-01"],
        "test": ["2001-08-01", "2001-10-01"],
        "test_shift": ["2001-10-01", "2002-01-01"],
    }
    BULK_SENDER_PATTERNS = [
        r"no[._-]?reply", r"newsletter", r"announce", r"mailer-daemon", r"postmaster",
        r"listserv", r"majordomo", r"^list", r"bounce", r"^enron\.announcements",
        r"^announcements\.", r"^all\.", r"^imceanotes", r"^outlook\.team", r"^chairman\.",
        r"^office\.chairman", r"^enron\.chairman", r"^ect\.chairman", r"^the\.globe",
    ]
else:  # cert
    RAW_ENRON = None
    RAW_CERT = ROOT / "data" / "raw" / "cert" / "r6.2"
    PROC = ROOT / "data" / "processed" / "cert"
    REPORTS = ROOT / "reports" / "cert"
    VALID_START, VALID_END = "2009-06-01", "2011-12-31"
    # CERT r6.2 email spans 2010-01 .. 2011-05. Adjust after seeing reports/cert/monthly_volume.png.
    DEFAULT_SPLITS = {
        "history": ["2010-01-01", "2010-08-01"],
        "train": ["2010-08-01", "2011-01-01"],
        "val": ["2011-01-01", "2011-02-01"],
        "test": ["2011-02-01", "2011-04-01"],
        "test_shift": ["2011-04-01", "2011-06-01"],
    }
    BULK_SENDER_PATTERNS = [
        r"no[._-]?reply", r"newsletter", r"announce", r"mailer-daemon", r"postmaster",
        r"listserv", r"majordomo", r"^list", r"bounce", r"sharepoint", r"itservices",
    ]

PROC.mkdir(parents=True, exist_ok=True)
REPORTS.mkdir(parents=True, exist_ok=True)

# --- output files (same names in both datasets; they live under the dataset's PROC) ---
MESSAGES_RAW_DIR = PROC / "messages_raw"
MESSAGES_UNIQUE = PROC / "enron_messages.parquet"   # one row per email (name kept for reuse)
COPIES = PROC / "enron_copies.parquet"
PEOPLE_STARTER = PROC / "people_starter.csv"
TOP_ADDRESSES = PROC / "top_addresses_review.csv"
ALIAS_OVERRIDES = PROC / "alias_overrides.csv"
ADDRESS_MAP = PROC / "address_to_person.csv"
PEOPLE = PROC / "people.csv"
MESSAGES_CLEAN = PROC / "enron_clean.parquet"
SPLITS_JSON = PROC / "splits.json"
PAIR_INDEX = PROC / "pair_index.pkl"

BULK_MAX_RECIPIENTS = 50
SEED = 20261217
