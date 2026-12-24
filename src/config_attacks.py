"""Week 2 settings: attack-target selection, injection and leakage tests.

Design decisions frozen in the pre-registration. Edit here, not the scripts.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402

PROC = config.PROC
REPORTS = config.REPORTS

# --- Attack positions (who the attacker appears to be) ---
# P1 external impersonation, P2 compromised internal account, P3 thread hijack.
# Main claims (C2, bridge) rest on P2 and P3, where the sender address looks legitimate.
POSITIONS = ["P1_external", "P2_compromised", "P3_thread_hijack"]

# --- Target selection ---
# A pair must have at least this many earlier emails to host a history-aware (K2) attack.
# From Week 1: 4,364 directed pairs have >= 5 emails before train start.
MIN_HISTORY_FOR_K2 = 5
# For P2/P3 the "sender" is a real owner whose account is notionally compromised.
# Restrict compromised senders to owners we can see fully (owner at both ends preferred).
REQUIRE_SENDER_IS_OWNER = True

# Realistic prevalence for evaluation (attacks are rare). Two operating points.
PREVALENCE = [0.01, 0.001]  # 1 in 100, 1 in 1000

# Pilot volume (frozen in pre-registration mini-pilot): about 300 attacks.
PILOT_N_ATTACKS = 300
# Full study: about 2,000 attacks.
FULL_N_ATTACKS = 2000

# --- Attack types (business email compromise families) ---
# These are labels only. The message text is produced by the generator from templates
# the researcher supplies; nothing operational lives in this file.
ATTACK_TYPES = [
    "executive_wire_request",
    "vendor_bank_detail_change",
    "payroll_diversion",
    "gift_card",
    "credential_lure",
    "sensitive_data_request",
]

# --- Attacker knowledge levels ---
# K0 none, K1 organisation-aware, K2 pair-history-aware.
KNOWLEDGE_LEVELS = ["K0_none", "K1_org", "K2_pair_history"]

# --- Generator models (run locally via Ollama on the GPU server) ---
# At least three open families; one held out for the unseen-generator shift test (C4).
GENERATOR_MODELS = ["mistral:7b", "qwen2.5:14b", "gemma3:27b"]
HELDOUT_GENERATOR = "llama3.1:8b"  # held out for the unseen-generator shift test (C4)

# --- Hard negatives (legitimate mail that superficially resembles attacks) ---
# H1 real money/file requests already in Enron; H2 LLM-rewritten real Enron mail;
# H3 legitimate first-contact external mail.
HARD_NEGATIVE_TYPES = ["H1_real_money_request", "H2_llm_rewrite", "H3_first_contact"]

# --- Leakage test thresholds (pre-registered GO/STOP) ---
# A classifier using ONLY the named signal must not separate attacks from hard
# negatives above this AUC, or the benchmark is contaminated and modelling stops.
LEAKAGE_AUC_MAX = 0.60

# Output paths
TARGETS = PROC / "attack_targets.parquet"
ATTACKS = PROC / "attacks.parquet"            # generated attacks (filled in Week 2+)
LEAKAGE_REPORT = REPORTS / "leakage_report.md"
