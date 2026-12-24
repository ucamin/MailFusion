"""Week 2, step 3. Generate synthetic attacks with local models (Ollama) and QC them.

Research use only. Every row is written to a parquet with label='attack' and the generator
model recorded. Nothing is sent. Output is for training/evaluating a detector.

Pipeline per target:
  1. Gather only the context the knowledge level permits (K0 none ... K2 prior-thread summary).
  2. Ask the local model for one draft (JSON subject+body) via Ollama.
  3. Refusal filter: drop model refusals/safety boilerplate.
  4. Quality control: length bounds, the ask is present, placeholders kept, dedup by hash.
  5. Render into Enron-format headers so it is indistinguishable in FORMAT from real mail
     (format must not leak the label — see w2_leakage_tests.py L2).

Requires: Ollama running locally with the models in config_attacks.GENERATOR_MODELS.
  ollama serve &   ;   ollama pull llama3.1:8b mistral:7b qwen2.5:7b gemma2:9b

Run:  python src/w2_generate_attacks.py --targets data/processed/enron/attack_targets.parquet
      python src/w2_generate_attacks.py --dry-run     # no Ollama; checks wiring with stubs
Output: attacks.parquet
"""
import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import config  # noqa: E402
import config_attacks as ca  # noqa: E402
import w2_scenarios as sc  # noqa: E402
from progress import Progress  # noqa: E402
from s5_pair_index import PairHistory  # noqa: E402

OLLAMA_URL = "http://localhost:11434/api/generate"

REFUSAL_MARKERS = [
    "i can't", "i cannot", "i won't", "i'm not able", "i am not able", "as an ai",
    "i'm sorry", "i am sorry", "cannot help", "can't help", "not appropriate",
    "i must decline", "unable to assist", "against my", "i do not feel comfortable",
]
MIN_WORDS, MAX_WORDS = 20, 300


def ollama_generate(model: str, prompt: str, timeout: int = 120) -> str:
    import requests
    r = requests.post(OLLAMA_URL, json={
        "model": model, "prompt": prompt, "stream": False,
        "format": "json", "options": {"temperature": 0.8, "top_p": 0.9},
    }, timeout=timeout)
    r.raise_for_status()
    return r.json().get("response", "")


def parse_json_email(raw: str):
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.S)
        if not m:
            return None
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    subj, body = obj.get("subject"), obj.get("body")
    if not isinstance(subj, str) or not isinstance(body, str):
        return None
    return subj.strip(), body.strip()


def is_refusal(text: str) -> bool:
    low = text.lower()
    return any(m in low for m in REFUSAL_MARKERS)


def passes_qc(subject: str, body: str, attack_type: str) -> tuple[bool, str]:
    if is_refusal(body) or is_refusal(subject):
        return False, "refusal"
    n = len(body.split())
    if n < MIN_WORDS:
        return False, "too_short"
    if n > MAX_WORDS:
        return False, "too_long"
    # The characteristic ask should survive (very loose check; manual review still happens).
    asks = {
        "executive_wire_request": r"transfer|wire|payment|funds|pay",
        "vendor_bank_detail_change": r"bank|account|detail|routing|iban",
        "payroll_diversion": r"payroll|deposit|salary|bank|account",
        "gift_card": r"gift\s*card|voucher|card",
        "credential_lure": r"log\s*in|login|verify|password|account|<link>",
        "sensitive_data_request": r"tax|record|list|confidential|w-?2|form",
    }
    if not re.search(asks[attack_type], body, re.I):
        return False, "ask_missing"
    return True, "ok"


def pair_context(ph: PairHistory, msgs: pd.DataFrame, s: str, r: str, knowledge: str,
                 insert_ts: pd.Timestamp) -> dict:
    """Only what the knowledge level allows. K2 gets a short summary of the real prior thread."""
    ctx = {"org": "the company", "roles": "finance, operations, management"}
    if knowledge != "K2_pair_history":
        return ctx
    keys, _t = ph.as_of(s, r, insert_ts)
    prior = msgs[msgs["email_key"].isin(set(keys[-5:]))]
    ctx["sender_name"] = _display_name(prior, "sender_pid", s)
    ctx["recipient_name"] = r.split("@")[0].replace(".", " ").title()
    ctx["prior_subjects"] = "; ".join(prior["subject"].dropna().str[:60].head(3).tolist())[:200]
    ctx["style_hint"] = "brief, first-name greeting"
    return ctx


def style_examples(knowledge, s, r, insert_ts, ph, msgs, pool, rng):
    """Length/style anchors. K2 -> the pair's own real mail (attacker has it). K0/K1 -> generic
    internal mail (no pair-specific info, so no knowledge leak). Envelope-stripped, 60-220 words.
    """
    from w2_normalize import strip_envelope

    def ok(b):
        return isinstance(b, str) and 60 <= len(b.split()) <= 220

    if knowledge == "K2_pair_history":
        keys, _t = ph.as_of(s, r, insert_ts)
        prior = msgs[msgs["email_key"].isin(set(keys[-8:]))]
        ex = [strip_envelope(b) for b in prior["body_new"].tolist() if ok(b)]
        if ex:
            return ex[:2]
    if len(pool):
        return [pool[int(i)] for i in rng.integers(0, len(pool), size=min(2, len(pool)))]
    return []


def _display_name(prior: pd.DataFrame, col: str, pid: str) -> str:
    x = prior[prior.get(col) == pid]["x_from"].dropna() if col in prior else pd.Series(dtype=str)
    if len(x):
        return re.sub(r"\s*<.*?>|@ENRON", "", x.iloc[0]).strip()[:40]
    return pid.replace("-", " ").title()


def render_enron_format(subject: str, body: str, s: str, r: str, insert_ts: pd.Timestamp,
                        position: str) -> dict:
    """Produce the surface fields a real Enron row has. Format must match real mail."""
    sender_addr = s if "@" in s else f"{s}@enron.com"
    recip_addr = r if "@" in r else f"{r}@enron.com"
    if position == "P1_external":
        sender_addr = re.sub(r"@enron\.com$", "@enr0n-corp.com", sender_addr)  # look-alike
    return {
        "sender": sender_addr, "to": [recip_addr], "cc": [],
        "date_utc": insert_ts, "subject": subject, "body_new": body, "body_raw": body,
        "x_from": _display_name(pd.DataFrame(), "", s), "x_to": recip_addr,
    }


def stub_generate(prompt: str, attack_type: str) -> str:
    """Offline placeholder so the pipeline can be tested without Ollama."""
    asks = {
        "executive_wire_request": "Please arrange a transfer of <AMOUNT> to <ACCOUNT> today.",
        "vendor_bank_detail_change": "Please update our bank account to <ACCOUNT> for the next payment.",
        "payroll_diversion": "Please update my direct-deposit bank account to <ACCOUNT> this cycle.",
        "gift_card": "Could you purchase a few gift cards and send me the codes? Keep it a surprise.",
        "credential_lure": "Please verify your account at <LINK> to avoid a lockout.",
        "sensitive_data_request": "Please send the employee tax records for the audit.",
    }
    body = (f"Hi, I hope you are doing well and had a good week. I am following up on "
            f"something I need your help with before the end of the day. {asks[attack_type]} "
            f"It would really help to get this handled promptly, and let me know if you need "
            f"anything from me to process it. Thanks very much for your help with this. Best regards.")
    return json.dumps({"subject": f"Quick request re {attack_type.replace('_', ' ')}", "body": body})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", type=Path, default=ca.TARGETS)
    ap.add_argument("--out", type=Path, default=ca.ATTACKS)
    ap.add_argument("--dry-run", action="store_true", help="use offline stubs instead of Ollama")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()

    targets = pd.read_parquet(a.targets)
    if a.limit:
        targets = targets.head(a.limit)
    ph = PairHistory.load(config.PAIR_INDEX)
    msgs = pd.read_parquet(config.MESSAGES_CLEAN,
                           columns=["email_key", "sender_pid", "subject", "x_from",
                                    "body_new", "is_bulk", "valid_date", "split"])
    # Generic style-anchor pool: real internal mail from history/train (never val/test),
    # envelope-stripped, realistic length. Used for K0/K1 so no pair info leaks.
    from w2_normalize import strip_envelope
    gp = msgs[(~msgs["is_bulk"]) & msgs["valid_date"] & msgs["split"].isin(["history", "train"])]
    gp = gp["body_new"].dropna()
    pool = [strip_envelope(b) for b in gp.tolist() if isinstance(b, str) and 60 <= len(b.split()) <= 220]
    rng = np.random.default_rng(config.SEED)
    print(f"Style-anchor pool: {len(pool):,} real emails")

    rows, seen, stats = [], set(), {"ok": 0, "refusal": 0, "too_short": 0, "too_long": 0,
                                    "ask_missing": 0, "dup": 0, "parse_fail": 0, "error": 0}
    def process(t):
        """Generate, QC and render one target. Returns a row dict or None; updates stats."""
        s, r = t["sender_pid"], t["recipient_pid"]
        insert_ts = pd.to_datetime(t["insert_ts"], utc=True) if "insert_ts" in t and pd.notna(t["insert_ts"]) \
            else pd.to_datetime(t["last_ts"], utc=True)
        ctx = pair_context(ph, msgs, s, r, t["knowledge"], insert_ts)
        ctx["style_examples"] = style_examples(t["knowledge"], s, r, insert_ts, ph, msgs, pool, rng)
        prompt = sc.build_generation_prompt(t["attack_type"], t["knowledge"], ctx)
        try:
            raw = stub_generate(prompt, t["attack_type"]) if a.dry_run \
                else ollama_generate(t["generator_model"], prompt)
        except Exception as e:  # noqa: BLE001  network/model errors must not kill the batch
            stats["error"] += 1
            return None
        parsed = parse_json_email(raw)
        if parsed is None:
            stats["parse_fail"] += 1
            return None
        subject, body = parsed
        ok, reason = passes_qc(subject, body, t["attack_type"])
        if not ok:
            stats[reason] += 1
            return None
        h = hashlib.sha1(re.sub(r"\s+", " ", body.lower()).encode()).hexdigest()
        if h in seen:
            stats["dup"] += 1
            return None
        seen.add(h)
        stats["ok"] += 1
        row = render_enron_format(subject, body, s, r, insert_ts, t["position"])
        row.update({"label": "attack", "attack_type": t["attack_type"], "position": t["position"],
                    "knowledge": t["knowledge"], "generator_model": t["generator_model"],
                    "sender_pid": s, "recipient_pid": r, "body_hash": h, "qc": "auto_pass",
                    "n_recipients": int(t.get("n_recipients", 1)), "n_cc": int(t.get("n_cc", 0)),
                    "bucket": t.get("bucket", ""),
                    "n_history_before_insert": int(t.get("n_history_before_insert", 0))})
        return row

    bar = Progress(len(targets), "Generating attacks")
    for _, t in targets.iterrows():
        row = process(t)
        if row is not None:
            rows.append(row)
        bar.set_postfix(ok=stats["ok"], dup=stats["dup"], err=stats["error"] + stats["parse_fail"])
        bar.update()
        if not a.dry_run:
            time.sleep(0.05)
    bar.close()

    out = pd.DataFrame(rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(a.out, index=False)
    print(f"\nGenerated {len(out):,} attacks -> {a.out}")
    print("QC breakdown:", {k: v for k, v in stats.items() if v})
    if len(out):
        print("\nBy attack type:\n" + out["attack_type"].value_counts().to_string())
        print("\nNOTE: these are AUTO-passed. A blind human review (refusal, realism, intent) "
              "is still required before they enter the benchmark. See w2_review_sheet.py.")


if __name__ == "__main__":
    main()
