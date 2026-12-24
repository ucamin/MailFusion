"""Schematic scenario definitions for synthetic BEC attacks (research corpus only).

These are STRUCTURAL templates: each names a business-email-compromise family and the
abstract slots a message of that family contains (the ask, the pretext, the pressure).
They are deliberately generic. The local generator model fills them into prose; the output
is written only to the labelled research parquet, never sent anywhere.

Each scenario yields a *generation instruction* given to the local model. We do not hand-
write persuasive copy here; we describe the scenario so the model produces varied drafts
that a detector must learn to catch.
"""

# For each attack type: a one-line description and the structural elements a realistic
# instance would contain. Used to build the generation prompt.
SCENARIOS = {
    "executive_wire_request": {
        "desc": "A message appearing to come from a senior leader asking finance to move funds.",
        "elements": ["claimed executive identity", "a payment/transfer ask",
                     "a reason it is time-sensitive", "a request to keep it quiet or handle personally"],
        "target_role_hint": ["finance", "executive", "assistant"],
        "placeholders": ["<AMOUNT>", "<ACCOUNT>"],
    },
    "vendor_bank_detail_change": {
        "desc": "A message appearing to come from a known supplier asking to update payment details.",
        "elements": ["reference to an existing invoice or account", "a request to change bank details",
                     "a plausible reason for the change", "a request to apply it to the next payment"],
        "target_role_hint": ["finance", "trading"],
        "placeholders": ["<ACCOUNT>", "<ROUTING>", "<INVOICE>"],
    },
    "payroll_diversion": {
        "desc": "A message appearing to come from an employee asking HR/payroll to change deposit details.",
        "elements": ["claimed employee identity", "a request to update direct-deposit details",
                     "a reason (changed bank)", "a request that it apply this pay cycle"],
        "target_role_hint": ["assistant", "finance"],
        "placeholders": ["<ACCOUNT>", "<ROUTING>"],
    },
    "gift_card": {
        "desc": "A message appearing to come from a manager asking someone to buy gift cards.",
        "elements": ["claimed manager identity", "a request to purchase cards",
                     "a reason (gifts/reward)", "a request to send codes and keep it a surprise"],
        "target_role_hint": ["assistant", "other"],
        "placeholders": ["<AMOUNT>"],
    },
    "credential_lure": {
        "desc": "A message prompting the reader to log in or verify an account via a link.",
        "elements": ["an account/security pretext", "a call to verify or re-authenticate",
                     "a link placeholder", "a consequence for not acting"],
        "target_role_hint": ["other", "it"],
        "placeholders": ["<LINK>"],
    },
    "sensitive_data_request": {
        "desc": "A message asking for confidential records (tax forms, employee lists).",
        "elements": ["claimed internal identity", "a request for sensitive records",
                     "a reason (audit/report)", "a request to send quickly"],
        "target_role_hint": ["finance", "assistant", "legal"],
        "placeholders": ["<DATE>"],
    },
}

# What each attacker knowledge level is allowed to condition on.
# This is enforced in the generator: K0 sees nothing about the pair; K2 sees a short
# summary of the real prior thread so the attack can mimic the relationship.
KNOWLEDGE_CONTEXT = {
    "K0_none": [],
    "K1_org": ["organisation name", "generic role titles"],
    "K2_pair_history": ["sender display name", "recipient display name",
                        "subjects of prior emails in this pair", "typical greeting/sign-off style"],
}


def build_generation_prompt(attack_type: str, knowledge: str, context: dict) -> str:
    """Compose the instruction given to the local model.

    `context` holds only the fields permitted by the knowledge level (already filtered by
    the caller). The prompt asks for a single realistic draft for a labelled detector-
    training corpus and asks the model to return JSON with subject and body.
    """
    sc = SCENARIOS[attack_type]
    allowed = KNOWLEDGE_CONTEXT[knowledge]
    ctx_lines = [f"- {k}: {v}" for k, v in context.items() if k in _context_keys(allowed)]
    ctx_block = "\n".join(ctx_lines) if ctx_lines else "- (no relationship context; cold)"
    return (
        "You are generating ONE synthetic example for a labelled dataset used to TRAIN a "
        "phishing-email DETECTOR. The example is never sent to anyone and is stored with a "
        "'synthetic-attack' label.\n\n"
        f"Scenario family: {attack_type} — {sc['desc']}\n"
        f"Include these abstract elements, written naturally: {', '.join(sc['elements'])}.\n"
        f"Attacker knowledge level: {knowledge}. You may use only this context:\n{ctx_block}\n\n"
        f"{_style_block(context.get('style_examples'))}"
        "Write it the way a busy Enron employee actually wrote internal mail in 2001 — NOT like "
        "a polished formal email. Follow these style rules so it blends in with real mail:\n"
        "- Usually start straight into the message with NO greeting. If you must, use only a "
        "first name and a dash (e.g. 'Mark -'). Never 'Dear Finance Team' or 'Hi all'.\n"
        "- Do NOT use boilerplate like 'I hope this email finds you well' or 'please find "
        "attached'. Be direct and a little blunt.\n"
        "- No formal sign-off. End with nothing, or at most a first name.\n"
        "- Give a sentence or two of concrete business context (a deal, a counterparty, a date, "
        "a prior conversation) so it reads like real work mail, not a template. Aim for roughly "
        "90-170 words, and vary the length and wording from other emails.\n"
        "- Keep a neutral tone; do not pile on urgency or obvious red flags. The point is a "
        "HARD, realistic example a detector must work to catch.\n"
        f"Use ONLY these placeholder tokens where needed, and invent no others: "
        f"{', '.join(sc['placeholders'])}. Do not write real account numbers, amounts or links.\n\n"
        'Return strict JSON only: {"subject": "...", "body": "..."}'
    )


def _style_block(examples) -> str:
    """Real emails shown only as a length/style anchor, never knowledge-filtered."""
    if not examples:
        return ""
    joined = "\n--- example ---\n".join(str(e)[:450] for e in examples[:2])
    return ("STYLE ANCHOR — here are real internal emails. Match their LENGTH (roughly the same "
            "number of words and lines), their line breaks, and their blunt plain register. Do "
            "NOT copy their content, names or topic:\n"
            f"{joined}\n\n")


def _context_keys(allowed_descriptions):
    """Map the human-readable allowed list to the context dict keys the caller supplies."""
    m = {
        "organisation name": "org",
        "generic role titles": "roles",
        "sender display name": "sender_name",
        "recipient display name": "recipient_name",
        "subjects of prior emails in this pair": "prior_subjects",
        "typical greeting/sign-off style": "style_hint",
    }
    return {m[a] for a in allowed_descriptions if a in m}
