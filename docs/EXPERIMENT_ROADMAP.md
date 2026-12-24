# MailFusion — experiment roadmap and decision guide

This lays out every experiment, what it needs, what it proves, and its honest limits, so the paper
direction can be chosen from evidence. MailFusion is already justified on one dataset (Enron): on the
compromised-account slice it raises recall at strict false-positive budgets and roughly halves false
alarms, and the gain survives removing the `days_since_last` selection confound.

## Where things stand

- Content (semantic) is a strong detector but saturates in-distribution and partly rides the LLM
  generator fingerprint.
- Under leave-one-generator-out, content holds and style collapses — semantic captures transferable
  intent.
- MailFusion (content + behavioural deviation) beats content on the compromised-account slice:
  recall@0.1%FPR 0.877 to 0.947, false positives 232 to 119 (confound removed).
- The behaviour gain depends on attacks carrying realistic BEC signatures, which on Enron are injected.
  CERT is the real-behaviour test.

## Phase 1 — CERT validation (both options)

Running both gives two perspectives, even if the numbers differ.

### Option A — real anomalies (removes the injection concern)

Uses CERT's own red-team ground truth, so the anomalous behaviour is real, not injected.
- Needs: the CERT `answers/` folder (present), CERT prepped through clean-window and pair-index.
- Step 1 (built): `MAILFUSION_DATASET=cert python src/cert_label_answers.py --answers <path>`
  -> `cert_malicious_labels.parquet` (label_malicious = flagged email events; label_insider =
  emails from a flagged user within their attack window).
- Step 2 (next build): a CERT behavioural-evaluation script that builds a labelled set from those
  labels, computes the behaviour-v2 features, and tests whether behavioural deviation separates
  malicious from benign (recall@FPR, confusion, incremental catch), with progress/ETA/resume.
- Proves: the behavioural-deviation method detects real anomalous email activity with no injection.
- Honest limit: CERT's threat is insider exfiltration, not BEC; content is synthetic, so this
  validates the behaviour channel cross-threat, not the semantic channel.

### Option B — inject BEC on CERT (cross-organisation generalisation)

Runs the same injection pipeline on CERT's real communication graph.
- Needs: CERT prepped, Ollama for generation (GPU server).
- Steps (existing pipeline via the dataset switch):
  `MAILFUSION_DATASET=cert python src/w2_select_targets.py --n 300`
  `... w2_generate_attacks.py` -> `w2_fill_placeholders.py` -> `w2_attack_signatures.py`
  `... w2_leakage_tests.py` (re-check) -> `w3_build_dataset.py` -> `w3_semantic.py --model minilm`
  `... w3_behavioural.py` -> `w3_bridge.py` -> `w3_bridge_slice.py` / `w3_slice_analysis.py`
- Proves: the method generalises to a different real organisation (not Enron-specific).
- Honest limit: re-injects the same signatures, so it does NOT remove the circularity — state this.

## Phase 2 — Runtime + cost (comparability and deployability)

- Built: `MAILFUSION_ENCODER=minilm python src/w3_runtime_cost.py` -> per-email serving latency and
  model size per classifier, plus end-to-end CPU latency (embed + classify).
- Proves: MailFusion runs at CPU speed, fusion adds no measurable latency over content, model is tiny.
- Pair with the encoder sweep (`encoder_cost.csv`) for the accuracy-vs-cost-vs-robustness table.
- Honest limit: do not quote a measured hosted-LLM latency; state the contrast qualitatively.

## Phase 3 — Robustness consolidation (for the final tables)

- Full run: regenerate 2,000 attacks (not 300) for a stable recall@0.1%FPR before final numbers.
- Report both operating points (1%FPR and 0.1%FPR), in-distribution and leave-one-generator-out.
- Add hard negatives (H1 real money-request emails, H2 LLM rewrites) to the evaluation negatives so
  precision is tested against look-alikes, not ordinary mail.

## Phase 4 — Digital-twin demo / live implementation

- A fictional user (public profile + private calendar, contacts, threads) as a demo testbed and a
  live inbox-scoring showcase.
- Build after detection is confirmed: it demonstrates deployment, it does not add detection evidence.
- Honest note: a 60-email synthetic twin is a demo, not a benchmark; keep the quantitative claims on
  Enron and CERT.

## Phase 5 — Explanation and truthfulness

- Per-alert explanation (which channel fired, which behavioural deviation) and a calibrated confidence
  tier (ties to the capstone's selective-escalation idea).
- Test whether the explanation and confidence stay faithful under shift to LLM-generated phishing.
- Build last; it is the interpretability layer on top of a validated detector.

## Decision points

- If Option A shows behaviour detects real anomalies -> the behaviour contribution is bulletproof;
  lead the paper with it.
- If Option A is weak but Option B generalises -> frame as cross-organisation generalisation with the
  injection caveat stated.
- If both are weak -> the honest paper is the evaluation/robustness/cost contribution (cross-generator
  validity + CPU deployability), with behaviour reported as a limited add-on.
- Runtime/cost (Phase 2) strengthens every version via the deployability angle.

## Recommended order

1. Phase 1 Option A step 2 (real-anomaly evaluation) — the decisive test.
2. Phase 2 runtime/cost — quick, strengthens the story regardless.
3. Phase 1 Option B — cross-org generalisation.
4. Phase 3 consolidation (full 2,000-attack run) for final tables.
5. Phases 4 and 5 once the detection direction is locked.
