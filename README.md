# MailFusion (MailFusion: A CPU-Viable Semantic–Behavioural Detector for LLM-Generated Business Email Compromise)

A lightweight, CPU-viable detector for LLM-generated BEC and phishing email. MailFusion fuses a **semantic channel** (a frozen MiniLM sentence encoder) with a **behavioural-deviation channel** (24 leakage-safe features in 5 families) and classifies with a logistic-regression head.

## Overview

Content-only detectors overfit the writing style of whichever LLM produced the training attacks. MailFusion adds a behavioural channel built from sender history (no label use, no lexical or urgency cues) so the detector keeps working when the attacker's text generator is unseen. The whole model runs in about 12 ms per email on a CPU, at a tiny fraction of LLM-API screening cost.

## Architecture

![MailFusion architecture](figures/fig1_architecture.png)

An email is encoded by a frozen MiniLM model (384 dimensions) and, in parallel, scored for behavioural deviation from the sender's history (24 features across temporal, relationship, volume, thread-integrity and subject-structure families). The two vectors are concatenated (408 dimensions) and classified by logistic regression. Nothing is fine-tuned; the encoder is frozen.

## Key results

### Cross-generator robustness
![Cross-generator](figures/fig2_cross_generator.png)

The core finding on evaluation validity: a lexical TF-IDF model scores 0.984 in-distribution (above fusion) yet collapses on a held-out generator (see paper), while the frozen semantic channel holds at 0.944. In-distribution recall alone is not a safe basis for choosing a detector; the cross-generator number is the one that reflects deployment.

### Deployability (cost)
![Cost](figures/fig3_cost.png)

At about $0.10 to $0.30 per million emails on commodity CPU, MailFusion is roughly 1,300 to 60,000 times cheaper than screening the same volume through an LLM API.

## Repository structure

```
src/      experiment and model code
figures/  methodology and result figures
docs/     consolidated results and decision log
```

## Reproducing the experiments

1. Prepare the datasets (Enron with injected LLM-BEC attacks; CERT r6.2 for the behaviour-only supplement).
2. Build semantic embeddings (frozen MiniLM) and behavioural features.
3. Run the evaluation scripts in `src/` (slice, hard-negative, cross-generator, latency, cost, category ablation).

All results are pooled over five random seeds; across seeds, recall@1%FPR varied by at most 0.002.

## Datasets

- **Enron** email corpus (primary), with LLM-generated BEC attacks injected.
- **CERT r6.2** insider-threat dataset (behaviour-only supplement).

Both are publicly available.

## Citation

S. M. Aminur Rahman, University of Canberra. ORCID: 0009-0001-5229-2645.
(Add the paper citation once published.)

## License

Add your chosen license (for example, MIT) as a `LICENSE` file before publishing.
