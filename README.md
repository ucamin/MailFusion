# MailFusion

A lightweight, fully on-premises detector for LLM-generated BEC and phishing email. MailFusion fuses a **semantic channel** (a frozen MiniLM sentence encoder) with a **behavioural-deviation channel** (24 leakage-safe features in 5 families) and classifies with a logistic-regression head. It runs on a single CPU core in about 12 ms per email.

## What this project shows

Two findings, stated honestly:

1. **The behavioural channel is the contribution.** Across every test — in-distribution, across unseen generators, and against hard money-request look-alikes — content+behaviour beats content alone (+0.007 to +0.014 recall@1%FPR). On the CERT insider-threat corpus, where the message content is synthetic, behaviour is the *only* usable signal.
2. **A caution on evaluation.** On this injected Enron benchmark a trivial TF-IDF word model matches or beats the semantic detector everywhere, because the injected attacks are lexically easy to separate. Recall on an injected corpus therefore cannot, by itself, justify a detector. This is a finding about how LLM-phishing detectors should be evaluated, not a failure of the method.

## Architecture

![MailFusion architecture](figures/fig1_architecture.png)

An email is encoded by a frozen MiniLM model (384 dimensions) and, in parallel, scored for behavioural deviation from the sender's history (24 features across temporal, relationship, volume, thread-integrity and subject-structure families). The two vectors are concatenated (408 dimensions) and classified by logistic regression. Nothing is fine-tuned; the encoder is frozen, so it is fixed-size and vocabulary-independent — unlike a lexical model, whose vocabulary grows and drifts.

## Key results

### The behavioural channel adds consistent value
![Behaviour value](figures/fig2_behaviour_value.png)

content+behaviour beats content alone in every setting. This gain is the contribution, and it is largest exactly where it should be — on the hard negatives and across generators.

### Robustness and evaluation validity
![Cross-generator](figures/fig3_cross_generator.png)

Content-based detection is robust across generators: both the semantic encoder and a lexical TF-IDF model hold on an unseen generator, while a writing-*style* detector collapses (0.79 to 0.12). That TF-IDF is equally robust is the evaluation-validity point: the benchmark's injected attacks are lexically easy, so cross-generator recall does not separate a lexical model from a semantic one.

### Deployability
![Cost](figures/fig4_cost.png)

At about $0.10 to $0.30 per million emails on commodity CPU, MailFusion is roughly 1,300 to 60,000 times cheaper than screening the same volume through an LLM API.

## Why the semantic encoder, if TF-IDF matches it?

Honestly, not for a recall win on this benchmark — TF-IDF is a strong baseline here. The frozen encoder is chosen because it is fixed-size and vocabulary-independent (a lexical model must be retrained as vocabulary drifts), and because it fuses cleanly with the behavioural channel, which is where the real signal is. The harder CERT setting, where content is synthetic, is where behaviour proves out.

## Repository structure

```
src/      experiment and model code
figures/  methodology and result figures
docs/     consolidated results and decision log
```

## Reproducing the experiments

1. Prepare the datasets (Enron with injected LLM-BEC attacks; CERT r6.2 for the behaviour-only supplement).
2. Build semantic embeddings (frozen MiniLM) and behavioural features.
3. Run the evaluation scripts in `src/` (slice, hard-negative, cross-generator with a TF-IDF baseline, latency, cost, category ablation).

All results are pooled over five random seeds; across seeds, recall@1%FPR varied by at most 0.002.

## Datasets

- **Enron** email corpus (primary), with LLM-generated BEC attacks injected.
- **CERT r6.2** insider-threat dataset (behaviour-only supplement).

Both are publicly available.

## Citation

S. M. Aminur Rahman, University of Canberra. ORCID: 0009-0001-5229-2645.
(Add the paper citation once published.)

## License

MailFusion is released under the MIT License.

Copyright (c) 2026 S. M. Aminur Rahman.

See the [LICENSE](LICENSE) file for the full license terms.
