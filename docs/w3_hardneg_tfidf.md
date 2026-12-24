# Hard-negative evaluation with TF-IDF baseline — attacks vs real money-request look-alikes (H1 + H2)

Positives: 287 BEC attacks.  Hard negatives: 230 H1 (real money requests) + 225 H2 (LLM rewrites).  Encoder minilm.  LR, sender-grouped 5-fold, 5 seeds.

| feature set | AUC | recall@1%FPR | recall@0.1%FPR | Δ r@1%FPR vs content |
|---|---|---|---|---|
| content (semantic) | 0.996 | 0.976 | 0.944 |  |
| content+behaviour | 0.998 | 0.990 | 0.965 | +0.014 |
| TF-IDF (lexical) | 0.999 | 0.986 | 0.972 | +0.010 |

## Reading
- If content+behaviour and the semantic model beat TF-IDF here, the lexical baseline fails on confusable cases and MailFusion's semantic+behaviour design is justified.
- If TF-IDF matches them here too, the honest paper leans on deployability and the behaviour contribution, not on beating lexical features.
- H1/H2 are val/test real emails; small n, so read recall@0.1%FPR cautiously.
