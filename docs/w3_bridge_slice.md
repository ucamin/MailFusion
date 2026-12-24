# Bridge slice test — does fusion help where the bridge is designed to?

Encoder: minilm.  Slice = compromised-account attacks (P2/P3) vs established-relationship real email.
Slice size: 228 attacks (140 P2, 88 P3) + 27303 established-real negatives.
Attacks per generator in slice: {'qwen2.5:14b': 81, 'gemma3:27b': 74, 'mistral:7b': 73}
Established = first_contact=0 and n_prior_pair >= 5.

Decision rule (pre-stated): if content+bridge / MailFusion beats content-only by a clear margin here — especially leave-one-generator-out — the bridge is validated. If not, demote it.

### In-distribution (grouped CV) — LR

| feature set | AUC | recall@1%FPR | recall@0.1%FPR | Δ r@1%FPR vs content |
|---|---|---|---|---|
| content (semantic) | 0.993 | 0.961 ± 0.008 | 0.847 |  |
| behaviour | 0.958 | 0.620 ± 0.006 | 0.197 | -0.340 |
| bridge | 0.779 | 0.035 ± 0.007 | 0.003 | -0.925 |
| content+behaviour | 0.999 | 0.986 ± 0.003 | 0.938 | +0.025 |
| content+bridge | 0.994 | 0.947 ± 0.007 | 0.818 | -0.013 |
| MailFusion (all) | 0.999 | 0.988 ± 0.002 | 0.951 | +0.027 |

### Leave-one-generator-out — LR

| feature set | AUC | recall@1%FPR | recall@0.1%FPR | Δ r@1%FPR vs content |
|---|---|---|---|---|
| content (semantic) | 0.989 | 0.919 ± 0.012 | 0.738 |  |
| behaviour | 0.940 | 0.580 ± 0.007 | 0.166 | -0.339 |
| bridge | 0.770 | 0.040 ± 0.000 | 0.002 | -0.879 |
| content+behaviour | 0.997 | 0.955 ± 0.007 | 0.861 | +0.036 |
| content+bridge | 0.988 | 0.884 ± 0.010 | 0.705 | -0.035 |
| MailFusion (all) | 0.998 | 0.950 ± 0.005 | 0.871 | +0.031 |

## How to read it
- Compare `content+bridge` and `MailFusion (all)` against `content (semantic)` — the Δ column.
- A positive Δ at recall@1%FPR (and @0.1%FPR) under leave-one-generator-out is the result that validates the bridge as the core innovation.
- `bridge` and `behaviour` alone are expected to be weak; the claim is that they ADD to content on this slice, not that they beat it alone.
- recall@0.1%FPR on a small negative pool is noisy — read it with the slice size above.
