# Hard-negative evaluation — attacks vs real money-request look-alikes (H1 + H2)

Positives: 287 BEC attacks.  Hard negatives: 230 H1 (real money requests) + 225 H2 (LLM rewrites).  Encoder minilm.  LR, sender-grouped 5-fold, 5 seeds.

| feature set | AUC | recall@1%FPR | recall@0.1%FPR | Δ r@1%FPR vs content |
|---|---|---|---|---|
| content (semantic) | 0.996 | 0.976 | 0.944 |  |
| content+behaviour | 0.998 | 0.990 | 0.965 | +0.014 |

## Behaviour features by |corr with label| on this hard set
(genuine-signature features = hour_z, off_usual_hours, send_hour_dev, forged_reply, is_reply; placement-artifact features = new_recipient, new_recipient_frac, nrec_z, is_sole_recipient)
| feature | |corr| |
|---|---|
| log_gap_ratio | 0.526 |
| log_n_prior | 0.478 |
| is_reply | 0.469 |
| first_contact | 0.437 |
| new_recipient_frac | 0.425 |
| send_hour_dev | 0.345 |
| off_usual_hours | 0.325 |
| send_hour | 0.320 |
| days_since_last | 0.312 |
| new_recipient | 0.307 |
| hour_z | 0.220 |
| n_prior_pair | 0.203 |
| nrec_z | 0.177 |
| is_sole_recipient | 0.150 |
| n_cc | 0.138 |
| subject_caps_ratio | 0.104 |
| is_forward | 0.083 |
| forged_reply | 0.079 |
| ncc_z | 0.041 |
| subject_len | 0.028 |
| day_of_week | 0.026 |
| is_weekend | 0.022 |
| n_recipients | 0.012 |
| gap_ratio | 0.003 |

## Reading
- If content+behaviour beats content here (positive Δ), behaviour separates BEC from real money-requests — a genuine, defensible result.
- If the top-correlated features are placement ones (new_recipient, nrec_z), the separation is still structural, not genuine; if they are the timing signatures, it is genuine.
- H1/H2 are val/test real emails; small n, so read recall@0.1%FPR cautiously.
