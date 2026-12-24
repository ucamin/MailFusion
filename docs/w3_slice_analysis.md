# MailFusion slice analysis (encoder=minilm)

Slice: 230 compromised-account attacks vs 27303 established-relationship real emails. LR, recipient-grouped 5-fold, pooled OOF, 5 seeds.
Enron behaviour is injected — validity test is CERT.
Dropped features (confound check): ['days_since_last']

## 1. Metrics + confusion matrix at a 1%FPR budget
| feature set | AUC | r@1%FPR | r@0.1%FPR | TP | FP | FN | TN |
|---|---|---|---|---|---|---|---|
| content (semantic) | 0.994 | 0.957 | 0.891 | 220 | 238 | 10 | 27065 |
| MailFusion (full) | 1.000 | 0.991 | 0.948 | 228 | 270 | 2 | 27033 |
| MailFusion (lean, corr-filtered) | 0.999 | 0.987 | 0.952 | 227 | 119 | 3 | 27184 |

## 2. Incremental catch (lean MailFusion vs content, same 1%FPR budget)
- BEC recovered by MailFusion that content-only MISSES: **7/230 (3.0%)**
- Lost (content catches, MailFusion misses): 0/230 (0.0%)
- Net: 7

## 3. Correlation-based feature selection
- Kept (27): ['bridge_firstcontact', 'log_gap_ratio', 'bridge_min', 'send_hour', 'bridge_knn', 'bridge_centroid', 'is_sole_recipient', 'hour_z', 'nrec_z', 'off_usual_hours', 'send_hour_dev', 'log_n_prior', 'is_forward', 'subject_caps_ratio', 'subject_len', 'is_reply', 'new_recipient_frac', 'n_recipients', 'n_prior_emb', 'ncc_z', 'day_of_week', 'is_weekend', 'n_cc', 'gap_ratio', 'new_recipient', 'first_contact', 'forged_reply']
- Dropped redundant (|r|>0.95): ['n_prior_pair']

## 4. Non-semantic features by |corr with label|
| feature | |corr| |
|---|---|
| bridge_firstcontact | 0.328 |
| log_gap_ratio | 0.146 |
| bridge_min | 0.091 |
| send_hour | 0.086 |
| bridge_knn | 0.080 |
| bridge_centroid | 0.076 |
| is_sole_recipient | 0.072 |
| hour_z | 0.068 |
| nrec_z | 0.066 |
| off_usual_hours | 0.065 |
| send_hour_dev | 0.064 |
| log_n_prior | 0.058 |
| is_forward | 0.046 |
| subject_caps_ratio | 0.042 |
| subject_len | 0.033 |
| is_reply | 0.029 |
| new_recipient_frac | 0.027 |
| n_recipients | 0.026 |
| n_prior_emb | 0.025 |
| n_prior_pair | 0.023 |
| ncc_z | 0.022 |
| day_of_week | 0.013 |
| is_weekend | 0.011 |
| n_cc | 0.005 |
| gap_ratio | 0.003 |
| new_recipient | 0.001 |
| first_contact | 0.000 |
| forged_reply | 0.000 |
