# Runtime + cost (encoder=minilm)

Per-email serving latency and model size. Behavioural features are lightweight metadata ops;
end-to-end CPU latency is dominated by the encoder embedding.

## Classifier cost
| feature_set   | classifier   |   n_features |   fit_s |   infer_ms_email |   model_KB |
|:--------------|:-------------|-------------:|--------:|-----------------:|-----------:|
| content       | LogReg       |          384 |    1.03 |           0.003  |       13.1 |
| content       | RandomForest |          384 |    1.6  |           0.035  |     6145.8 |
| content       | MLP          |          384 |    5.47 |           0.0029 |     1560.9 |
| MailFusion    | LogReg       |          408 |    0.65 |           0.0045 |       13.8 |
| MailFusion    | RandomForest |          408 |    1.56 |           0.035  |     5936.8 |
| MailFusion    | MLP          |          408 |    5.25 |           0.0032 |     1657.5 |

## End-to-end per-email latency (CPU)
- Encoder embed (minilm): 30.5 ms/email
- Classifier inference: < 0.1 ms/email (see table)
- **End-to-end ≈ 30.5 ms/email** — fusion adds no measurable latency over content, since both use the same embedding and the behavioural head is trivial.
- Contrast: a hosted LLM classifier is typically hundreds to thousands of ms/email plus per-call cost and network dependence — state the comparison, do not claim a measured LLM number.
