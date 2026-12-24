# Robustness: leave-one-generator-out (Enron)

Train on real mail + attacks from the other generators; test on the held-out
generator's attacks. A fingerprint-riding model drops; generator-agnostic features hold.

## Per held-out generator (recall@1%FPR)
heldout_generator      gemma3:27b  mistral:7b  qwen2.5:14b
feature_set                                               
MailFusion (all)            0.866       0.900         0.97
behaviour                   0.351       0.433         0.27
bridge                      0.010       0.000         0.00
content (semantic)          0.876       0.900         0.96
content+behaviour           0.866       0.889         0.95
style_only (baseline)       0.052       0.167         0.15

## Average across held-out generators
                         AUC  recall@1%FPR
feature_set                               
MailFusion (all)       0.992         0.912
behaviour              0.880         0.351
bridge                 0.753         0.003
content (semantic)     0.990         0.912
content+behaviour      0.991         0.902
style_only (baseline)  0.899         0.123

## Reading
- If content/style DROP but behaviour+bridge/MailFusion HOLD, the novel channels give
  robustness the content fingerprint cannot. That is the contribution.
- If MailFusion also drops to behaviour-only levels, the content channel was carrying it
  and does not transfer; report honestly.
