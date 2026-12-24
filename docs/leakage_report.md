# Leakage tests (pre-registered gate)

Threshold: upper CI of AUC must be <= 0.6

## L1_style vs H2_llm_rewrite: FAIL (benchmark may be contaminated)
- n = 332 (253 attacks)
- AUC = 0.920  (95% CI 0.874–0.959)
- An AUC near 0.5 is good here: it means style/format alone cannot tell them apart.

## L2_format vs H1_real_money_request: FAIL (benchmark may be contaminated)
- n = 313 (253 attacks)
- AUC = 0.821  (95% CI 0.753–0.879)
- An AUC near 0.5 is good here: it means style/format alone cannot tell them apart.

---
**Overall: FAIL/INCOMPLETE — fix generation first**
