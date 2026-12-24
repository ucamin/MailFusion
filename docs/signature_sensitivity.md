# Signature-sensitivity sweep (Enron compromised-account slice)

Recall@0.1%FPR as the injection-signature strength varies (0 = no signatures).
A gain present across a range, not just one tuning, is defensible; scale 0 is the floor.

 n_attacks  content_r1  content_r01    mf_r1   mf_r01  incremental  scale
       228     0.95614     0.868421 0.986842 0.951754            7    0.0
       228     0.95614     0.868421 0.982456 0.964912            6    0.5
       228     0.95614     0.868421 0.991228 0.942982            8    1.0
       228     0.95614     0.868421 0.991228 0.982456            8    1.5
       228     0.95614     0.868421 0.995614 0.973684            9    2.0

## Reading
- scale 0 shows what behaviour adds with NO injected signature (expected: little) — the honest floor.
- A gain that rises smoothly and holds across scales is a dose-response, not a one-point artifact.
- Report alongside CERT, where behaviour detects REAL anomalies with no injection.
