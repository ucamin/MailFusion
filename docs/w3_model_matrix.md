# MailFusion model matrix (Enron pilot)

Rows 77,489, attacks 287, prevalence 0.370%.
Metric: recall at 1% FPR (out-of-fold, StratifiedGroupKFold by recipient).

            feature_set   model   AUC  recall@1%FPR  ci_lo  ci_hi
  style_only (baseline)  logreg 0.963         0.282  0.226  0.350
  style_only (baseline) histgbm 0.978         0.787  0.741  0.838
surface_only (baseline)  logreg 0.885         0.080  0.048  0.113
surface_only (baseline) histgbm 0.961         0.672  0.621  0.722
              behaviour  logreg 0.879         0.348  0.289  0.395
              behaviour histgbm 0.903         0.429  0.372  0.485
                 bridge  logreg 0.757         0.007  0.000  0.018
                 bridge histgbm 0.739         0.056  0.030  0.087
     content (semantic)  logreg 0.996         0.948  0.921  0.973
     content (semantic) histgbm 0.981         0.864  0.821  0.901
      content+behaviour  logreg 0.996         0.941  0.913  0.967
      content+behaviour histgbm 0.979         0.871  0.828  0.909
       MailFusion (all)  logreg 0.996         0.955  0.932  0.978
       MailFusion (all) histgbm 0.980         0.875  0.826  0.912

## MailFusion vs content-only (recall@1%FPR, bootstrap)
- difference = +0.011  (95% CI -0.007 to +0.029)
- not significant

## S1 gate
- Pass if style_only and surface_only recall@1%FPR are LOW (do not solve the task).
- Pass if MailFusion beats content-only significantly (above).
