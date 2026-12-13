# VeriFact AI — ML Model Comparison Report

| Dataset | Model | Accuracy (%) | Macro Precision (%) | Macro Recall (%) | Macro F1 (%) | Time (s) | Confusion Matrix `[[TN,FP],[FN,TP]]` |
|---|---|---:|---:|---:|---:|---:|---|
| English (ISOT) | LogisticRegression (Balanced) | 98.04 | 98.04 | 98.04 | 98.04 | 0.87 | `[[3323, 87], [47, 3365]]` |
| English (ISOT) | LinearSVC (Balanced) | 98.68 | 98.68 | 98.68 | 98.68 | 0.68 | `[[3353, 57], [33, 3379]]` |
| English (ISOT) | MultinomialNB | 94.61 | 94.61 | 94.61 | 94.61 | 0.1 | `[[3225, 185], [183, 3229]]` |
| English (ISOT) | RandomForest (60 trees) | 95.16 | 95.34 | 95.16 | 95.16 | 4.02 | `[[3138, 272], [58, 3354]]` |
