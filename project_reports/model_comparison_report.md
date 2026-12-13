# VeriFact AI — ML Model Comparison Report

| Dataset | Model | Accuracy (%) | Macro Precision (%) | Macro Recall (%) | Macro F1 (%) | Time (s) | Confusion Matrix `[[TN,FP],[FN,TP]]` |
|---|---|---:|---:|---:|---:|---:|---|
| English (ISOT) | LogisticRegression (Balanced) | 95.87 | 95.82 | 95.89 | 95.85 | 2.83 | `[[8843, 334], [474, 9895]]` |
| English (ISOT) | LinearSVC (Balanced) | 97.5 | 97.46 | 97.53 | 97.49 | 8.01 | `[[8991, 186], [303, 10066]]` |
| English (ISOT) | MultinomialNB | 89.52 | 89.5 | 89.64 | 89.51 | 0.19 | `[[8409, 768], [1280, 9089]]` |
| English (ISOT) | RandomForest (60 trees) | 92.11 | 92.06 | 92.15 | 92.09 | 14.29 | `[[8508, 669], [873, 9496]]` |
