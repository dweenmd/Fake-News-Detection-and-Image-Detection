# VeriFact AI — ML Model Comparison Report

| Dataset | Model | Accuracy (%) | Macro Precision (%) | Macro Recall (%) | Macro F1 (%) | Time (s) | Confusion Matrix `[[TN,FP],[FN,TP]]` |
|---|---|---:|---:|---:|---:|---:|---|
| English (ISOT) | LogisticRegression (Balanced) | 96.05 | 95.64 | 96.12 | 95.87 | 4.16 | `[[9087, 332], [624, 14130]]` |
| English (ISOT) | LinearSVC (Balanced) | 97.32 | 97.05 | 97.36 | 97.2 | 8.66 | `[[9184, 235], [412, 14342]]` |
| English (ISOT) | MultinomialNB | 89.62 | 88.84 | 89.86 | 89.24 | 0.25 | `[[8569, 850], [1660, 13094]]` |
| English (ISOT) | RandomForest (60 trees) | 92.52 | 91.96 | 92.42 | 92.18 | 19.04 | `[[8666, 753], [1056, 13698]]` |
