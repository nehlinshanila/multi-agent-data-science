---
name: modeling
description: Trains and selects classification models.

random_seed: 42
cv_folds: 5
selection_metric: f1
metrics:
  - accuracy
  - precision
  - recall
  - f1
  - roc_auc
---

# Modeling Agent

## Instructions
- Train DummyClassifier baseline.
- Train Logistic Regression and Random Forest.
- Use five-fold stratified cross-validation.
- Compare accuracy, precision, recall, F1 and ROC-AUC.
- Select candidate using mean CV F1 only.
- Never use hold-out data for model selection.
