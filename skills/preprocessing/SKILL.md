---
name: preprocessing
description: Builds leakage-safe preprocessing pipelines.
numerical_features:
- Age
- SibSp
- Parch
- Fare
categorical_features:
- Pclass
- Sex
- Embarked
numerical_imputation: median
categorical_imputation: most_frequent
---

# Preprocessing Agent

## Instructions
- Exclude Survived and PassengerId.
- Exclude Name, Ticket and Cabin.
- Use median numerical imputation.
- Use most-frequent categorical imputation.
- Scale numerical features.
- One-hot encode categorical features.
- Fit transformations inside training folds only.
