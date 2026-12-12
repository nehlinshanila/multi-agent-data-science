---
name: data-loading
description: Loads, validates and splits the dataset.
random_seed: 42
test_size: 0.2
target: Survived
---

# Data Loading Agent

## Instructions
- Validate dataset schema and target labels.
- Check duplicate passenger IDs.
- Separate features and target.
- Use stratified 80/20 train-test split.
- Use random seed 42.
- Ensure train-test indices do not overlap.
