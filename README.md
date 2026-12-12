# Skill-Driven Multi-Agent Data Science System

## Titanic Survival Prediction

An end-to-end, skill-driven multi-agent data science system
for predicting passenger survival using the Titanic dataset.

The system uses specialized Python agents, reusable SKILL.md
instructions, executable YAML policies, automated integrity
checks and reproducible machine learning pipelines.

## Project Objectives

- Implement a specialized multi-agent data science workflow.
- Create reusable SKILL.md instructions and configurations.
- Automate data analysis, preprocessing and model selection.
- Prevent data leakage and reward hacking.
- Perform honest hold-out evaluation.
- Generate reproducible reports and visualizations.

## System Architecture

```mermaid
flowchart TD
    A[Orchestrator Agent] --> B[Data Loading Agent]
    B --> C[Stratified Train-Test Split]
    C --> D[EDA Agent - Training Only]
    D --> E[Preprocessing Agent]
    E --> F[Modeling Agent]
    F --> G[Critic Agent]
    G --> H{Integrity Passed?}
    H -->|GO| I[Evaluation Agent]
    H -->|STOP or FIX-FIRST| J[Block Evaluation]
    I --> K[Post-Evaluation Audit]
    K --> L[Final Reports and Visualizations]
```

## Specialized Agents

| Agent | Responsibility |
|---|---|
| Orchestrator | Coordinates workflow execution |
| Data Loading | Dataset validation and stratified splitting |
| EDA | Training-only exploratory analysis |
| Preprocessing | Leakage-safe feature transformations |
| Modeling | Baseline training and model selection |
| Critic | Integrity auditing and evaluation safeguards |
| Evaluation | Final hold-out performance measurement |

Each agent loads its corresponding SKILL.md file.
Executable YAML policies control data splitting,
feature selection, imputation, cross-validation,
evaluation metrics and integrity thresholds.

## Dataset

Titanic passenger survival dataset.

- Total records: 891
- Original columns: 12
- Training samples: 712
- Hold-out samples: 179
- Target variable: Survived
- Split: Stratified 80/20
- Random seed: 42

Source:
https://github.com/datasciencedojo/datasets/blob/master/titanic.csv

## Models

- DummyClassifier (majority-class baseline)
- Logistic Regression
- Random Forest

All models are evaluated using five-fold stratified
cross-validation on training data. Candidate selection
is based exclusively on mean cross-validation F1 score.

## Cross-Validation Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| DummyClassifier | 0.6166 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| Logistic Regression | 0.8020 | 0.7652 | 0.6997 | 0.7301 | 0.8532 |
| Random Forest | 0.8020 | 0.7594 | 0.7106 | 0.7335 | 0.8625 |

Selected model: Random Forest.

## Final Hold-Out Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| DummyClassifier | 0.6145 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| Random Forest | 0.7933 | 0.7667 | 0.6667 | 0.7132 | 0.8271 |

Random Forest achieved 79.33% hold-out accuracy,
improving over the baseline by 17.88 percentage points.

No model tuning was performed using hold-out performance.

## Anti-Reward-Hacking Safeguards

- Stratified train-test split before preprocessing.
- No overlapping training and test indices.
- Training-only exploratory data analysis.
- Target variable and identifier exclusion.
- Scikit-learn Pipeline and ColumnTransformer.
- Preprocessing fitted within cross-validation folds.
- Consistent validation folds across models.
- Predefined model-selection metric.
- Majority-class baseline comparison.
- Multiple performance metrics.
- Hold-out evaluation after model selection.
- Critic-controlled evaluation gate.
- Post-evaluation metric recomputation.
- Automated positive and negative integrity tests.

## Integrity Audits

The pre-evaluation critic performs 12 integrity checks.

The post-evaluation critic performs 8 additional checks
to verify prediction and metric consistency.

Audit artifacts:

- [Pre-evaluation audit](outputs/reports/integrity_report.json)
- [Post-evaluation audit](outputs/reports/final_audit.json)
- [Automated test results](outputs/test_results.txt)

## Visualizations

### Survival Patterns

![Survival Patterns](outputs/figures/survival_patterns.png)

### Missing Values

![Missing Values](outputs/figures/missing_values.png)

### Class Distribution

![Class Distribution](outputs/figures/class_distribution.png)

### Correlation Matrix

![Correlation Matrix](outputs/figures/correlation_matrix.png)

### Confusion Matrix

![Confusion Matrix](outputs/figures/confusion_matrix.png)

### ROC Curve

![ROC Curve](outputs/figures/roc_curve.png)

### Model Comparison

![Model Comparison](outputs/figures/model_comparison.png)

## Repository Structure

```text
multi-agent-data-science/
├── agents/
│   ├── base.py
│   ├── data_loading.py
│   ├── eda.py
│   ├── preprocessing.py
│   ├── modeling.py
│   ├── critic.py
│   └── evaluation.py
├── skills/
│   ├── orchestrator/SKILL.md
│   ├── data_loading/SKILL.md
│   ├── eda/SKILL.md
│   ├── preprocessing/SKILL.md
│   ├── modeling/SKILL.md
│   ├── evaluation/SKILL.md
│   └── critic/SKILL.md
├── data/
│   └── titanic.csv
├── outputs/
│   ├── figures/
│   ├── reports/
│   ├── models/
│   ├── execution_log.txt
│   └── test_results.txt
├── tests/
│   └── test_integrity.py
├── main.py
├── requirements.txt
└── README.md
```

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Reproduce the Workflow

```bash
python main.py
```

This executes the complete fixed workflow, including
model training, integrity auditing and final evaluation.
The hold-out results must not be used for further tuning.

## Automated Testing

```bash
python -m pytest tests/ -v
```

## Generated Artifacts

- Cross-validation results
- Hold-out evaluation results
- Hold-out predictions
- Data quality reports
- Trained machine learning models
- Seven PNG visualizations
- Pre-evaluation integrity report
- Post-evaluation audit report
- Execution logs
- Automated testing logs

## Limitations

The system uses deterministic, skill-driven Python agents
rather than LLM-powered autonomous agents.

The integrity audits verify implemented safeguards and
result consistency but cannot guarantee the absence of
every possible form of data leakage.

Passenger-level stratified splitting does not guarantee
independence between related passengers or travel groups.

## Technologies

Python, Pandas, NumPy, Scikit-learn, Matplotlib,
Seaborn, PyYAML, Joblib, Pytest and GitHub.

## Demo Video

Video link will be added before final submission.

## Author

Shanila Nehlin

San Jose State University

Master of Science in Software Engineering
