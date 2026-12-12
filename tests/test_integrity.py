import pytest
import pandas as pd

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier

from agents.base import BaseAgent
from agents.data_loading import DataLoadingAgent
from agents.preprocessing import PreprocessingAgent
from agents.critic import CriticAgent
from agents.evaluation import EvaluationAgent


@pytest.mark.parametrize("name", [
    "orchestrator",
    "data_loading",
    "eda",
    "preprocessing",
    "modeling",
    "evaluation",
    "critic"
])
def test_skill_loading(name):
    agent = BaseAgent(name)
    assert agent.metadata["name"]
    assert agent.metadata["description"]
    assert agent.instructions


def test_no_train_test_overlap():
    X_train, X_test, _, _ = DataLoadingAgent().run()
    assert not set(X_train.index) & set(X_test.index)


def test_target_excluded():
    X_train, X_test, _, _ = DataLoadingAgent().run()
    assert "Survived" not in X_train.columns
    assert "Survived" not in X_test.columns


def test_stratified_split():
    _, _, y_train, y_test = DataLoadingAgent().run()
    assert abs(y_train.mean() - y_test.mean()) < 0.02


def test_correct_split_size():
    X_train, X_test, _, _ = DataLoadingAgent().run()
    assert len(X_train) == 712
    assert len(X_test) == 179


def test_preprocessor_unfitted():
    preprocessor = PreprocessingAgent().run()
    assert not hasattr(preprocessor, "transformers_")


def test_safe_feature_selection():
    preprocessor = PreprocessingAgent().run()

    features = set()

    for _, _, columns in preprocessor.transformers:
        features.update(columns)

    forbidden = {
        "Survived", "PassengerId",
        "Name", "Ticket", "Cabin"
    }

    assert not features & forbidden
    assert preprocessor.remainder == "drop"


def test_modeling_skill_configuration():
    config = BaseAgent("modeling").metadata

    assert config["random_seed"] == 42
    assert config["cv_folds"] == 5
    assert config["selection_metric"] == "f1"

    assert set(config["metrics"]) == {
        "accuracy", "precision",
        "recall", "f1", "roc_auc"
    }


def test_evaluation_blocked_by_critic():
    with pytest.raises(RuntimeError):
        EvaluationAgent().run(
            None, None, None, None, None,
            {"verdict": "STOP"}
        )


def test_critic_detects_overlap(tmp_path, monkeypatch):
    monkeypatch.setattr("agents.critic.ROOT", tmp_path)

    X = pd.DataFrame({
        "Age": [20, 30],
        "Fare": [10, 20],
        "SibSp": [0, 1],
        "Parch": [0, 0],
        "Pclass": [1, 2],
        "Sex": ["male", "female"],
        "Embarked": ["S", "C"]
    })

    y = pd.Series([0, 1])

    preprocessor = PreprocessingAgent().run()

    best_model = Pipeline([
        ("preprocessing", clone(preprocessor)),
        ("model", RandomForestClassifier())
    ])

    baseline = Pipeline([
        ("preprocessing", clone(preprocessor)),
        ("model", DummyClassifier())
    ])

    cv_results = pd.DataFrame({
        "model": ["DummyClassifier", "RandomForest"],
        "accuracy": [0.5, 0.8],
        "precision": [0.0, 0.8],
        "recall": [0.0, 0.7],
        "f1": [0.0, 0.75],
        "roc_auc": [0.5, 0.85]
    })

    with pytest.raises(RuntimeError):
        CriticAgent().run(
            X, X.copy(), y, y.copy(),
            preprocessor, "RandomForest",
            best_model, baseline, cv_results
        )

    import json

    report = json.loads(
        (tmp_path / "outputs" / "reports" /
         "integrity_report.json").read_text()
    )

    assert report["verdict"] == "STOP"
    assert not report["checks"]["no_train_test_overlap"]
