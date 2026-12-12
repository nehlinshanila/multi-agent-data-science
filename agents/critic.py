import json
import numpy as np

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from agents.base import BaseAgent, ROOT


class CriticAgent(BaseAgent):

    def __init__(self):
        super().__init__("critic")

    def run(self, X_train, X_test, y_train, y_test,
            preprocessor, best_name, best_model,
            baseline, cv_results):

        checks = {}

        checks["no_train_test_overlap"] = (
            not bool(set(X_train.index) & set(X_test.index))
        )

        checks["target_excluded"] = (
            "Survived" not in X_train.columns
            and "Survived" not in X_test.columns
        )

        checks["index_alignment"] = (
            X_train.index.equals(y_train.index)
            and X_test.index.equals(y_test.index)
        )

        checks["stratified_distribution"] = (
            abs(y_train.mean() - y_test.mean()) < self.metadata["max_class_distribution_difference"]
        )

        checks["correct_split_ratio"] = (
            abs(len(X_test) /
                (len(X_train) + len(X_test)) - self.metadata["expected_test_ratio"]) < self.metadata["split_ratio_tolerance"]
        )

        checks["original_preprocessor_unfitted"] = (
            not hasattr(preprocessor, "transformers_")
        )

        checks["model_pipeline"] = (
            isinstance(best_model, Pipeline)
            and isinstance(
                best_model.named_steps.get("preprocessing"),
                ColumnTransformer
            )
        )

        checks["baseline_pipeline"] = (
            isinstance(baseline, Pipeline)
            and isinstance(
                baseline.named_steps.get("model"),
                DummyClassifier
            )
        )

        allowed = {
            "Age", "SibSp", "Parch", "Fare",
            "Pclass", "Sex", "Embarked"
        }

        selected_features = set()

        for name, transformer, columns in preprocessor.transformers:
            selected_features.update(columns)

        checks["safe_feature_selection"] = (
            selected_features == allowed
            and preprocessor.remainder == "drop"
        )

        required_metrics = {
            "accuracy", "precision", "recall",
            "f1", "roc_auc"
        }

        checks["multiple_metrics"] = (
            required_metrics.issubset(cv_results.columns)
            and np.isfinite(
                cv_results[sorted(required_metrics)].to_numpy()
            ).all()
        )

        checks["baseline_present"] = (
            "DummyClassifier" in cv_results["model"].values
        )

        candidates = cv_results[
            cv_results["model"] != "DummyClassifier"
        ]

        expected_best = candidates.loc[
            candidates["f1"].idxmax(), "model"
        ]

        checks["correct_cv_model_selection"] = (
            best_name == expected_best
        )

        checks = {
            name: bool(value)
            for name, value in checks.items()
        }

        passed = sum(checks.values())
        total = len(checks)

        critical = [
            "no_train_test_overlap",
            "target_excluded",
            "safe_feature_selection"
        ]

        if all(checks.values()):
            verdict = "GO"
        elif any(not checks[name] for name in critical):
            verdict = "STOP"
        else:
            verdict = "FIX-FIRST"

        report = {
            "verdict": verdict,
            "passed": passed,
            "total": total,
            "checks": checks
        }

        reports = ROOT / "outputs" / "reports"
        reports.mkdir(parents=True, exist_ok=True)

        with open(reports / "integrity_report.json", "w") as f:
            json.dump(report, f, indent=4)

        print("\n=== CRITIC INTEGRITY AUDIT ===")

        for name, result in checks.items():
            status = "PASS" if result else "FAIL"
            print(f"[{status}] {name}")

        print(f"\nChecks passed: {passed}/{total}")
        print(f"Verdict: {verdict}")

        if verdict != "GO":
            raise RuntimeError(
                "Integrity audit failed. Evaluation blocked."
            )

        return report

    def audit_evaluation(self, y_test, best_name):

        import pandas as pd

        from sklearn.metrics import (
            accuracy_score, precision_score,
            recall_score, f1_score, roc_auc_score
        )

        reports = ROOT / "outputs" / "reports"

        results = pd.read_csv(
            reports / "holdout_results.csv"
        )

        predictions = pd.read_csv(
            reports / "holdout_predictions.csv",
            index_col="row_index"
        )

        metrics = {
            "accuracy": accuracy_score,
            "precision": lambda y, p: precision_score(
                y, p, zero_division=0
            ),
            "recall": lambda y, p: recall_score(
                y, p, zero_division=0
            ),
            "f1": lambda y, p: f1_score(
                y, p, zero_division=0
            ),
            "roc_auc": roc_auc_score
        }

        checks = {
            "correct_sample_count":
                len(predictions) == len(y_test),

            "correct_holdout_indices":
                predictions.index.equals(y_test.index),

            "correct_actual_labels":
                np.array_equal(
                    predictions["actual"], y_test
                ),

            "baseline_and_selected_model":
                sorted(results["model"].tolist()) ==
                sorted(["DummyClassifier", best_name]),

            "all_metrics_present":
                set(metrics).issubset(results.columns),

            "valid_metric_ranges":
                results[list(metrics)].ge(0).all().all()
                and results[list(metrics)].le(1).all().all()
        }

        consistent = True
        valid_predictions = True

        for _, row in results.iterrows():

            name = row["model"]
            labels = predictions[f"{name}_prediction"]
            probabilities = predictions[f"{name}_probability"]

            valid_predictions &= (
                labels.isin([0, 1]).all()
                and probabilities.between(0, 1).all()
            )

            for metric, function in metrics.items():

                values = (
                    probabilities
                    if metric == "roc_auc"
                    else labels
                )

                actual_score = function(
                    predictions["actual"], values
                )

                consistent &= np.isclose(
                    actual_score,
                    row[metric],
                    atol=1e-10
                )

        checks["valid_predictions"] = valid_predictions
        checks["metrics_recomputed_correctly"] = consistent

        checks = {
            key: bool(value)
            for key, value in checks.items()
        }

        verdict = "GO" if all(checks.values()) else "STOP"

        report = {
            "verdict": verdict,
            "passed": sum(checks.values()),
            "total": len(checks),
            "checks": checks
        }

        with open(reports / "final_audit.json", "w") as f:
            json.dump(report, f, indent=4)

        print("\n=== POST-EVALUATION AUDIT ===")

        for name, result in checks.items():
            print(f"[{'PASS' if result else 'FAIL'}] {name}")

        print(f"Checks passed: {report['passed']}/{report['total']}")
        print(f"Final verdict: {verdict}")

        if verdict != "GO":
            raise RuntimeError("Post-evaluation audit failed")

        return report
