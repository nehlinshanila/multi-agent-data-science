import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)

from agents.base import BaseAgent, ROOT


class EvaluationAgent(BaseAgent):

    def __init__(self):
        super().__init__("evaluation")

    def run(self, X_test, y_test, best_name,
            best_model, baseline, integrity_report):

        if integrity_report.get("verdict") != "GO":
            raise RuntimeError("Evaluation blocked by critic")

        figures = ROOT / "outputs" / "figures"
        reports = ROOT / "outputs" / "reports"

        figures.mkdir(parents=True, exist_ok=True)
        reports.mkdir(parents=True, exist_ok=True)

        models = {
            "DummyClassifier": baseline,
            best_name: best_model
        }

        results = []

        predictions = pd.DataFrame({
            "actual": y_test
        })

        fig, ax = plt.subplots(figsize=(7, 6))

        for name, model in models.items():

            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:, 1]

            predictions[f"{name}_prediction"] = y_pred
            predictions[f"{name}_probability"] = y_prob

            results.append({
                "model": name,
                "accuracy": accuracy_score(y_test, y_pred),
                "precision": precision_score(
                    y_test, y_pred, zero_division=0
                ),
                "recall": recall_score(
                    y_test, y_pred, zero_division=0
                ),
                "f1": f1_score(
                    y_test, y_pred, zero_division=0
                ),
                "roc_auc": roc_auc_score(y_test, y_prob)
            })

            RocCurveDisplay.from_predictions(
                y_test, y_prob,
                name=name,
                ax=ax
            )

        ax.plot([0, 1], [0, 1], linestyle="--")
        ax.set_title("ROC Curve - Hold-out Data")
        fig.tight_layout()
        fig.savefig(figures / "roc_curve.png", dpi=150)
        plt.close(fig)

        ConfusionMatrixDisplay.from_predictions(
            y_test,
            predictions[f"{best_name}_prediction"],
            display_labels=["Not Survived", "Survived"],
            cmap="Blues"
        )

        plt.title(f"Confusion Matrix - {best_name}")
        plt.tight_layout()
        plt.savefig(
            figures / "confusion_matrix.png", dpi=150
        )
        plt.close()

        results_df = pd.DataFrame(results)

        results_df.to_csv(
            reports / "holdout_results.csv",
            index=False
        )

        predictions.to_csv(
            reports / "holdout_predictions.csv",
            index_label="row_index"
        )

        results_df.set_index("model").plot(
            kind="bar",
            figsize=(10, 6)
        )

        plt.title("Final Hold-out Model Comparison")
        plt.ylabel("Score")
        plt.ylim(0, 1)
        plt.xticks(rotation=0)
        plt.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(
            figures / "model_comparison.png", dpi=150
        )
        plt.close()

        print("\n=== FINAL HOLD-OUT RESULTS ===")
        print(results_df.round(4).to_string(index=False))

        self.log("Hold-out evaluation completed")
        self.log("No model retraining or tuning performed")
        self.log("Evaluation artifacts saved")

        return results_df
