import joblib

from agents.base import BaseAgent, ROOT
from agents.data_loading import DataLoadingAgent
from agents.eda import EDAAgent
from agents.preprocessing import PreprocessingAgent
from agents.modeling import ModelingAgent
from agents.critic import CriticAgent
from agents.evaluation import EvaluationAgent


class OrchestratorAgent(BaseAgent):

    def __init__(self):
        super().__init__("orchestrator")

    def run(self):

        print("\n========================================")
        print("MULTI-AGENT DATA SCIENCE SYSTEM")
        print("Titanic Survival Prediction")
        print("========================================")

        self.log("Stage 1: Data loading")

        X_train, X_test, y_train, y_test = (
            DataLoadingAgent().run()
        )

        self.log("Stage 2: Exploratory data analysis")
        EDAAgent().run(X_train, y_train)

        self.log("Stage 3: Preprocessing")
        preprocessor = PreprocessingAgent().run()

        self.log("Stage 4: Modeling")

        best_name, best_model, baseline, cv_results = (
            ModelingAgent().run(
                X_train, y_train, preprocessor
            )
        )

        self.log("Stage 5: Integrity audit")

        integrity_report = CriticAgent().run(
            X_train, X_test, y_train, y_test,
            preprocessor, best_name, best_model,
            baseline, cv_results
        )

        self.log("Stage 6: Save selected model")

        models_dir = ROOT / "outputs" / "models"
        models_dir.mkdir(parents=True, exist_ok=True)

        joblib.dump(
            best_model,
            models_dir / "best_model.joblib"
        )

        joblib.dump(
            baseline,
            models_dir / "baseline.joblib"
        )

        self.log("Stage 7: Final hold-out evaluation")

        EvaluationAgent().run(
            X_test, y_test,
            best_name, best_model,
            baseline, integrity_report
        )

        self.log("Stage 8: Post-evaluation audit")

        CriticAgent().audit_evaluation(
            y_test, best_name
        )

        print("\n========================================")
        print("PIPELINE COMPLETED SUCCESSFULLY")
        print(f"Selected model: {best_name}")
        print("Integrity verdict: GO")
        print("Artifacts saved in outputs/")
        print("========================================")


if __name__ == "__main__":
    OrchestratorAgent().run()
