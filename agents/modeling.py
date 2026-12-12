import pandas as pd

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import make_scorer, precision_score, recall_score, f1_score

from agents.base import BaseAgent, ROOT


class ModelingAgent(BaseAgent):

    def __init__(self):
        super().__init__("modeling")

    def run(self, X_train, y_train, preprocessor):

        seed = self.metadata["random_seed"]
        folds = self.metadata["cv_folds"]
        selection_metric = self.metadata["selection_metric"]

        models = {
            "DummyClassifier": DummyClassifier(
                strategy="most_frequent"
            ),
            "LogisticRegression": LogisticRegression(
                max_iter=1000,
                random_state=seed
            ),
            "RandomForest": RandomForestClassifier(
                n_estimators=100,
                random_state=seed
            )
        }

        cv = StratifiedKFold(
            n_splits=folds,
            shuffle=True,
            random_state=seed
        )

        available_scoring = {
            "accuracy": "accuracy",
            "precision": make_scorer(
                precision_score, zero_division=0
            ),
            "recall": make_scorer(
                recall_score, zero_division=0
            ),
            "f1": make_scorer(
                f1_score, zero_division=0
            ),
            "roc_auc": "roc_auc"
        }

        scoring = {
            metric: available_scoring[metric]
            for metric in self.metadata["metrics"]
        }

        results = []
        pipelines = {}

        for name, model in models.items():

            self.log(f"Training {name}")

            pipeline = Pipeline([
                ("preprocessing", clone(preprocessor)),
                ("model", model)
            ])

            scores = cross_validate(
                pipeline,
                X_train,
                y_train,
                cv=cv,
                scoring=scoring,
                error_score="raise"
            )

            row = {"model": name}

            for metric in scoring:
                row[metric] = scores[
                    f"test_{metric}"
                ].mean()

                row[f"{metric}_std"] = scores[
                    f"test_{metric}"
                ].std()

            results.append(row)
            pipelines[name] = pipeline

        results_df = pd.DataFrame(results)

        candidates = results_df[
            results_df["model"] != "DummyClassifier"
        ]

        best_name = candidates.loc[
            candidates[selection_metric].idxmax(),
            "model"
        ]

        best_model = pipelines[best_name]
        baseline = pipelines["DummyClassifier"]

        best_model.fit(X_train, y_train)
        baseline.fit(X_train, y_train)

        reports = ROOT / "outputs" / "reports"
        reports.mkdir(parents=True, exist_ok=True)

        results_df.to_csv(
            reports / "cross_validation_results.csv",
            index=False
        )

        print("\nCross-validation results:")
        print(results_df[
            ["model", *scoring.keys()]
        ].round(4).to_string(index=False))

        self.log(f"Selected model: {best_name}")
        self.log(f"Selection metric: {selection_metric}")
        self.log("Hold-out data was not used")

        return best_name, best_model, baseline, results_df
