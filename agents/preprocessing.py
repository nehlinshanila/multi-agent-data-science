from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from agents.base import BaseAgent


class PreprocessingAgent(BaseAgent):

    def __init__(self):
        super().__init__("preprocessing")

    def run(self):

        numerical_features = self.metadata["numerical_features"]

        categorical_features = self.metadata["categorical_features"]

        numerical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy=self.metadata["numerical_imputation"])),
            ("scaler", StandardScaler())
        ])

        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(
                strategy=self.metadata["categorical_imputation"]
            )),
            ("encoder", OneHotEncoder(
                handle_unknown="ignore"
            ))
        ])

        preprocessor = ColumnTransformer([
            ("numerical", numerical_pipeline,
             numerical_features),
            ("categorical", categorical_pipeline,
             categorical_features)
        ], remainder="drop")

        self.log("Numerical and categorical pipelines created")
        self.log("Target and identifier columns excluded")
        self.log("Preprocessor returned without fitting")

        return preprocessor
