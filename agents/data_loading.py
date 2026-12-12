import pandas as pd
from sklearn.model_selection import train_test_split
from agents.base import BaseAgent, ROOT


class DataLoadingAgent(BaseAgent):

    def __init__(self):
        super().__init__("data_loading")

    def run(self):
        df = pd.read_csv(ROOT / "data" / "titanic.csv")

        self.log(f"Dataset shape: {df.shape}")

        required = {
            "PassengerId", "Survived", "Pclass",
            "Sex", "Age", "SibSp", "Parch",
            "Fare", "Embarked"
        }

        if not required.issubset(df.columns):
            raise ValueError("Missing required columns")

        if df["PassengerId"].duplicated().any():
            raise ValueError("Duplicate passenger IDs detected")

        if set(df["Survived"].unique()) != {0, 1}:
            raise ValueError("Invalid target labels")

        X = df.drop(columns=[self.metadata["target"]])
        y = df[self.metadata["target"]]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=self.metadata["test_size"],
            random_state=self.metadata["random_seed"],
            stratify=y
        )

        if set(X_train.index) & set(X_test.index):
            raise ValueError("Train-test overlap detected")

        self.log(f"Training samples: {len(X_train)}")
        self.log(f"Hold-out samples: {len(X_test)}")
        self.log("Stratified split completed successfully")

        return X_train, X_test, y_train, y_test
