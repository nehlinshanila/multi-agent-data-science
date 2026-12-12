import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
from agents.base import BaseAgent, ROOT


class EDAAgent(BaseAgent):

    def __init__(self):
        super().__init__("eda")

    def run(self, X_train, y_train):
        df = X_train.copy()
        df["Survived"] = y_train

        figures = ROOT / "outputs" / "figures"
        reports = ROOT / "outputs" / "reports"

        figures.mkdir(parents=True, exist_ok=True)
        reports.mkdir(parents=True, exist_ok=True)

        sns.set_theme(style="whitegrid")

        # Missing values
        missing = df.isnull().sum().sort_values(
            ascending=False
        )

        missing.to_csv(reports / "missing_values.csv")

        plt.figure(figsize=(10, 5))
        missing.plot(kind="bar")
        plt.title("Missing Values - Training Data")
        plt.ylabel("Missing Count")
        plt.tight_layout()
        plt.savefig(figures / "missing_values.png", dpi=150)
        plt.close()

        # Target distribution
        plt.figure(figsize=(6, 5))
        sns.countplot(data=df, x="Survived")
        plt.title("Survival Class Distribution")
        plt.tight_layout()
        plt.savefig(figures / "class_distribution.png", dpi=150)
        plt.close()

        # Survival by passenger class and sex
        plt.figure(figsize=(8, 5))
        sns.barplot(
            data=df,
            x="Pclass",
            y="Survived",
            hue="Sex"
        )
        plt.title("Survival Rate by Class and Sex")
        plt.tight_layout()
        plt.savefig(figures / "survival_patterns.png", dpi=150)
        plt.close()

        # Correlation matrix
        numeric = df.select_dtypes(include="number")
        numeric = numeric.drop(
            columns=["PassengerId"], errors="ignore"
        )

        plt.figure(figsize=(9, 7))
        sns.heatmap(
            numeric.corr(),
            annot=True,
            cmap="coolwarm",
            fmt=".2f"
        )
        plt.title("Training Data Correlation Matrix")
        plt.tight_layout()
        plt.savefig(figures / "correlation_matrix.png", dpi=150)
        plt.close()

        df.describe(include="all").to_csv(
            reports / "training_summary.csv"
        )

        y_train.value_counts().to_csv(
            reports / "class_distribution.csv"
        )

        self.log("Training-only EDA completed")
        self.log("Four visualizations saved")

        return missing
