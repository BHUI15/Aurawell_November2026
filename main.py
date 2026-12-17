from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.data_cleaner import TelemetryCleaner
from src.feature_engineer import FeatureEngineer


def load_data(file_path: str):
    """Loads and splits the dataset into features and target variable..."""
    try:
        df = pd.read_csv(file_path)
        X = df.drop(columns=["mood_score"])
        y = df["mood_score"]
        return X, y
    except FileNotFoundError:
        print(
            f"Error: CSV not found at {file_path}. Ensure data generation script has run."
        )
        raise


def build_pipeline():
    """Constructs the complete machine learning pipeline."""

    # Think of ColumnTransformer as an event/parking marshall. It looks at incoming columns
    # and sends them to different processing steps in *parallel*.
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric_columns",
                SimpleImputer(
                    strategy="median"
                ),  # Fills missing numbers with the median
                make_column_selector(
                    dtype_include=np.number
                ),  # Routes only numeric columns here
            ),
            (
                "categorical_columns",
                # We can nest a Pipeline inside a ColumnTransformer if a specific
                # column needs multiple sequential steps!
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "ohe",
                            OneHotEncoder(
                                drop="first",
                                handle_unknown="ignore",
                                sparse_output=False,
                            ),
                        ),
                    ]
                ),
                make_column_selector(
                    dtype_include=object
                ),  # Routes only text/categorical columns here
            ),
        ],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )

    # A Pipeline executes steps sequentially (one after the other).
    # The output of the 'cleaner' feeds directly into the 'engineer', and so on.
    pipeline = Pipeline(
        steps=[
            ("cleaner", TelemetryCleaner()),
            ("engineer", FeatureEngineer()),
            ("preprocessor", preprocessor),
            ("regressor", RandomForestRegressor(random_state=42)),
        ]
    )

    # Scikit-Learn historically output NumPy arrays which strip away column names.
    # This forces it to keep everything as a DataFrame so we don't lose track of our features!
    pipeline.set_output(transform="pandas")
    return pipeline


def evaluate_model(model, X_test, y_test):
    """Calcuates R2 and MAE for a given model and X and y data."""

    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)

    print(f"Pipeline R2 Score: {r2:.4f}")
    print(f"Pipeline MAE: {mae:.4f}")

    # Even though autologging is on, we can explicitly log our own custom metrics.
    # We log these as "test_*" so we can easily search for them later when promoting the model!
    mlflow.log_metrics({"test_r2": r2, "test_mae": mae})


def log_feature_importance(model):
    """Calculates, prints, and returns the top 3 feature importances."""
    # model[:-1] grabs everything in the pipeline EXCEPT the final regressor
    # to figure out exactly what the column names were right before training.
    feature_names = model[:-1].get_feature_names_out()
    importances = model.named_steps["regressor"].feature_importances_

    importance_df = pd.DataFrame(
        {"feature": feature_names, "importance": importances}
    ).sort_values(by="importance", ascending=False)

    print("\nTop 3 Feature Importances:")
    print(importance_df.head(3).to_string(index=False))

    # log_table is a great way to save a DataFrame directly into the MLflow UI
    # so non-technical stakeholders can view it without needing to download files.
    mlflow.log_table(data=importance_df, artifact_file="feature_importance_table.json")


def train_model(data_path: str) -> None:
    # --- MLFlow Setup ---
    # Pin tracking to this repository's database instead of inheriting a stale
    # MLflow URI from the VS Code/Python environment.
    mlflow_db = Path(__file__).resolve().parent / "mlflow.db"
    mlflow.set_tracking_uri(f"sqlite:///{mlflow_db.as_posix()}")

    # Group all related runs under a single experiment folder in the UI.
    mlflow.set_experiment("AuraWell_Mood_Prediction")

    # Autologging is "magic". It automatically tracks the model type, hyperparameter
    # settings, and training metrics without us writing a dozen print statements!
    mlflow.sklearn.autolog(log_input_examples=True, log_models=False)
    # Disable autologging's model artifact so the model can be logged explicitly
    # with the project's custom `src` package included in the artifact.
    mlflow.sklearn.autolog(log_models=False)

    # 1. Load Data
    X, y = load_data(data_path)

    # 2. Split Data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # 3. Build and Tune Pipeline
    pipeline = build_pipeline()

    # The double underscore (__) is special Scikit-Learn syntax.
    # It means: "Go inside the step named 'engineer', and change its 'drop_sleep_hours' parameter".
    param_grid = {
        "engineer__drop_sleep_hours": [True, False],
        "regressor__n_estimators": [10, 50, 100, 200],
        "regressor__max_depth": [2, 5, 10, 20, None],
        "regressor__min_samples_leaf": [1, 4, 8],
    }

    # The 'with' statement creates a Context Manager. It tells MLflow, "Start
    # tracking right now, and when this indented block of code finishes, stop
    # tracking and bundle everything up into a single Run."
    with mlflow.start_run(run_name="RandomForest_Optimization"):
        print("Training robust OO pipeline with MLFlow Tracking...")

        # GridSearchCV trains dozens of models automatically using every combination
        # of the parameters we defined above to find the best fit.
        grid_search = GridSearchCV(pipeline, param_grid, cv=3, scoring="r2", n_jobs=-1)
        grid_search.fit(X_train, y_train)

        best_model = grid_search.best_estimator_
        print(f"\nBest Parameters Found: {grid_search.best_params_}")

        mlflow.sklearn.log_model(
            best_model,
            "model",
            code_paths=["src"],
            input_example=X_test.iloc[:5],
        )

        # 5. Evaluate on Holdout Data
        evaluate_model(best_model, X_test, y_test)

        # 6. Log Custom Artifacts
        log_feature_importance(best_model)

        project_root = Path(__file__).resolve().parent
        mlflow.sklearn.log_model(
            best_model,
            artifact_path="model",
            code_paths=[str(project_root / "src")],
            input_example=X_train.iloc[:5],
            serialization_format="cloudpickle",
        )


if __name__ == "__main__":
    train_model("data/smart_watch_telemetry.csv")

