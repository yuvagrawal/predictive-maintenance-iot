
import joblib
import numpy as np

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_recall_curve

from src.preprocessing.data_preprocessing import (
    load_data,
    prepare_features,
    split_data
)

from src.training.evaluate_model import evaluate_model


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

TARGET_RECALL = 0.80


def create_preprocessor(X):

    categorical_features = X.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    numerical_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features
            ),
            (
                "numerical",
                "passthrough",
                numerical_features
            )
        ]
    )


def create_random_forest():

    return RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )


def train_logistic_regression(X_train, y_train, X_test, y_test):

    pipeline = Pipeline(
        steps=[
            ("preprocessor", create_preprocessor(X_train)),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42
                )
            )
        ]
    )

    print("\nTraining Logistic Regression...")
    pipeline.fit(X_train, y_train)

    joblib.dump(
        pipeline,
        MODEL_DIR / "logistic_regression.joblib"
    )

    evaluate_model(
        pipeline,
        X_test,
        y_test,
        "logistic_regression"
    )


def train_random_forest_with_threshold(
    X_train, y_train, X_test, y_test
):

    # 1. Split training data into fit and validation sets
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.2,
        random_state=42,
        stratify=y_train
    )

    # 2. Train a temporary model on the fit subset
    validation_pipeline = Pipeline(
        steps=[
            ("preprocessor", create_preprocessor(X_fit)),
            ("classifier", create_random_forest())
        ]
    )

    print("\nTraining Random Forest for threshold selection...")
    validation_pipeline.fit(X_fit, y_fit)

    # 3. Get failure probabilities on validation data
    val_probs = validation_pipeline.predict_proba(X_val)[:, 1]

    # 4. Calculate precision and recall at different thresholds
    precision, recall, thresholds = precision_recall_curve(
        y_val,
        val_probs
    )

    # Find thresholds achieving our target recall
    eligible = np.where(recall[:-1] >= TARGET_RECALL)[0]

    if len(eligible) > 0:

        # Among eligible thresholds, choose the one with
        # the highest precision
        best_idx = eligible[
            np.argmax(precision[eligible])
        ]

        threshold = thresholds[best_idx]

    else:

        # If 80% recall is not achievable, choose the
        # threshold giving maximum validation recall
        best_idx = np.argmax(recall[:-1])
        threshold = thresholds[best_idx]

        print(
            "\nTarget recall could not be achieved "
            "on validation data."
        )

    print("\nThreshold Selection Results")
    print("---------------------------")
    print("Selected Threshold:", round(threshold, 4))
    print("Validation Precision:", round(precision[best_idx], 4))
    print("Validation Recall:", round(recall[best_idx], 4))

    # 5. Train the final model on ALL training data
    final_pipeline = Pipeline(
        steps=[
            ("preprocessor", create_preprocessor(X_train)),
            ("classifier", create_random_forest())
        ]
    )

    print("\nRetraining Random Forest on complete training data...")
    final_pipeline.fit(X_train, y_train)

    # 6. Save both model and selected threshold
    model_bundle = {
        "pipeline": final_pipeline,
        "threshold": float(threshold)
    }

    model_path = MODEL_DIR / "random_forest_bundle.joblib"

    joblib.dump(model_bundle, model_path)

    print("\nFinal model saved at:", model_path)

    # 7. Evaluate on untouched test data
    evaluate_model(
        final_pipeline,
        X_test,
        y_test,
        "random_forest_tuned",
        threshold=threshold
    )


def main():

    df = load_data()

    X, y = prepare_features(df)

    X_train, X_test, y_train, y_test = split_data(X, y)

    train_logistic_regression(
        X_train, y_train, X_test, y_test
    )

    train_random_forest_with_threshold(
        X_train, y_train, X_test, y_test
    )


if __name__ == "__main__":
    main()
