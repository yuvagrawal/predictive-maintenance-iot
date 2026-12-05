
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


def evaluate_model(model, X_test, y_test, model_name, threshold=None):

    if threshold is None:
        # Use the model's default threshold (usually 0.5)
        y_pred = model.predict(X_test)
    else:
        # Generate failure probabilities
        y_prob = model.predict_proba(X_test)[:, 1]

        # Apply our selected threshold
        y_pred = (y_prob >= threshold).astype(int)

    print(f"\n{'=' * 50}")
    print(f"Evaluation: {model_name}")
    print(f"{'=' * 50}")

    if threshold is not None:
        print("Decision Threshold:", round(threshold, 4))

    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Precision:", precision_score(y_test, y_pred, zero_division=0))
    print("Recall:", recall_score(y_test, y_pred, zero_division=0))
    print("F1 Score:", f1_score(y_test, y_pred, zero_division=0))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))
