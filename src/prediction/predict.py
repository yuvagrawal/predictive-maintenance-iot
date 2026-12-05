
import joblib
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "random_forest_bundle.joblib"


def load_model():
    bundle = joblib.load(MODEL_PATH)

    model = bundle["pipeline"]
    threshold = bundle["threshold"]

    return model, threshold


def predict_machine(sensor_reading, model, threshold):

    input_df = pd.DataFrame([sensor_reading])

    failure_probability = model.predict_proba(input_df)[0][1]

    prediction = int(failure_probability >= threshold)

    return {
        "failure_probability": round(float(failure_probability), 4),
        "threshold": round(float(threshold), 4),
        "prediction": prediction,
        "status": (
            "MAINTENANCE REQUIRED"
            if prediction == 1
            else "NORMAL"
        )
    }


if __name__ == "__main__":

    model, threshold = load_model()

    sample_reading = {
        "Type": "M",
        "Air temperature [K]": 300.0,
        "Process temperature [K]": 310.0,
        "Rotational speed [rpm]": 1500,
        "Torque [Nm]": 40.0,
        "Tool wear [min]": 100
    }

    result = predict_machine(sample_reading, model, threshold)

    print("\nMachine Prediction")
    print("------------------")

    for key, value in result.items():
        print(f"{key}: {value}")
