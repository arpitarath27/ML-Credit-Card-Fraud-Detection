
from pathlib import Path
import joblib
import pandas as pd

# Automatically locate the project root
PROJECT_PATH = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_PATH / "results" / "model" / "random_forest_model.pkl"
)

FEATURE_COLUMNS = [
    "Time",
    *[f"V{i}" for i in range(1, 29)],
    "Amount"
]


def load_model():
    """Load the trained fraud detection model."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_PATH}"
        )

    return joblib.load(MODEL_PATH)


def assess_transaction(transaction, model=None):
    """
    Assess a single transaction and return its fraud risk.

    transaction: Dictionary or pandas Series containing 30 features.
    model: Optional trained model.
    """

    if model is None:
        model = load_model()

    input_data = pd.DataFrame([transaction])

    missing_columns = [
        col for col in FEATURE_COLUMNS
        if col not in input_data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required features: {missing_columns}"
        )

    input_data = input_data[FEATURE_COLUMNS]

    fraud_probability = model.predict_proba(input_data)[0][1]
    risk_score = fraud_probability * 100

    if fraud_probability >= 0.30:
        risk_level = "High"
        prediction = "Fraudulent"
    elif fraud_probability >= 0.10:
        risk_level = "Medium"
        prediction = "Legitimate"
    else:
        risk_level = "Low"
        prediction = "Legitimate"

    return {
        "Risk Score": round(risk_score, 2),
        "Risk Level": risk_level,
        "Prediction": prediction
    }
