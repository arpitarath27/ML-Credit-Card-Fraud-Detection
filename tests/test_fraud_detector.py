
import pytest
from src.fraud_detector import assess_transaction, FEATURE_COLUMNS


class DummyModel:
    def __init__(self, probability):
        self.probability = probability

    def predict_proba(self, data):
        return [[1 - self.probability, self.probability]]


def sample_transaction():
    return {feature: 0 for feature in FEATURE_COLUMNS}


def test_high_risk_transaction():
    result = assess_transaction(
        sample_transaction(),
        DummyModel(0.80)
    )

    assert result["Risk Level"] == "High"
    assert result["Prediction"] == "Fraudulent"


def test_medium_risk_transaction():
    result = assess_transaction(
        sample_transaction(),
        DummyModel(0.20)
    )

    assert result["Risk Level"] == "Medium"
    assert result["Prediction"] == "Legitimate"


def test_low_risk_transaction():
    result = assess_transaction(
        sample_transaction(),
        DummyModel(0.05)
    )

    assert result["Risk Level"] == "Low"
    assert result["Prediction"] == "Legitimate"


def test_missing_features():
    transaction = {"Time": 0}

    with pytest.raises(ValueError):
        assess_transaction(
            transaction,
            DummyModel(0.20)
        )
