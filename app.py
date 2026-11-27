
import argparse
from pathlib import Path

import pandas as pd

from src.fraud_detector import (
    assess_transaction,
    load_model,
    FEATURE_COLUMNS
)


def main():
    parser = argparse.ArgumentParser(
        description="Credit Card Fraud Risk Assessment"
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Path to the CSV file containing transaction features"
    )

    parser.add_argument(
        "--output",
        default="results/predictions.csv",
        help="Path where risk assessment results will be saved"
    )

    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input file not found: {input_path}"
        )

    transactions = pd.read_csv(input_path)

    missing_features = [
        feature for feature in FEATURE_COLUMNS
        if feature not in transactions.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    if transactions[FEATURE_COLUMNS].isnull().any().any():
        raise ValueError(
            "Input contains missing feature values."
        )

    model = load_model()

    results = []

    for _, transaction in transactions.iterrows():
        assessment = assess_transaction(
            transaction[FEATURE_COLUMNS].to_dict(),
            model=model
        )
        results.append(assessment)

    output_data = transactions.copy()
    assessment_data = pd.DataFrame(results)

    output_data = pd.concat(
        [output_data, assessment_data],
        axis=1
    )

    # Save results
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output_data.to_csv(output_path, index=False)

    print("\nTransaction Risk Assessment Completed!")
    print("--------------------------------------")
    print(f"Transactions analysed: {len(output_data)}")
    print(f"Results saved to: {output_path}")

    print("\nRisk Level Summary:")
    print(output_data["Risk Level"].value_counts())


if __name__ == "__main__":
    main()
