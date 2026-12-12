from pathlib import Path
from functools import lru_cache

import joblib
import pandas as pd
import numpy as np


BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "trained_models"


@lru_cache(maxsize=1)
def load_artifacts():

    model = joblib.load(
        MODEL_DIR / "naive_bayes.pkl"
    )

    scaler = joblib.load(
        MODEL_DIR / "scaler.pkl"
    )

    feature_columns = joblib.load(
        MODEL_DIR / "feature_columns.pkl"
    )

    return model, scaler, feature_columns


def predict_transaction(transaction_data):

    model, scaler, feature_columns = load_artifacts()


    # Convert Input into DataFrame

    df = pd.DataFrame(
        [transaction_data],
        columns=feature_columns
    )


    # Validate Input

    df = df.apply(
        pd.to_numeric,
        errors="raise"
    )

    if not np.isfinite(df.to_numpy()).all():

        raise ValueError(
            "All transaction features must be valid numbers."
        )


    # Apply Saved Scaler

    scaled_data = scaler.transform(df)


    # Predict Transaction

    prediction = int(
        model.predict(scaled_data)[0]
    )


    # Calculate Estimated Probabilities

    probabilities = model.predict_proba(
        scaled_data
    )[0]

    probability_map = dict(
        zip(model.classes_, probabilities)
    )

    fraud_probability = float(
        probability_map[1]
    ) * 100

    genuine_probability = float(
        probability_map[0]
    ) * 100


    # Generate Result

    result = {

        "algorithm": "Gaussian Naive Bayes",

        "prediction": prediction,

        "result": (
            "Fraudulent"
            if prediction == 1
            else "Genuine"
        ),

        "fraud_probability": round(
            fraud_probability, 2
        ),

        "genuine_probability": round(
            genuine_probability, 2
        )

    }

    return result