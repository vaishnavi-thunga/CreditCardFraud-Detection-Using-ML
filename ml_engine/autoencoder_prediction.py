from pathlib import Path
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "trained_models"


@lru_cache(maxsize=1)
def load_autoencoder_artifacts():

    model = joblib.load(

        MODEL_DIR / "autoencoder.pkl"

    )

    scaler = joblib.load(

        MODEL_DIR / "autoencoder_scaler.pkl"

    )

    threshold = joblib.load(

        MODEL_DIR / "autoencoder_threshold.pkl"

    )

    feature_columns = joblib.load(

        MODEL_DIR / "feature_columns.pkl"

    )

    return model, scaler, threshold, feature_columns


def predict_autoencoder(transaction_data):

    model, scaler, threshold, feature_columns = (
        load_autoencoder_artifacts()
    )

    df = pd.DataFrame(

        [transaction_data],

        columns=feature_columns

    )

    df = df.apply(

        pd.to_numeric,

        errors="raise"

    )

    values = df.to_numpy(dtype=float)

    if not np.isfinite(values).all():

        raise ValueError(

            "All transaction features must be valid numbers."

        )

    # Normalize transaction features

    scaled_data = scaler.transform(values)

    # Reconstruct transaction

    reconstructed = model.predict(
        scaled_data
    )

    # Calculate reconstruction error

    error = float(

        np.mean(

            (scaled_data - reconstructed) ** 2

        )

    )

    # Make prediction

    prediction = int(error > threshold)

    return {

        "algorithm": "Autoencoder",

        "prediction": prediction,

        "result": (

            "Fraudulent"

            if prediction == 1

            else "Genuine"

        ),

        "amount": float(
            transaction_data["Amount"]
        ),

        "reconstruction_error": round(
            error, 6
        ),

        "threshold": round(
            float(threshold), 6
        )

    }


if __name__ == "__main__":

    dataset_path = (

        BASE_DIR / "datasets" / "creditcard.csv"

    )

    df = pd.read_csv(dataset_path)

    genuine_transaction = (

        df[df["Class"] == 0]

        .iloc[0]

        .drop("Class")

        .to_dict()

    )

    fraud_transaction = (

        df[df["Class"] == 1]

        .iloc[0]

        .drop("Class")

        .to_dict()

    )

    print("\nGenuine Transaction Example:")

    print(

        predict_autoencoder(
            genuine_transaction
        )

    )

    print("\nFraudulent Transaction Example:")

    print(

        predict_autoencoder(
            fraud_transaction
        )

    )