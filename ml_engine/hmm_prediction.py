from pathlib import Path
from functools import lru_cache

import joblib
import numpy as np


BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "trained_models"


@lru_cache(maxsize=1)
def load_hmm_artifacts():

    model = joblib.load(
        MODEL_DIR / "hmm_model.pkl"
    )

    scaler = joblib.load(
        MODEL_DIR / "hmm_scaler.pkl"
    )

    threshold = joblib.load(
        MODEL_DIR / "hmm_threshold.pkl"
    )

    return model, scaler, threshold


def predict_hmm(amounts):

    model, scaler, threshold = (
        load_hmm_artifacts()
    )

    amounts = np.asarray(
        amounts,
        dtype=float
    )

    if amounts.shape != (5,):

        raise ValueError(
            "Exactly five transaction amounts are required."
        )

    if not np.isfinite(amounts).all():

        raise ValueError(
            "Enter valid numerical amounts."
        )

    if (amounts < 0).any():

        raise ValueError(
            "Amounts cannot be negative."
        )

    values = np.log1p(
        amounts
    ).reshape(-1, 1)

    scaled = scaler.transform(
        values
    )

    full_score = model.score(
        scaled
    )

    previous_score = model.score(
        scaled[:-1]
    )

    anomaly_score = -(
        full_score - previous_score
    )

    prediction = int(
        anomaly_score > threshold
    )

    return {

        "algorithm": "Hidden Markov Model",

        "prediction": prediction,

        "result": (

            "Suspicious"

            if prediction == 1

            else "Normal"

        ),

        "amount": float(amounts[-1]),

        "anomaly_score": round(
            float(anomaly_score), 4
        ),

        "threshold": round(
            float(threshold), 4
        )

    }


if __name__ == "__main__":

    normal_transactions = [

        250, 300, 280, 350, 320

    ]

    suspicious_transactions = [

        250, 300, 280, 350, 75000

    ]

    print("\nNormal Transaction Example:")

    print(
        predict_hmm(normal_transactions)
    )

    print("\nSuspicious Transaction Example:")

    print(
        predict_hmm(suspicious_transactions)
    )