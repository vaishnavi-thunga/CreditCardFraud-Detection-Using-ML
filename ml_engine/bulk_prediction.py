import numpy as np
import pandas as pd

from ml_engine.prediction import load_artifacts

from ml_engine.autoencoder_prediction import (
    load_autoencoder_artifacts
)

from ml_engine.hmm_prediction import (
    load_hmm_artifacts
)


FEATURE_COLUMNS = (
    ["Time"]
    + [f"V{i}" for i in range(1, 29)]
    + ["Amount"]
)

HMM_COLUMNS = [
    "Customer_ID",
    "Transaction_ID",
    "Amount"
]

ALGORITHMS = {
    "naive_bayes": "Gaussian Naive Bayes",
    "autoencoder": "Autoencoder",
    "hmm": "Hidden Markov Model"
}


# Identify dataset type

def detect_dataset_type(df):

    if all(col in df.columns for col in FEATURE_COLUMNS):

        return "standard"

    if all(col in df.columns for col in HMM_COLUMNS):

        return "sequential"

    raise ValueError(
        "Unsupported dataset columns."
    )


# Identify compatible models

def compatible_algorithms(dataset_type):

    if dataset_type == "standard":

        return ["naive_bayes", "autoencoder"]

    if dataset_type == "sequential":

        return ["hmm"]

    return []


# Validate uploaded dataset

def validate_dataset(df):

    if df.empty:

        raise ValueError("The dataset is empty.")

    dataset_type = detect_dataset_type(df)

    if dataset_type == "standard":

        columns = FEATURE_COLUMNS.copy()

    else:

        columns = HMM_COLUMNS.copy()

    if "Class" in df.columns:

        columns.append("Class")

    df = df[columns].copy()

    numeric_columns = [
        col for col in columns
        if col != "Customer_ID"
    ]

    for col in numeric_columns:

        df[col] = pd.to_numeric(
            df[col],
            errors="raise"
        )

    if not np.isfinite(
        df[numeric_columns].to_numpy(dtype=float)
    ).all():

        raise ValueError(
            "Dataset contains missing or infinite values."
        )

    if (df["Amount"] < 0).any():

        raise ValueError(
            "Transaction amounts cannot be negative."
        )

    if "Time" in df.columns:

        if (df["Time"] < 0).any():

            raise ValueError(
                "Transaction time cannot be negative."
            )

    if "Class" in df.columns:

        if not df["Class"].isin([0, 1]).all():

            raise ValueError(
                "Class must contain only 0 and 1."
            )

        df["Class"] = df["Class"].astype(int)

    if dataset_type == "sequential":

        if df["Customer_ID"].isna().any():

            raise ValueError(
                "Customer IDs cannot be missing."
            )

        df["Customer_ID"] = (
            df["Customer_ID"].astype(str).str.strip()
        )

        if (df["Customer_ID"] == "").any():

            raise ValueError(
                "Customer IDs cannot be empty."
            )

        if df.duplicated(
            ["Customer_ID", "Transaction_ID"]
        ).any():

            raise ValueError(
                "Duplicate customer transaction IDs found."
            )

    return df, dataset_type


# Gaussian Naive Bayes bulk prediction

def bulk_naive_bayes(df):

    model, scaler, features = load_artifacts()

    X = df[features]

    scaled_data = scaler.transform(X)

    predictions = model.predict(scaled_data)

    probabilities = model.predict_proba(
        scaled_data
    )

    fraud_index = list(model.classes_).index(1)

    return pd.DataFrame({

        "Prediction": predictions.astype(int),

        "Fraud_Probability": (
            probabilities[:, fraud_index] * 100
        ).round(4)

    }, index=df.index)


# Autoencoder bulk prediction

def bulk_autoencoder(df):

    model, scaler, threshold, features = (
        load_autoencoder_artifacts()
    )

    X = df[features].to_numpy(dtype=float)

    scaled_data = scaler.transform(X)

    reconstructed = model.predict(scaled_data)

    errors = np.mean(

        (scaled_data - reconstructed) ** 2,

        axis=1

    )

    predictions = (
        errors > threshold
    ).astype(int)

    return pd.DataFrame({

        "Prediction": predictions,

        "Reconstruction_Error": errors.round(6),

        "Threshold": threshold

    }, index=df.index)


# Hidden Markov Model bulk prediction

def bulk_hmm(df):

    model, scaler, threshold = load_hmm_artifacts()

    result = pd.DataFrame(index=df.index)

    result["Prediction"] = pd.Series(
        pd.NA,
        index=df.index,
        dtype="Int64"
    )

    result["Anomaly_Score"] = np.nan

    result["Threshold"] = threshold

    for _, group in df.groupby("Customer_ID"):

        group = group.sort_values(
            "Transaction_ID"
        )

        amounts = group["Amount"].to_numpy(
            dtype=float
        )

        if len(amounts) < 5:

            continue

        windows = np.lib.stride_tricks.sliding_window_view(
            amounts,
            window_shape=5
        )

        values = np.log1p(
            windows
        ).reshape(-1, 1)

        scaled = scaler.transform(values)

        scaled = scaled.reshape(
            len(windows), 5, 1
        )

        scores = model.score_windows(scaled)

        predictions = (
            scores > threshold
        ).astype(int)

        indexes = group.index[4:]

        result.loc[indexes, "Prediction"] = (
            predictions
        )

        result.loc[indexes, "Anomaly_Score"] = (
            scores.round(6)
        )

    return result


# Generate prediction statistics

def generate_summary(result):

    total = len(result)

    genuine = int(
        (result["Prediction"] == 0).sum()
    )

    fraud = int(
        (result["Prediction"] == 1).sum()
    )

    analysed = genuine + fraud

    skipped = total - analysed

    fraud_rate = (

        round(fraud / analysed * 100, 4)

        if analysed > 0

        else 0

    )

    return {

        "total": total,

        "analysed": analysed,

        "genuine": genuine,

        "fraud": fraud,

        "skipped": skipped,

        "fraud_rate": fraud_rate

    }


# Main bulk prediction function

def run_bulk_prediction(df, algorithm):

    df, dataset_type = validate_dataset(df)

    df = df.reset_index(drop=True)

    allowed = compatible_algorithms(dataset_type)

    if algorithm not in allowed:

        raise ValueError(
            "Selected algorithm is incompatible "
            "with this dataset."
        )

    if algorithm == "naive_bayes":

        result = bulk_naive_bayes(df)

    elif algorithm == "autoencoder":

        result = bulk_autoencoder(df)

    elif algorithm == "hmm":

        result = bulk_hmm(df)

    else:

        raise ValueError("Invalid algorithm.")

    output = pd.concat(

        [df, result],

        axis=1

    )

    output["Detection_Result"] = (

        output["Prediction"]

        .map({

            0: "Genuine",

            1: "Suspicious"

        })

        .fillna("Insufficient History")

    )

    summary = generate_summary(output)

    return output, summary