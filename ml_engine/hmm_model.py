from pathlib import Path

import json
import joblib
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

from ml_engine.gaussian_hmm import GaussianHMM

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    average_precision_score
)


BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = (
    BASE_DIR / "datasets" / "hmm_transactions.csv"
)

MODEL_DIR = BASE_DIR / "trained_models"

RESULTS_DIR = BASE_DIR / "results"

MODEL_DIR.mkdir(exist_ok=True)

RESULTS_DIR.mkdir(exist_ok=True)

WINDOW_SIZE = 5


# Generate transaction windows

def get_windows(data):

    windows = []

    labels = []

    for _, group in data.groupby("Customer_ID"):

        group = group.sort_values(
            "Transaction_ID"
        )

        amounts = group["Amount"].to_numpy()

        classes = group["Class"].to_numpy()

        for i in range(
            WINDOW_SIZE - 1,
            len(group)
        ):

            start = i - WINDOW_SIZE + 1

            windows.append(
                amounts[start:i + 1]
            )

            labels.append(classes[i])

    return windows, np.array(labels)


# Calculate anomaly scores

def get_anomaly_scores(model, scaler, windows):

    scores = []

    for window in windows:

        values = np.log1p(
            np.array(window)
        ).reshape(-1, 1)

        scaled = scaler.transform(values)

        full_score = model.score(scaled)

        previous_score = model.score(
            scaled[:-1]
        )

        anomaly_score = -(
            full_score - previous_score
        )

        scores.append(anomaly_score)

    return np.array(scores)


# Train the model

def train_hmm():

    print("\n========== HMM TRAINING ==========")

    df = pd.read_csv(DATASET_PATH)

    customer_ids = df["Customer_ID"].unique()

    train_ids, remaining_ids = train_test_split(

        customer_ids,

        test_size=0.40,

        random_state=42

    )

    validation_ids, test_ids = train_test_split(

        remaining_ids,

        test_size=0.50,

        random_state=42

    )

    train_df = df[
        df["Customer_ID"].isin(train_ids)
    ]

    validation_df = df[
        df["Customer_ID"].isin(validation_ids)
    ]

    test_df = df[
        df["Customer_ID"].isin(test_ids)
    ]

    sequences = []

    # Extract genuine transaction sequences

    for _, group in train_df.groupby(
        "Customer_ID"
    ):

        group = group.sort_values(
            "Transaction_ID"
        )

        current_sequence = []

        for row in group.itertuples():

            if row.Class == 0:

                current_sequence.append(
                    row.Amount
                )

            else:

                if len(current_sequence) >= 2:

                    sequences.append(
                        current_sequence
                    )

                current_sequence = []

        if len(current_sequence) >= 2:

            sequences.append(
                current_sequence
            )

    lengths = [
        len(sequence)
        for sequence in sequences
    ]

    X_train = np.concatenate(
        sequences
    ).reshape(-1, 1)

    X_train = np.log1p(X_train)

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(
        X_train
    )

    print("\nTraining Customers:", len(train_ids))

    print(
        "Validation Customers:",
        len(validation_ids)
    )

    print("Testing Customers:", len(test_ids))

    print("\nTraining Custom Gaussian HMM...")

    model = GaussianHMM(

        n_components=3,

        covariance_type="diag",

        n_iter=50,

        random_state=42,

        tol=0.01

    )

    model.fit(
        X_train_scaled,
        lengths
    )

    print("\nModel Training Completed!")

    print("Converged:", model.converged_)

    print(
        "\nInitial State Probabilities:",
        model.startprob_
    )

    print(
        "\nTransition Matrix:",
        model.transmat_
    )

    print(
        "\nGaussian Means:",
        model.means_
    )

    print(
        "\nGaussian Variances:",
        model.covars_
    )

    # Validation data

    validation_windows, validation_labels = (
        get_windows(validation_df)
    )

    validation_scores = get_anomaly_scores(

        model,

        scaler,

        validation_windows

    )

    genuine_scores = validation_scores[
        validation_labels == 0
    ]

    threshold = float(
        np.percentile(genuine_scores, 99)
    )

    print("\nAnomaly Threshold:", threshold)

    # Test data

    test_windows, y_test = get_windows(
        test_df
    )

    anomaly_scores = get_anomaly_scores(

        model,

        scaler,

        test_windows

    )

    y_pred = (
        anomaly_scores > threshold
    ).astype(int)

    # Evaluation metrics

    accuracy = accuracy_score(
        y_test, y_pred
    )

    precision = precision_score(
        y_test, y_pred, zero_division=0
    )

    recall = recall_score(
        y_test, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )

    roc_auc = roc_auc_score(
        y_test, anomaly_scores
    )

    average_precision = average_precision_score(
        y_test, anomaly_scores
    )

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    print("\n========== HMM PERFORMANCE ==========")

    print(f"Accuracy: {accuracy * 100:.2f}%")

    print(f"Precision: {precision * 100:.2f}%")

    print(f"Recall: {recall * 100:.2f}%")

    print(f"F1 Score: {f1 * 100:.2f}%")

    print(f"ROC AUC: {roc_auc:.4f}")

    print(
        f"Average Precision: "
        f"{average_precision:.4f}"
    )

    print("\nConfusion Matrix:")

    print(cm)

    print("\nClassification Report:")

    print(
        classification_report(

            y_test,

            y_pred,

            labels=[0, 1],

            target_names=[
                "Genuine",
                "Fraudulent"
            ],

            zero_division=0

        )
    )

    # Save trained model

    joblib.dump(

        model,

        MODEL_DIR / "hmm_model.pkl"

    )

    joblib.dump(

        scaler,

        MODEL_DIR / "hmm_scaler.pkl"

    )

    joblib.dump(

        threshold,

        MODEL_DIR / "hmm_threshold.pkl"

    )

    # Save performance metrics

    metrics = {

        "algorithm": "Hidden Markov Model",

        "implementation": "Custom Gaussian HMM",

        "dataset": "Synthetic Sequential Dataset",

        "accuracy": float(accuracy),

        "precision": float(precision),

        "recall": float(recall),

        "f1_score": float(f1),

        "roc_auc": float(roc_auc),

        "average_precision": float(
            average_precision
        ),

        "true_negative": int(tn),

        "false_positive": int(fp),

        "false_negative": int(fn),

        "true_positive": int(tp),

        "threshold": threshold,

        "window_size": WINDOW_SIZE,

        "converged": model.converged_

    }

    with open(

        RESULTS_DIR / "hmm_metrics.json",

        "w"

    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    # Confusion matrix graph

    plt.figure(figsize=(7, 5))

    sns.heatmap(

        cm,

        annot=True,

        fmt="d",

        cmap="Blues",

        xticklabels=[
            "Genuine",
            "Fraudulent"
        ],

        yticklabels=[
            "Genuine",
            "Fraudulent"
        ]

    )

    plt.title("HMM Confusion Matrix")

    plt.xlabel("Predicted Class")

    plt.ylabel("Actual Class")

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "hmm_confusion_matrix.png"
    )

    plt.close()

    # Transition matrix graph

    plt.figure(figsize=(7, 5))

    sns.heatmap(

        model.transmat_,

        annot=True,

        fmt=".3f",

        cmap="Blues",

        xticklabels=[
            "State 0",
            "State 1",
            "State 2"
        ],

        yticklabels=[
            "State 0",
            "State 1",
            "State 2"
        ]

    )

    plt.title("HMM Transition Matrix")

    plt.xlabel("Next State")

    plt.ylabel("Current State")

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "hmm_transition_matrix.png"
    )

    plt.close()

    # Performance graph

    plt.figure(figsize=(8, 5))

    bars = plt.bar(

        [
            "Accuracy",
            "Precision",
            "Recall",
            "F1 Score"
        ],

        [
            accuracy * 100,
            precision * 100,
            recall * 100,
            f1 * 100
        ]

    )

    plt.bar_label(
        bars,
        fmt="%.2f%%"
    )

    plt.ylim(0, 110)

    plt.title("HMM Model Performance")

    plt.ylabel("Percentage")

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "hmm_performance.png"
    )

    plt.close()

    # Training convergence graph

    plt.figure(figsize=(8, 5))

    plt.plot(

        range(1, len(model.history_) + 1),

        model.history_,

        marker="o"

    )

    plt.title("HMM Training Convergence")

    plt.xlabel("Iteration")

    plt.ylabel("Log-Likelihood")

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "hmm_training_history.png"
    )

    plt.close()

    print("\nHMM Model Saved Successfully!")

    print("Model Path:", MODEL_DIR)

    print("Results Path:", RESULTS_DIR)


if __name__ == "__main__":

    train_hmm()