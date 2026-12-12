from pathlib import Path

import json
import joblib
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.neural_network import MLPRegressor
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

MODEL_DIR = BASE_DIR / "trained_models"

RESULTS_DIR = BASE_DIR / "results"

MODEL_DIR.mkdir(exist_ok=True)

RESULTS_DIR.mkdir(exist_ok=True)


# Calculate reconstruction error

def reconstruction_error(model, X):

    reconstructed = model.predict(X)

    errors = np.mean(
        (X - reconstructed) ** 2,
        axis=1
    )

    return errors


# Train Autoencoder

def train_autoencoder():

    print("\n========== AUTOENCODER TRAINING ==========")

    # Load existing preprocessed dataset

    with np.load(
        MODEL_DIR / "preprocessed_data.npz"
    ) as data:

        X_train = data["X_train"]

        X_test = data["X_test"]

        y_train = data["y_train"]

        y_test = data["y_test"]

    # Recover original feature values

    original_scaler = joblib.load(
        MODEL_DIR / "scaler.pkl"
    )

    X_train = original_scaler.inverse_transform(
        X_train
    )

    X_test = original_scaler.inverse_transform(
        X_test
    )

    # Separate training and validation data

    X_fit, X_validation, y_fit, y_validation = (
        train_test_split(

            X_train,

            y_train,

            test_size=0.20,

            random_state=42,

            stratify=y_train

        )
    )

    # Select genuine training transactions

    X_genuine = X_fit[y_fit == 0]

    print("\nGenuine Training Transactions:")

    print(len(X_genuine))

    print("\nValidation Transactions:")

    print(len(X_validation))

    print("\nTesting Transactions:")

    print(len(X_test))

    # Fit a separate scaler using genuine training data

    scaler = StandardScaler()

    X_genuine_scaled = scaler.fit_transform(
        X_genuine
    )

    X_validation_scaled = scaler.transform(
        X_validation
    )

    X_test_scaled = scaler.transform(
        X_test
    )

    # Create Autoencoder neural network

    model = MLPRegressor(

        hidden_layer_sizes=(16, 8, 16),

        activation="relu",

        solver="adam",

        learning_rate_init=0.001,

        batch_size=256,

        max_iter=50,

        random_state=42,

        early_stopping=True,

        validation_fraction=0.10,

        n_iter_no_change=5,

        verbose=True

    )

    print("\nTraining Autoencoder...")

    # Input and target are the same

    model.fit(

        X_genuine_scaled,

        X_genuine_scaled

    )

    print("\nAutoencoder Training Completed!")

    # Calculate validation reconstruction errors

    validation_errors = reconstruction_error(

        model,

        X_validation_scaled

    )

    genuine_validation_errors = validation_errors[
        y_validation == 0
    ]

    # Calculate anomaly threshold

    threshold = float(

        np.percentile(

            genuine_validation_errors,

            99

        )

    )

    print("\nReconstruction Error Threshold:")

    print(threshold)

    # Save trained model before evaluation

    joblib.dump(

        model,

        MODEL_DIR / "autoencoder.pkl"

    )

    joblib.dump(

        scaler,

        MODEL_DIR / "autoencoder_scaler.pkl"

    )

    joblib.dump(

        threshold,

        MODEL_DIR / "autoencoder_threshold.pkl"

    )

    print("\nAutoencoder Model Checkpoint Saved!")

    # Evaluate using test data

    test_errors = reconstruction_error(

        model,

        X_test_scaled

    )

    y_pred = (

        test_errors > threshold

    ).astype(int)

    # Performance metrics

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
        y_test, test_errors
    )

    average_precision = average_precision_score(
        y_test, test_errors
    )

    cm = confusion_matrix(

        y_test,

        y_pred,

        labels=[0, 1]

    )

    tn, fp, fn, tp = cm.ravel()

    print("\n========== AUTOENCODER PERFORMANCE ==========")

    print(f"Accuracy: {accuracy * 100:.2f}%")

    print(f"Precision: {precision * 100:.2f}%")

    print(f"Recall: {recall * 100:.2f}%")

    print(f"F1 Score: {f1 * 100:.2f}%")

    print(f"ROC AUC: {roc_auc:.4f}")

    print(f"Average Precision: {average_precision:.4f}")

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

    # Save evaluation metrics

    metrics = {

        "algorithm": "Autoencoder",

        "dataset": "Credit Card Fraud Dataset",

        "architecture": [30, 16, 8, 16, 30],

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

        "iterations": int(model.n_iter_)

    }

    with open(

        RESULTS_DIR / "autoencoder_metrics.json",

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

    plt.title("Autoencoder Confusion Matrix")

    plt.xlabel("Predicted Class")

    plt.ylabel("Actual Class")

    plt.tight_layout()

    plt.savefig(

        RESULTS_DIR /
        "autoencoder_confusion_matrix.png"

    )

    plt.close()

    # Training loss graph

    plt.figure(figsize=(8, 5))

    plt.plot(

        range(1, len(model.loss_curve_) + 1),

        model.loss_curve_,

        marker="o"

    )

    plt.title("Autoencoder Training Loss")

    plt.xlabel("Epoch")

    plt.ylabel("Loss")

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(

        RESULTS_DIR /
        "autoencoder_training_loss.png"

    )

    plt.close()

    # Reconstruction error distribution

    plt.figure(figsize=(9, 5))

    genuine_errors = test_errors[y_test == 0]

    fraud_errors = test_errors[y_test == 1]

    plt.hist(

        np.log1p(genuine_errors),

        bins=50,

        alpha=0.6,

        density=True,

        label="Genuine"

    )

    plt.hist(

        np.log1p(fraud_errors),

        bins=50,

        alpha=0.6,

        density=True,

        label="Fraudulent"

    )

    plt.axvline(

        np.log1p(threshold),

        linestyle="--",

        label="Threshold"

    )

    plt.title("Reconstruction Error Distribution")

    plt.xlabel("Log-transformed Reconstruction Error")

    plt.ylabel("Density")

    plt.legend()

    plt.tight_layout()

    plt.savefig(

        RESULTS_DIR /
        "autoencoder_reconstruction_error.png"

    )

    plt.close()

    # Performance comparison graph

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

    plt.ylabel("Percentage")

    plt.title("Autoencoder Performance")

    plt.tight_layout()

    plt.savefig(

        RESULTS_DIR /
        "autoencoder_performance.png"

    )

    plt.close()

    print("\nAutoencoder Model Saved Successfully!")

    print("Model Directory:", MODEL_DIR)

    print("Results Directory:", RESULTS_DIR)


if __name__ == "__main__":

    train_autoencoder()