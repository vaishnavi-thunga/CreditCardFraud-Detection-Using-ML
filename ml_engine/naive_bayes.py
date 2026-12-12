from pathlib import Path
import json

import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.naive_bayes import GaussianNB

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    average_precision_score,
    roc_curve
)


# Define Paths

BASE_DIR = Path(__file__).resolve().parent

MODEL_DIR = BASE_DIR / "trained_models"

RESULTS_DIR = BASE_DIR / "results"

MODEL_DIR.mkdir(exist_ok=True)

RESULTS_DIR.mkdir(exist_ok=True)


def train_naive_bayes():

    print("\n========== NAIVE BAYES TRAINING ==========")


    # 1. Load Preprocessed Dataset

    with np.load(
        MODEL_DIR / "preprocessed_data.npz"
    ) as data:

        X_train = data["X_train"]

        X_test = data["X_test"]

        y_train = data["y_train"]

        y_test = data["y_test"]


    print("\nTraining Data:", X_train.shape)

    print("Testing Data:", X_test.shape)


    # 2. Create Gaussian Naive Bayes Model

    model = GaussianNB()


    # 3. Train Model

    print("\nTraining Gaussian Naive Bayes...")

    model.fit(X_train, y_train)

    print("Model Training Completed!")


    # 4. Predict Testing Data

    y_pred = model.predict(X_test)

    fraud_index = list(model.classes_).index(1)

    y_probability = model.predict_proba(
        X_test
    )[:, fraud_index]


    # 5. Calculate Evaluation Metrics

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
        y_test, y_probability
    )

    average_precision = average_precision_score(
        y_test, y_probability
    )


    # 6. Confusion Matrix

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()


    # 7. Display Results

    print("\n========== MODEL PERFORMANCE ==========")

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


    # 8. Save Trained Model

    joblib.dump(
        model,
        MODEL_DIR / "naive_bayes.pkl"
    )


    # 9. Save Performance Metrics

    metrics = {

        "algorithm": "Gaussian Naive Bayes",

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

        "true_positive": int(tp)

    }


    with open(
        RESULTS_DIR / "naive_bayes_metrics.json",
        "w"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )


    # 10. Generate Confusion Matrix Graph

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

    plt.title("Naive Bayes Confusion Matrix")

    plt.xlabel("Predicted Class")

    plt.ylabel("Actual Class")

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "naive_bayes_confusion_matrix.png"
    )

    plt.close()


    # 11. Generate Performance Graph

    metric_names = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score"
    ]

    metric_values = [
        accuracy * 100,
        precision * 100,
        recall * 100,
        f1 * 100
    ]

    plt.figure(figsize=(9, 5))

    bars = plt.bar(
        metric_names,
        metric_values
    )

    plt.bar_label(
        bars,
        fmt="%.2f%%"
    )

    plt.ylim(0, 110)

    plt.ylabel("Percentage")

    plt.title("Naive Bayes Performance")

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "naive_bayes_performance.png"
    )

    plt.close()


    # 12. Generate ROC Curve

    fpr, tpr, thresholds = roc_curve(
        y_test,
        y_probability
    )

    plt.figure(figsize=(7, 5))

    plt.plot(

        fpr,

        tpr,

        label=f"Naive Bayes AUC = {roc_auc:.4f}"

    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--"
    )

    plt.xlabel("False Positive Rate")

    plt.ylabel("True Positive Rate")

    plt.title("Naive Bayes ROC Curve")

    plt.legend()

    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "naive_bayes_roc_curve.png"
    )

    plt.close()


    print("\nModel Saved Successfully!")

    print("Model Path:", MODEL_DIR)

    print("Results Path:", RESULTS_DIR)

    return metrics


if __name__ == "__main__":

    train_naive_bayes()