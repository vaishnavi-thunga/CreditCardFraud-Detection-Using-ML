from pathlib import Path

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# Define Paths

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "datasets" / "creditcard.csv"

MODEL_DIR = BASE_DIR / "trained_models"

MODEL_DIR.mkdir(exist_ok=True)


# Expected Input Features

FEATURE_COLUMNS = (
    ["Time"] +
    [f"V{i}" for i in range(1, 29)] +
    ["Amount"]
)


def preprocess_data(dataset_path=DATASET_PATH):

    print("\n========== DATA PREPROCESSING ==========")

    # 1. Load Dataset

    df = pd.read_csv(dataset_path)

    print("\nOriginal Dataset Shape:", df.shape)


    # 2. Validate Required Columns

    required_columns = FEATURE_COLUMNS + ["Class"]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:

        raise ValueError(
            "Missing columns: " +
            ", ".join(missing_columns)
        )

    df = df[required_columns].copy()


    # 3. Convert Columns to Numeric Values

    df = df.apply(
        pd.to_numeric,
        errors="raise"
    )


    # 4. Handle Missing and Infinite Values

    df.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )

    missing_rows = df.isnull().any(axis=1).sum()

    print("\nRows with Missing Values:", missing_rows)

    df = df.dropna()


    # 5. Validate Target Column

    if not df["Class"].isin([0, 1]).all():

        raise ValueError(
            "Class must contain only 0 and 1."
        )


    # 6. Remove Duplicate Records

    duplicate_count = df.duplicated().sum()

    print("\nDuplicate Records:", duplicate_count)

    df = df.drop_duplicates()

    print("\nCleaned Dataset Shape:", df.shape)


    # 7. Separate Features and Target

    X = df[FEATURE_COLUMNS]

    y = df["Class"].astype(int)

    print("\nFeatures Shape:", X.shape)

    print("Target Shape:", y.shape)

    print("\nClass Distribution:")
    print(y.value_counts())


    # Ensure sufficient examples for splitting

    if y.nunique() != 2 or y.value_counts().min() < 5:

        raise ValueError(
            "The dataset must contain at least "
            "five examples of each class."
        )


    # 8. Split Training and Testing Data

    X_train, X_test, y_train, y_test = train_test_split(

        X,

        y,

        test_size=0.20,

        random_state=42,

        stratify=y

    )

    print("\nTraining Data Shape:", X_train.shape)

    print("Testing Data Shape:", X_test.shape)


    # 9. Feature Scaling

    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)

    X_test_scaled = scaler.transform(X_test)


    # 10. Save Scaler

    joblib.dump(

        scaler,

        MODEL_DIR / "scaler.pkl"

    )


    # 11. Save Feature Names

    joblib.dump(

        FEATURE_COLUMNS,

        MODEL_DIR / "feature_columns.pkl"

    )


    # 12. Save Preprocessed Data

    np.savez_compressed(

        MODEL_DIR / "preprocessed_data.npz",

        X_train=X_train_scaled,

        X_test=X_test_scaled,

        y_train=y_train.to_numpy(),

        y_test=y_test.to_numpy()

    )


    print("\nTraining Class Distribution:")

    print(y_train.value_counts())


    print("\nTesting Class Distribution:")

    print(y_test.value_counts())


    print("\nData Preprocessing Completed Successfully!")

    print("Files saved in:", MODEL_DIR)


    return (

        X_train_scaled,

        X_test_scaled,

        y_train,

        y_test

    )


if __name__ == "__main__":

    preprocess_data()