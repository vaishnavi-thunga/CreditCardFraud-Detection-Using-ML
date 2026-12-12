from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# Dataset and result paths

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "datasets" / "creditcard.csv"

RESULTS_DIR = BASE_DIR / "results"

RESULTS_DIR.mkdir(exist_ok=True)


# Load Dataset

df = pd.read_csv(DATASET_PATH)

print("\n========== DATASET ANALYSIS ==========")


# Display first five rows

print("\nFirst Five Rows:")
print(df.head())


# Dataset shape

print("\nDataset Shape:")
print(df.shape)


# Column names

print("\nDataset Columns:")
print(df.columns.tolist())


# Dataset information

print("\nDataset Information:")
df.info()


# Statistical information

print("\nStatistical Summary:")
print(df.describe())


# Missing values

print("\nMissing Values:")
print(df.isnull().sum())


# Duplicate records

print("\nDuplicate Records:")
print(df.duplicated().sum())


# Transaction distribution

print("\nTransaction Distribution:")
print(df["Class"].value_counts())


# Percentage distribution

print("\nTransaction Percentage:")
print(
    df["Class"].value_counts(normalize=True) * 100
)


# Class Distribution Graph

plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="Class",
    hue="Class",
    palette=["green", "red"],
    legend=False
)

plt.title("Genuine vs Fraudulent Transactions")

plt.xlabel("Transaction Class")

plt.ylabel("Number of Transactions")

plt.xticks(
    [0, 1],
    ["Genuine", "Fraudulent"]
)

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "class_distribution.png"
)

plt.close()


# Transaction Amount Distribution

plt.figure(figsize=(10, 5))

sns.histplot(
    data=df,
    x="Amount",
    bins=50
)

plt.title("Transaction Amount Distribution")

plt.xlabel("Transaction Amount")

plt.ylabel("Frequency")

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "amount_distribution.png"
)

plt.close()


# Correlation Heatmap

plt.figure(figsize=(16, 12))

sns.heatmap(
    df.corr(numeric_only=True),
    cmap="coolwarm",
    center=0
)

plt.title("Feature Correlation Heatmap")

plt.tight_layout()

plt.savefig(
    RESULTS_DIR / "correlation_heatmap.png"
)

plt.close()


print("\nData Analysis Completed Successfully!")

print("Graphs saved in:", RESULTS_DIR)