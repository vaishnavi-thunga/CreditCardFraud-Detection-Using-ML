from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "datasets"

DATASET_DIR.mkdir(exist_ok=True)


def generate_dataset():

    rng = np.random.default_rng(42)

    transactions = []

    number_of_customers = 500

    transactions_per_customer = 50

    transition_matrix = [

        [0.80, 0.18, 0.02],

        [0.15, 0.75, 0.10],

        [0.05, 0.25, 0.70]

    ]

    spending_means = [
        300, 1500, 5000
    ]

    spending_std = [
        80, 300, 1000
    ]

    for customer in range(
        1,
        number_of_customers + 1
    ):

        customer_id = f"C{customer:04d}"

        state = rng.choice(
            3,
            p=[0.6, 0.3, 0.1]
        )

        for transaction_id in range(
            1,
            transactions_per_customer + 1
        ):

            amount = rng.normal(

                spending_means[state],

                spending_std[state]

            )

            amount = max(10, amount)

            fraud = 0

            if rng.random() < 0.02:

                amount = rng.uniform(
                    20000,
                    100000
                )

                fraud = 1

            transactions.append({

                "Customer_ID": customer_id,

                "Transaction_ID": transaction_id,

                "Amount": round(amount, 2),

                "Class": fraud

            })

            state = rng.choice(

                3,

                p=transition_matrix[state]

            )

    df = pd.DataFrame(transactions)

    file_path = (
        DATASET_DIR / "hmm_transactions.csv"
    )

    df.to_csv(
        file_path,
        index=False
    )

    print("\nDataset Generated Successfully!")

    print("\nDataset Shape:", df.shape)

    print("\nFirst Five Transactions:")

    print(df.head())

    print("\nClass Distribution:")

    print(df["Class"].value_counts())

    print("\nDataset Path:", file_path)


if __name__ == "__main__":

    generate_dataset()