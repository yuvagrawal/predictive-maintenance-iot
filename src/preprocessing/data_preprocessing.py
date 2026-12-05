
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Dataset location
DATA_PATH = PROJECT_ROOT / "data" / "raw" / "ai4i2020.csv"


def load_data():
    """
    Load the raw AI4I predictive maintenance dataset.
    """
    df = pd.read_csv(DATA_PATH)

    print("Dataset loaded successfully!")
    return df


def explore_data(df):
    """
    Display basic information about the dataset.
    """

    print("\nDataset Shape:")
    print(df.shape)

    print("\nFirst 5 Records:")
    print(df.head())

    print("\nColumn Information:")
    print(df.info())

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nDuplicate Records:")
    print(df.duplicated().sum())

    print("\nTarget Distribution:")
    print(df["Machine failure"].value_counts())


def prepare_features(df):
    """
    Remove irrelevant columns and separate
    input features from the target variable.
    """

    # Remove identifiers and failure-mode columns
    columns_to_drop = [
        "UDI",
        "Product ID",
        "TWF",
        "HDF",
        "PWF",
        "OSF",
        "RNF"
    ]

    df = df.drop(columns=columns_to_drop)

    # Separate features and target
    X = df.drop(columns=["Machine failure"])
    y = df["Machine failure"]

    print("\nFeature columns:")
    print(X.columns.tolist())

    print("\nTarget distribution:")
    print(y.value_counts(normalize=True) * 100)

    return X, y


def split_data(X, y):
    """
    Split dataset into training and testing sets
    while preserving class distribution.
    """

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print("\nTraining Data Shape:", X_train.shape)
    print("Testing Data Shape:", X_test.shape)

    print("\nTraining Target Distribution:")
    print(y_train.value_counts(normalize=True) * 100)

    print("\nTesting Target Distribution:")
    print(y_test.value_counts(normalize=True) * 100)

    return X_train, X_test, y_train, y_test



if __name__ == "__main__":

    df = load_data()

    explore_data(df)

    X, y = prepare_features(df)

    X_train, X_test, y_train, y_test = split_data(X, y)
