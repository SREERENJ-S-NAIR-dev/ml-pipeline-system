import pandas as pd


def preprocess_data(df: pd.DataFrame):
    """
    Cleans and prepares dataset for training.

    Returns:
        X (pd.DataFrame): Features
        y (pd.Series): Target
    """

    # Drop unnamed index column if present
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    # Handle missing values
    df["MonthlyIncome"] = df["MonthlyIncome"].fillna(df["MonthlyIncome"].median())
    df["NumberOfDependents"] = df["NumberOfDependents"].fillna(df["NumberOfDependents"].median())

    # Separate features and target
    y = df["SeriousDlqin2yrs"]
    X = df.drop(columns=["SeriousDlqin2yrs"])

    return X, y