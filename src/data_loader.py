import pandas as pd


def load_data(path: str) -> pd.DataFrame:
    """
    Loads dataset from given path.

    Args:
        path (str): Path to CSV file

    Returns:
        pd.DataFrame: Loaded dataset
    """
    try:
        df = pd.read_csv(path)
        return df
    except Exception as e:
        raise Exception(f"Error loading data: {e}")