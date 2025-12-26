import pandas as pd
from src.config import DATA_PATH

def load_data():
    """Load patient dataset"""
    df = pd.read_csv(DATA_PATH)
    return df
