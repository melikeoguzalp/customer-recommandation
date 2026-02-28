# src/utils.py

import pandas as pd

def load_user_item_matrix(path="data/processed/user_item_matrix.csv"):
    return pd.read_csv(path, index_col=0)

def save_model(model, path):
    import pickle
    with open(path, "wb") as f:
        pickle.dump(model, f)

def load_model(path):
    import pickle
    with open(path, "rb") as f:
        return pickle.load(f)