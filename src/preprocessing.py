"""Preprocessing for MovieLens SVD collaborative filtering."""
import pandas as pd
from sklearn.model_selection import train_test_split


def prepare_data(ratings: pd.DataFrame, movies: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    train_df, test_df = train_test_split(ratings, test_size=test_size, random_state=random_state)
    return train_df, test_df, movies
