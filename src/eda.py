"""Exploratory Data Analysis for MovieLens Recommendation System."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def run_eda(ratings: pd.DataFrame, movies: pd.DataFrame, figures_dir: Path) -> dict:
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ratings["rating"].value_counts().sort_index().plot(kind="bar", ax=ax, color="#2563eb")
    ax.set_title("MovieLens Rating Distribution")
    ax.set_xlabel("Rating")
    ax.set_ylabel("Count")
    fig.tight_layout()
    fig.savefig(figures_dir / "eda_rating_distribution.png", dpi=150)
    plt.close(fig)

    top_movies = ratings.groupby("movieId").size().sort_values(ascending=False).head(10)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    top_movies.plot(kind="bar", ax=ax, color="#0ea5e9")
    ax.set_title("Top 10 Most Rated Movie IDs")
    ax.set_ylabel("Number of Ratings")
    fig.tight_layout()
    fig.savefig(figures_dir / "eda_top_movies.png", dpi=150)
    plt.close(fig)

    return {
        "n_ratings": int(len(ratings)),
        "n_users": int(ratings["userId"].nunique()),
        "n_movies": int(movies["movieId"].nunique()),
        "mean_rating": round(float(ratings["rating"].mean()), 4),
    }
