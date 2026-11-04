"""Data loader for Movie Recommendation System (MovieLens Latest Small)."""
from pathlib import Path
import zipfile
import pandas as pd
import requests

URL = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"


def load_data(data_dir: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    base = Path(data_dir) if data_dir else Path("data/raw")
    base.mkdir(parents=True, exist_ok=True)
    extract_dir = base / "ml-latest-small"
    if not (extract_dir / "ratings.csv").exists():
        zip_path = base / "ml-latest-small.zip"
        if not zip_path.exists():
            resp = requests.get(URL, timeout=60)
            resp.raise_for_status()
            zip_path.write_bytes(resp.content)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(base)
    ratings = pd.read_csv(extract_dir / "ratings.csv")
    movies = pd.read_csv(extract_dir / "movies.csv")
    return ratings, movies
