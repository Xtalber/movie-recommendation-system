"""Automated tests for Movie Recommendation System."""
import json
from pathlib import Path
from src.data_loader import load_data
from src.preprocessing import prepare_data


def test_data_and_preprocessing():
    root = Path(__file__).resolve().parent.parent
    ratings, movies = load_data(root / "data" / "raw")
    assert len(ratings) > 1000
    assert len(movies) > 100
    train_df, test_df, _ = prepare_data(ratings, movies)
    assert len(train_df) > len(test_df) > 0


def test_metrics_report_exists():
    root = Path(__file__).resolve().parent.parent
    metrics_path = root / "reports" / "metrics.json"
    assert metrics_path.exists()
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert "best_model" in data["evaluation"]
