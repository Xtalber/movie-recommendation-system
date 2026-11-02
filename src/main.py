"""Main execution pipeline."""
import json
from pathlib import Path
from src.data_loader import load_data
from src.eda import run_eda
from src.preprocessing import prepare_data
from src.train import train_and_evaluate


def main():
    root = Path(__file__).resolve().parent.parent
    ratings, movies = load_data(root / "data" / "raw")
    eda_summary = run_eda(ratings, movies, root / "reports" / "figures")
    train_df, test_df, movies_df = prepare_data(ratings, movies)
    eval_summary = train_and_evaluate(train_df, test_df, movies_df, root / "models", root / "reports" / "figures")
    payload = {"eda": eda_summary, "evaluation": eval_summary}
    (root / "reports").mkdir(parents=True, exist_ok=True)
    (root / "reports" / "metrics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
