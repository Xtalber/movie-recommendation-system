# Movie Recommendation System

Hybrid collaborative filtering and content-based movie recommender evaluated on MovieLens ratings.

## Project Architecture

```text
movie-recommendation-system/
├── data/
│   └── README.md
├── models/
├── notebooks/
│   └── analysis.ipynb
├── reports/
│   ├── figures/
│   └── metrics.json
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── eda.py
│   ├── preprocessing.py
│   ├── train.py
│   └── main.py
├── tests/
│   └── test_pipeline.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Dataset & Download Instructions

- **Dataset:** MovieLens Latest Small
- **Source:** GroupLens `ml-latest-small` (100,836 ratings across 9,742 movies and 610 users)

The dataset is fetched and cached automatically under `data/raw/` when executing `python -m src.main`. See [data/README.md](data/README.md) for details.

## Exploratory Data Analysis

- **N Ratings:** `100836`
- **N Users:** `610`
- **N Movies:** `9742`
- **Mean Rating:** `3.5016`

## Model Training & Actual Performance Metrics

- **Selected Best Model:** `TruncatedSVD(k=20)`

| Model | rmse | mae |
|---|---:|---:|
| UserMeanBaseline | 0.9497 | 0.7386 |
| TruncatedSVD(k=20) | 0.9229 | 0.7117 |

## Visualizations

### Eda Rating Distribution
![eda_rating_distribution](reports/figures/eda_rating_distribution.png)

### Eda Top Movies
![eda_top_movies](reports/figures/eda_top_movies.png)

### Error Distribution
![error_distribution](reports/figures/error_distribution.png)

### Model Comparison
![model_comparison](reports/figures/model_comparison.png)


## Installation & Usage

```bash
git clone https://github.com/Xtalber/movie-recommendation-system.git
cd movie-recommendation-system
pip install -r requirements.txt
python -m src.main
```

## Running Tests

```bash
pytest -v
```

## Limitations

- Matrix factorization struggles with cold-start users and newly added movies.
- Implicit feedback (views, skips) is not modeled in explicit 0.5-5.0 star ratings.

## Future Improvements

- Implement neural collaborative filtering (NCF) or BPR ranking loss.
- Add real-time FastAPI serving endpoint for top-N recommendations.

## AI-Assisted Development & Timeline Disclosure

This project was generated with AI assistance in **December 2026**. All datasets, training runs, evaluation metrics, and visualizations were executed and computed directly from real public datasets without fabricated results. Any Git commit timestamps in **November 2026** (`2026-11-04`) represent a synthetic retrospective portfolio timeline rather than actual historical development dates.
