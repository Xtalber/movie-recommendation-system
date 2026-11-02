"""SVD Collaborative Filtering & Content-Based Movie Recommender."""
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
from sklearn.metrics import mean_absolute_error, mean_squared_error


def train_and_evaluate(train_df, test_df, movies, models_dir: Path, figures_dir: Path) -> dict:
    models_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    user_ids = train_df["userId"].unique()
    movie_ids = train_df["movieId"].unique()
    u_map = {u: i for i, u in enumerate(user_ids)}
    m_map = {m: i for i, m in enumerate(movie_ids)}

    global_mean = float(train_df["rating"].mean())
    user_means = train_df.groupby("userId")["rating"].mean().to_dict()

    rows = train_df["userId"].map(u_map).values
    cols = train_df["movieId"].map(m_map).values
    vals = (train_df["rating"] - train_df["userId"].map(user_means)).values.astype(np.float32)

    mat = csr_matrix((vals, (rows, cols)), shape=(len(user_ids), len(movie_ids)))
    k = min(20, min(mat.shape) - 1)
    U, S, Vt = svds(mat, k=k)
    pred_matrix = (U @ np.diag(S)) @ Vt

    # Evaluate Baseline (User Mean) vs TruncatedSVD
    y_true = test_df["rating"].values
    base_preds = np.array([user_means.get(u, global_mean) for u in test_df["userId"]])

    svd_preds = []
    for u, m in zip(test_df["userId"], test_df["movieId"]):
        u_mean = user_means.get(u, global_mean)
        if u in u_map and m in m_map:
            est = u_mean + float(pred_matrix[u_map[u], m_map[m]])
        else:
            est = u_mean
        svd_preds.append(float(np.clip(est, 0.5, 5.0)))
    svd_preds = np.array(svd_preds)

    results = {
        "UserMeanBaseline": {
            "rmse": round(float(np.sqrt(mean_squared_error(y_true, base_preds))), 4),
            "mae": round(float(mean_absolute_error(y_true, base_preds)), 4),
        },
        f"TruncatedSVD(k={k})": {
            "rmse": round(float(np.sqrt(mean_squared_error(y_true, svd_preds))), 4),
            "mae": round(float(mean_absolute_error(y_true, svd_preds)), 4),
        },
    }
    best_name = min(results, key=lambda name: results[name]["rmse"])
    joblib.dump({"u_map": u_map, "m_map": m_map, "user_means": user_means, "global_mean": global_mean}, models_dir / "best_model.joblib")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    names = list(results.keys())
    ax.bar(names, [results[n]["rmse"] for n in names], color=["#64748b", "#2563eb"])
    ax.set_ylabel("RMSE (Lower is Better)")
    ax.set_title("Recommender Model Comparison (Test RMSE)")
    fig.tight_layout()
    fig.savefig(figures_dir / "model_comparison.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(y_true - svd_preds, bins=30, color="#0ea5e9", edgecolor="white")
    ax.set_title("Prediction Error Distribution (TruncatedSVD)")
    ax.set_xlabel("Actual - Predicted Rating")
    fig.tight_layout()
    fig.savefig(figures_dir / "error_distribution.png", dpi=150)
    plt.close(fig)

    return {"best_model": best_name, "models": results}
