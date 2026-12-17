import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def load_data(input_path):
    data = pd.read_csv(input_path)

    if data.empty:
        raise ValueError("The input CSV contains no rows.")

    if data.shape[1] == 0:
        raise ValueError("The input CSV contains no columns.")

    return data


def build_preprocessor(data):
    numeric_columns = data.select_dtypes(include=["number", "bool"]).columns.tolist()
    categorical_columns = [
        column for column in data.columns if column not in numeric_columns
    ]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_columns),
            ("categorical", categorical_pipeline, categorical_columns),
        ]
    )


def run_kmeans(
    input_path,
    n_clusters=3,
    output_dir="kmeans_output",
    random_state=42,
):
    if n_clusters < 2:
        raise ValueError("n_clusters must be at least 2.")

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    data = load_data(input_path)

    if len(data) <= n_clusters:
        raise ValueError("The number of rows must be greater than n_clusters.")

    preprocessor = build_preprocessor(data)
    features = preprocessor.fit_transform(data)

    if hasattr(features, "toarray"):
        features = features.toarray()

    features = np.asarray(features, dtype=float)

    if not np.isfinite(features).all():
        raise ValueError("Preprocessing produced non-finite feature values.")

    if features.shape[1] == 0:
        raise ValueError("The dataset must contain at least one usable feature.")

    model = KMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        n_init=10,
    )

    labels = model.fit_predict(features)
    score = silhouette_score(features, labels)

    results = data.copy()
    results["cluster"] = labels

    results_file = output_path / "kmeans_cluster_assignments.csv"
    results.to_csv(results_file, index=False)

    model_file = output_path / "kmeans_model.joblib"
    joblib.dump(
        {
            "preprocessor": preprocessor,
            "model": model,
        },
        model_file,
    )

    summary = {
        "rows": len(data),
        "number_of_clusters": n_clusters,
        "silhouette_score": float(score),
        "cluster_sizes": pd.Series(labels).value_counts().sort_index().to_dict(),
        "assignments_file": str(results_file),
        "model_file": str(model_file),
    }

    print(pd.Series(summary).to_string())

    return summary


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--clusters", type=int, default=3)
    parser.add_argument("--output-dir", default="kmeans_output")
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()

    run_kmeans(
        input_path=args.input,
        n_clusters=args.clusters,
        output_dir=args.output_dir,
        random_state=args.random_state,
    )


if __name__ == "__main__":
    main()
