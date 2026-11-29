"""
Model Training Script for Heart Disease Risk Profiler Dashboard (Member 2).

Tasks covered:
1. Load the cleaned dataset provided by Member 1 (cleaned_heart.csv) without
   modifying the original CSV file.
2. Convert `num` into a binary target (0 = No disease, 1 = Disease present when
   num > 0) and separate input features (X) and target variable (y).
3. Split the dataset into 80% training and 20% testing sets (stratified).
4. Train Logistic Regression (with StandardScaler inside a Pipeline),
   Decision Tree, and Random Forest models on training data only.
5. Evaluate and compare all three models using evaluation.py.
6. Select the best model and save it as model.pkl for dashboard predictions.

Disclaimer: For educational/academic project use only; models produced by this
script are not medically validated.
"""

import argparse
import pickle
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from evaluation import (
    compare_models,
    evaluate_model,
    print_evaluation_report,
    select_best_model,
)

DATASET_PATH = "cleaned_heart.csv"
TARGET_COLUMN = "num"
MODEL_OUTPUT_PATH = "model.pkl"


def load_dataset(file_path):
    """Load the cleaned CSV dataset into a pandas DataFrame."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    df = pd.read_csv(path)
    print(f"Loaded dataset from {path} with shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    return df


def split_features_and_target(df, target_column):
    """
    Separate input features (X) and binary target variable (y).

    Converts `num` into binary classes in memory without modifying the CSV:
        0 = No disease (num == 0)
        1 = Disease present (num > 0)
    """
    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' was not found. "
            f"Available columns: {list(df.columns)}"
        )

    X = df.drop(columns=[target_column])
    y = (df[target_column] > 0).astype(int)

    class_counts = y.value_counts().sort_index().to_dict()
    print(f"Binary target distribution (0=No disease, 1=Disease present): {class_counts}")
    print(f"Input features ({len(X.columns)}): {list(X.columns)}")
    return X, y


def split_train_test(X, y, test_size=0.2, random_state=42):
    """Split features and target into 80% training and 20% testing sets."""
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def build_models(random_state=42):
    """
    Initialize the three candidate classification models.

    Logistic Regression uses StandardScaler inside a scikit-learn Pipeline so
    scaling parameters are fit strictly on training data and automatically
    applied to test and new dashboard patient inputs.
    """
    return {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(max_iter=1000, random_state=random_state),
                ),
            ]
        ),
        "Decision Tree": DecisionTreeClassifier(random_state=random_state),
        "Random Forest": RandomForestClassifier(random_state=random_state),
    }


def train_models(models, X_train, y_train):
    """Train each model on the training set and return the fitted models."""
    trained = {}
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)
        trained[name] = model
    return trained


def save_model(model, output_path=MODEL_OUTPUT_PATH):
    """Save the selected trained model to disk as a pickle file."""
    with open(output_path, "wb") as f:
        pickle.dump(model, f)
    print(f"\nSaved best model to: {output_path}")


def run_pipeline(dataset_path, target_column, output_path=MODEL_OUTPUT_PATH):
    """Execute the full training, evaluation, selection, and saving pipeline."""
    # 1. Load cleaned dataset
    df = load_dataset(dataset_path)

    # 2. Separate input features and target variable
    X, y = split_features_and_target(df, target_column)

    # 3. Split dataset into 80% training and 20% testing
    X_train, X_test, y_train, y_test = split_train_test(X, y)
    print(f"Training set size: {len(X_train)} | Testing set size: {len(X_test)}")

    # 4. Initialize and train models
    models = build_models()
    trained_models = train_models(models, X_train, y_train)

    # 5. Evaluate each model
    results = []
    for name, model in trained_models.items():
        metrics = evaluate_model(model, X_test, y_test, model_name=name)
        print_evaluation_report(metrics)
        results.append(metrics)

    # 6. Compare all three models
    compare_models(results)

    # 7. Select the best model and save it as model.pkl
    best_name, best_model, best_metrics = select_best_model(
        results, trained_models
    )
    print(
        f"\nSelected Best Model: {best_name} "
        f"(F1-Score: {best_metrics['f1_score']:.4f}, "
        f"Accuracy: {best_metrics['accuracy']:.4f})"
    )
    save_model(best_model, output_path=output_path)


def parse_args():
    """Parse optional CLI arguments for dataset path, target column, and output."""
    parser = argparse.ArgumentParser(
        description="Train and evaluate Heart Disease Risk Profiler ML models."
    )
    parser.add_argument(
        "--data",
        default=DATASET_PATH,
        help="Path to Member 1's cleaned CSV dataset.",
    )
    parser.add_argument(
        "--target",
        default=TARGET_COLUMN,
        help="Exact name of the target column in the cleaned dataset.",
    )
    parser.add_argument(
        "--output",
        default=MODEL_OUTPUT_PATH,
        help="Output path for the saved model file (default: model.pkl).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if not args.data or not args.target:
        print(
            "Dataset path and target column are not configured yet.\n"
            "Provide Member 1's cleaned dataset first so its actual columns "
            "and target variable can be inspected, then pass --data and "
            "--target (or update DATASET_PATH and TARGET_COLUMN in train_model.py)."
        )
    else:
        run_pipeline(
            dataset_path=args.data,
            target_column=args.target,
            output_path=args.output,
        )
