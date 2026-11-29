"""
Model Evaluation Utilities for Heart Disease Risk Profiler Dashboard (Member 2).

This module provides beginner-friendly functions to evaluate classification
models using accuracy, precision, recall, F1-score, and confusion matrix,
compare multiple models, and select the best-performing model.
"""

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)


def evaluate_model(model, X_test, y_test, model_name, average="binary"):
    """
    Evaluate a trained binary classification model on the test dataset.

    Parameters:
        model: Trained scikit-learn classifier or pipeline.
        X_test: Test feature matrix.
        y_test: True binary target labels (0 = No disease, 1 = Disease present).
        model_name (str): Display name of the model.
        average (str): Averaging method for precision, recall, and F1-score.
            Defaults to "binary" to evaluate positive-class (1) detection.

    Returns:
        dict: Dictionary containing evaluation metrics and confusion matrix.
    """
    y_pred = model.predict(X_test)

    metrics = {
        "model_name": model_name,
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(
            y_test, y_pred, average=average, zero_division=0
        ),
        "recall": recall_score(
            y_test, y_pred, average=average, zero_division=0
        ),
        "f1_score": f1_score(
            y_test, y_pred, average=average, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
    }
    return metrics


def print_evaluation_report(metrics):
    """Print a readable summary of a single model's evaluation metrics."""
    print(f"\n=== {metrics['model_name']} ===")
    print(f"Accuracy : {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall   : {metrics['recall']:.4f}")
    print(f"F1-Score : {metrics['f1_score']:.4f}")
    print("Confusion Matrix:")
    print(metrics["confusion_matrix"])


def compare_models(results_list):
    """
    Build and display a comparison table across all evaluated models.

    Parameters:
        results_list (list[dict]): List of metric dictionaries from evaluate_model.

    Returns:
        pd.DataFrame: Comparison table sorted by F1-score (descending).
    """
    rows = [
        {
            "Model": r["model_name"],
            "Accuracy": round(r["accuracy"], 4),
            "Precision": round(r["precision"], 4),
            "Recall": round(r["recall"], 4),
            "F1-Score": round(r["f1_score"], 4),
        }
        for r in results_list
    ]

    comparison_df = pd.DataFrame(rows).sort_values(
        by=["F1-Score", "Recall", "Accuracy"],
        ascending=False,
    ).reset_index(drop=True)

    print("\n=== Model Comparison ===")
    print(comparison_df.to_string(index=False))
    return comparison_df


def select_best_model(results_list, trained_models, primary_metric="f1_score"):
    """
    Select the best model based on evaluation metrics.

    Uses `primary_metric` (default: 'f1_score') with recall and accuracy as
    tie-breakers, because balancing false positives and false negatives (and
    catching positive risk cases via recall) is important in health screening.

    Parameters:
        results_list (list[dict]): Evaluation dictionaries for each model.
        trained_models (dict): Mapping of model_name -> trained model object.
        primary_metric (str): Metric key used for primary ranking.

    Returns:
        tuple: (best_model_name, best_model_object, best_metrics_dict)
    """
    if not results_list:
        raise ValueError("No evaluation results provided for model selection.")

    best_metrics = max(
        results_list,
        key=lambda r: (r[primary_metric], r["recall"], r["accuracy"]),
    )
    best_name = best_metrics["model_name"]
    best_model = trained_models[best_name]
    return best_name, best_model, best_metrics
