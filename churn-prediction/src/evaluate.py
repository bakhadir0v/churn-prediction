import os
import json
import yaml
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
    classification_report,
)

from train import run as run_training


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def compute_metrics(model, X_test, y_test, threshold: float = 0.5) -> dict:
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

    return {
        "auc_roc": round(roc_auc_score(y_test, y_prob), 4),
        "precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "recall": round(recall_score(y_test, y_pred, zero_division=0), 4),
        "f1": round(f1_score(y_test, y_pred, zero_division=0), 4),
        "threshold": threshold,
        "true_positives": int(tp),
        "false_positives": int(fp),
        "true_negatives": int(tn),
        "false_negatives": int(fn),
    }


def find_optimal_threshold(model, X_val, y_val, strategy: str = "f1") -> float:
    """
    Find the probability threshold that maximises the chosen strategy.
    strategy: 'f1' | 'recall' | 'precision'
    """
    y_prob = model.predict_proba(X_val)[:, 1]
    precisions, recalls, thresholds = precision_recall_curve(y_val, y_prob)

    if strategy == "f1":
        f1_scores = np.where(
            (precisions + recalls) == 0,
            0,
            2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1]),
        )
        best_idx = np.argmax(f1_scores)
    elif strategy == "recall":
        best_idx = np.argmax(recalls[:-1])
    elif strategy == "precision":
        best_idx = np.argmax(precisions[:-1])
    else:
        raise ValueError(f"Unknown threshold strategy: {strategy}")

    optimal = round(float(thresholds[best_idx]), 4)
    print(f"  Optimal threshold ({strategy}): {optimal}")
    return optimal


def build_pr_curve_data(model, X_test, y_test) -> dict:
    y_prob = model.predict_proba(X_test)[:, 1]
    precisions, recalls, thresholds = precision_recall_curve(y_test, y_prob)
    return {
        "precisions": precisions.tolist(),
        "recalls": recalls.tolist(),
        "thresholds": thresholds.tolist(),
    }


def build_roc_curve_data(model, X_test, y_test) -> dict:
    y_prob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, thresholds = roc_curve(y_test, y_prob)
    return {
        "fpr": fpr.tolist(),
        "tpr": tpr.tolist(),
        "thresholds": thresholds.tolist(),
    }


def print_report(model, X_test, y_test, model_name: str, threshold: float) -> None:
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= threshold).astype(int)
    print(f"\n{'='*55}")
    print(f"  Classification Report — {model_name}  (threshold={threshold})")
    print(f"{'='*55}")
    print(classification_report(y_test, y_pred, target_names=["No Churn", "Churn"]))


def save_report(report: dict, output_dir: str = "reports") -> str:
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "evaluation_report.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nEvaluation report saved to {path}")
    return path


def log_to_azure(metrics: dict, model_name: str) -> None:
    try:
        from azureml.core import Run
        run = Run.get_context()
        for key, val in metrics.items():
            run.log(f"test_{key}", val)
        run.log("evaluated_model", model_name)
        print("Logged test metrics to Azure ML.")
    except Exception:
        print("Azure ML context not available — skipping remote logging.")


def run(config_path: str = "config.yaml") -> dict:
    cfg = load_config(config_path)
    eval_cfg = cfg.get("evaluation", {})

    threshold_strategy = eval_cfg.get("threshold_strategy", "f1")
    output_dir = eval_cfg.get("output_dir", "reports")

    # --- Run training to get best model + test set ---
    best_model, best_name, all_results, (X_test, y_test) = run_training(config_path)

    # --- Find optimal threshold on val predictions ---
    # Re-derive val set from training results (stored as val_auc only),
    # so we re-run preprocessing to get the val split.
    from preprocess import run as run_preprocessing
    (X_train, X_val, _, y_train, y_val, _), _ = run_preprocessing(config_path)

    print(f"\nFinding optimal threshold for best model ({best_name})...")
    threshold = find_optimal_threshold(best_model, X_val, y_val, strategy=threshold_strategy)

    # --- Compute metrics for all models on test set ---
    all_test_metrics = {}
    for name, info in all_results.items():
        model = info["model"]
        t = threshold if name == best_name else 0.5
        metrics = compute_metrics(model, X_test, y_test, threshold=t)
        all_test_metrics[name] = metrics
        print(f"  {name}: AUC={metrics['auc_roc']}  P={metrics['precision']}  "
              f"R={metrics['recall']}  F1={metrics['f1']}")

    # --- Detailed report for best model ---
    print_report(best_model, X_test, y_test, best_name, threshold)

    pr_data = build_pr_curve_data(best_model, X_test, y_test)
    roc_data = build_roc_curve_data(best_model, X_test, y_test)

    report = {
        "best_model": best_name,
        "threshold_strategy": threshold_strategy,
        "optimal_threshold": threshold,
        "all_models_test_metrics": all_test_metrics,
        "best_model_pr_curve": pr_data,
        "best_model_roc_curve": roc_data,
    }

    save_report(report, output_dir)
    log_to_azure(all_test_metrics[best_name], best_name)

    return report


if __name__ == "__main__":
    run()
