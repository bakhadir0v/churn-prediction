import os
import pickle
import numpy as np
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

from preprocess import run as run_preprocessing


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def build_models(cfg: dict) -> dict:
    rs = cfg["model"]["random_state"]
    return {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            random_state=rs,
            class_weight="balanced",
        ),
        "random_forest": RandomForestClassifier(
            random_state=rs,
            class_weight="balanced",
            n_jobs=-1,
        ),
        "xgboost": XGBClassifier(
            random_state=rs,
            eval_metric="logloss",
            use_label_encoder=False,
            n_jobs=-1,
        ),
    }


def build_param_grids() -> dict:
    return {
        "logistic_regression": {
            "C": [0.01, 0.1, 1, 10, 100],
            "solver": ["lbfgs", "saga"],
            "penalty": ["l2"],
        },
        "random_forest": {
            "n_estimators": [100, 200, 300],
            "max_depth": [None, 5, 10, 20],
            "min_samples_split": [2, 5, 10],
            "max_features": ["sqrt", "log2"],
        },
        "xgboost": {
            "n_estimators": [100, 200, 300],
            "max_depth": [3, 5, 7],
            "learning_rate": [0.01, 0.05, 0.1, 0.2],
            "subsample": [0.7, 0.8, 1.0],
            "colsample_bytree": [0.7, 0.8, 1.0],
        },
    }


def tune_model(
    name: str,
    model,
    param_grid: dict,
    X_train,
    y_train,
    cfg: dict,
) -> tuple:
    print(f"\n--- Tuning {name} ---")
    search = RandomizedSearchCV(
        estimator=model,
        param_distributions=param_grid,
        n_iter=cfg["model"].get("n_iter", 20),
        cv=cfg["model"]["cv_folds"],
        scoring=cfg["model"]["scoring_metric"],
        random_state=cfg["model"]["random_state"],
        n_jobs=-1,
        verbose=1,
    )
    search.fit(X_train, y_train)
    print(f"  Best CV AUC-ROC: {search.best_score_:.4f}")
    print(f"  Best params:     {search.best_params_}")
    return search.best_estimator_, search.best_score_, search.best_params_


def evaluate_on_val(model, X_val, y_val, name: str) -> float:
    y_prob = model.predict_proba(X_val)[:, 1]
    auc = roc_auc_score(y_val, y_prob)
    print(f"  {name} val AUC-ROC: {auc:.4f}")
    return auc


def select_best_model(results: dict) -> tuple[str, object]:
    best_name = max(results, key=lambda k: results[k]["val_auc"])
    print(f"\nBest model: {best_name}  (val AUC-ROC = {results[best_name]['val_auc']:.4f})")
    return best_name, results[best_name]["model"]


def save_model(model, name: str, output_dir: str = "models") -> str:
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, f"{name}.pkl")
    with open(path, "wb") as f:
        pickle.dump(model, f)
    print(f"Saved {name} to {path}")
    return path


def log_to_azure(results: dict, best_name: str, cfg: dict) -> None:
    try:
        from azureml.core import Run
        run = Run.get_context()
        for model_name, info in results.items():
            run.log(f"{model_name}_cv_auc", round(info["cv_auc"], 4))
            run.log(f"{model_name}_val_auc", round(info["val_auc"], 4))
            for param, val in info["best_params"].items():
                run.log(f"{model_name}_{param}", str(val))
        run.log("best_model", best_name)
        print("Logged metrics to Azure ML.")
    except Exception:
        print("Azure ML context not available — skipping remote logging.")


def run(config_path: str = "config.yaml") -> tuple:
    cfg = load_config(config_path)

    # --- Data ---
    (X_train, X_val, X_test, y_train, y_val, y_test), scaler = run_preprocessing(config_path)

    # --- Train & tune each model ---
    models = build_models(cfg)
    param_grids = build_param_grids()
    results = {}

    for name, model in models.items():
        best_model, cv_auc, best_params = tune_model(
            name, model, param_grids[name], X_train, y_train, cfg
        )
        val_auc = evaluate_on_val(best_model, X_val, y_val, name)
        results[name] = {
            "model": best_model,
            "cv_auc": cv_auc,
            "val_auc": val_auc,
            "best_params": best_params,
        }

    # --- Select & save best ---
    best_name, best_model = select_best_model(results)
    save_model(best_model, best_name)

    # --- Log to Azure ML (no-op if not in AML context) ---
    log_to_azure(results, best_name, cfg)

    return best_model, best_name, results, (X_test, y_test)


if __name__ == "__main__":
    run()
