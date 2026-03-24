import os
import json
import yaml
import pickle


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def load_model(model_name: str, model_dir: str = "models"):
    path = os.path.join(model_dir, f"{model_name}.pkl")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found: {path}")
    with open(path, "rb") as f:
        return pickle.load(f)


def load_report(report_dir: str = "reports") -> dict:
    path = os.path.join(report_dir, "evaluation_report.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Evaluation report not found: {path}")
    with open(path) as f:
        return json.load(f)


def meets_registration_threshold(metrics: dict, cfg: dict) -> bool:
    min_auc = cfg["azure_ml"].get("min_auc_to_register", 0.75)
    auc = metrics.get("auc_roc", 0.0)
    if auc < min_auc:
        print(f"AUC-ROC {auc:.4f} is below minimum threshold {min_auc} — skipping registration.")
        return False
    return True


def register_model(model_name: str, model_path: str, metrics: dict, cfg: dict) -> None:
    aml_cfg = cfg["azure_ml"]

    try:
        from azureml.core import Workspace, Model, Run

        # prefer active run context, fall back to workspace connection
        try:
            run = Run.get_context()
            ws = run.experiment.workspace
        except Exception:
            ws = Workspace(
                subscription_id=aml_cfg["subscription_id"],
                resource_group=aml_cfg["resource_group"],
                workspace_name=aml_cfg["workspace_name"],
            )

        registered = Model.register(
            workspace=ws,
            model_path=model_path,
            model_name=aml_cfg["model_name"],
            tags={
                "algorithm": model_name,
                "auc_roc": str(metrics["auc_roc"]),
                "f1": str(metrics["f1"]),
                "precision": str(metrics["precision"]),
                "recall": str(metrics["recall"]),
                "threshold": str(metrics["threshold"]),
            },
            description=f"Churn prediction model — {model_name}",
        )
        print(f"Registered model: {registered.name}  version={registered.version}")

    except ImportError:
        print("azureml-sdk not installed — skipping Azure ML registration.")
    except Exception as e:
        print(f"Registration failed: {e}")


def run(config_path: str = "config.yaml") -> None:
    cfg = load_config(config_path)
    aml_cfg = cfg["azure_ml"]

    report = load_report(cfg["evaluation"]["output_dir"])
    best_name = report["best_model"]
    best_metrics = report["all_models_test_metrics"][best_name]

    print(f"\nBest model: {best_name}")
    print(f"  AUC-ROC : {best_metrics['auc_roc']}")
    print(f"  F1      : {best_metrics['f1']}")
    print(f"  Precision: {best_metrics['precision']}")
    print(f"  Recall  : {best_metrics['recall']}")

    if not meets_registration_threshold(best_metrics, cfg):
        return

    model_path = os.path.join(cfg["model"]["output_dir"], f"{best_name}.pkl")
    register_model(best_name, model_path, best_metrics, cfg)


if __name__ == "__main__":
    run()
